"""Probe and apply language-model settings for the Ingress web UI.

Ollama discovery calls the native ``GET /api/tags`` endpoint. OpenAI and
Anthropic checks use a lightweight authenticated models request. API keys
are never returned, logged, or included in error text.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from typing import Any, Literal
from urllib.parse import urlparse, urlunparse

import httpx

from energy_advisor.agent.llm import DEFAULT_OLLAMA_BASE_URL
from energy_advisor.ha_env import env_value, redact_secrets

ProviderName = Literal["none", "ollama", "openai", "anthropic"]
CloudProvider = Literal["openai", "anthropic"]

PROBE_TIMEOUT_SECONDS = 8.0
OPENAI_MODELS_URL = "https://api.openai.com/v1/models"
ANTHROPIC_MODELS_URL = "https://api.anthropic.com/v1/models"
ANTHROPIC_VERSION = "2023-06-01"
_MAX_URL_CHARS = 500
_MAX_MODEL_CHARS = 200
_MAX_KEY_CHARS = 512
_ALLOWED_SCHEMES = frozenset({"http", "https"})

OPENAI_DEFAULT_MODELS = ("gpt-4o-mini", "gpt-4o", "gpt-4.1-mini")
ANTHROPIC_DEFAULT_MODELS = (
    "claude-sonnet-4-5",
    "claude-haiku-4-5",
    "claude-opus-4-5",
)

PERSIST_HINT = (
    "This choice applies to the current UI session. To keep it after an "
    "add-on restart, save the same values in Home Assistant Add-on Options."
)


class LlmSetupError(ValueError):
    """A user-facing model setup failure with a one-line diagnosis."""


def current_ollama_base_url() -> str:
    """Return the configured Ollama URL, or the local default."""
    return env_value("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL


def key_configured(provider: CloudProvider) -> bool:
    """Return whether the cloud provider already has an API key in the environment."""
    variable = "OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"
    return bool(env_value(variable))


def parse_model_spec(spec: str | None) -> tuple[ProviderName, str | None]:
    """Split ``provider:model`` into a provider and model id."""
    if spec is None or not str(spec).strip() or ":" not in str(spec):
        return "none", None
    prefix, _, model_id = str(spec).strip().partition(":")
    provider = prefix.strip().lower()
    model_id = model_id.strip()
    if provider not in {"ollama", "openai", "anthropic"} or not model_id:
        return "none", None
    return provider, model_id  # type: ignore[return-value]


def llm_status(
    *,
    no_llm: bool,
    model: str | None,
    session_applied: bool,
) -> dict[str, Any]:
    """Return a secret-free snapshot of the current model setup."""
    raw_model = model if model is not None else env_value("ENERGY_ADVISOR_MODEL") or None
    provider, model_id = parse_model_spec(raw_model)
    if no_llm:
        active: ProviderName = "none"
    elif provider != "none":
        active = provider
    else:
        active = "none"
    return {
        "provider": active,
        "model": model_id,
        "model_spec": None if provider == "none" else f"{provider}:{model_id}",
        "no_llm": no_llm,
        "llm_configured": _llm_ready(model),
        "ollama_base_url": current_ollama_base_url(),
        "openai_key_configured": key_configured("openai"),
        "anthropic_key_configured": key_configured("anthropic"),
        "openai_models": list(OPENAI_DEFAULT_MODELS),
        "anthropic_models": list(ANTHROPIC_DEFAULT_MODELS),
        "session_applied": session_applied,
        "persist_hint": PERSIST_HINT,
    }


def validate_http_url(raw: str | None, *, field: str = "URL") -> str:
    """Return a cleaned http(s) URL or raise ``LlmSetupError``."""
    if raw is None or not str(raw).strip():
        raise LlmSetupError(f"{field} is required")
    text = str(raw).strip()
    if len(text) > _MAX_URL_CHARS:
        raise LlmSetupError(f"{field} is too long")
    if any(ord(char) < 32 for char in text):
        raise LlmSetupError(f"{field} contains invalid characters")
    parsed = urlparse(text)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        raise LlmSetupError(f"{field} must start with http:// or https://")
    if parsed.username or parsed.password:
        raise LlmSetupError(f"{field} must not include a username or password")
    if not parsed.hostname:
        raise LlmSetupError(f"{field} is missing a host")
    if parsed.query or parsed.fragment:
        raise LlmSetupError(f"{field} must not include a query or fragment")
    return text.rstrip("/")


def normalize_ollama_urls(base_url: str | None) -> tuple[str, str]:
    """Return ``(openai_compat_url, native_base_url)`` for an Ollama host.

    Both ``http://host:11434`` and ``http://host:11434/v1`` are accepted.
    """
    raw = (base_url or "").strip() or current_ollama_base_url()
    cleaned = validate_http_url(raw, field="Ollama URL")
    parsed = urlparse(cleaned)
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        native_path = path[: -len("/v1")]
        openai_path = path
    elif path in {"", "/"}:
        native_path = ""
        openai_path = "/v1"
    else:
        native_path = path
        openai_path = f"{path}/v1"
    native = urlunparse((parsed.scheme, parsed.netloc, native_path, "", "", "")).rstrip("/")
    openai = urlunparse((parsed.scheme, parsed.netloc, openai_path, "", "", "")).rstrip("/")
    return openai, native


def discover_ollama_models(
    base_url: str | None = None,
    *,
    timeout: float = PROBE_TIMEOUT_SECONDS,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Call Ollama ``GET /api/tags`` and return installed model names."""
    openai_url, native_url = normalize_ollama_urls(base_url)
    parsed = urlparse(native_url)
    host = parsed.hostname or "unknown"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    tags_url = f"{native_url}/api/tags"
    owns_client = client is None
    http = client or httpx.Client(timeout=timeout, follow_redirects=False)
    try:
        response = http.get(tags_url)
    except httpx.TimeoutException as exc:
        raise LlmSetupError(
            f"Timed out connecting to Ollama at {host}:{port}. "
            "Check that Ollama is running and reachable from this add-on."
        ) from exc
    except httpx.ConnectError as exc:
        raise LlmSetupError(_ollama_unreachable(host, port)) from exc
    except httpx.HTTPError as exc:
        raise LlmSetupError(
            redact_secrets(
                f"Could not reach Ollama at {host}:{port}. "
                "Check the URL and that Ollama is listening on the network."
            )
        ) from exc
    finally:
        if owns_client:
            http.close()

    if response.status_code >= 400:
        raise LlmSetupError(
            f"Ollama at {host}:{port} returned HTTP {response.status_code}. "
            "Confirm the base URL and that this is an Ollama server."
        )
    try:
        payload = response.json()
    except ValueError as exc:
        raise LlmSetupError(
            f"Ollama at {host}:{port} did not return a model list. "
            "Confirm the base URL points at Ollama, not another service."
        ) from exc
    models = _ollama_model_names(payload)
    if not models:
        message = (
            f"Connected to Ollama at {host}:{port}, but no models are installed. "
            "Run ollama pull llama3.2 (or another model) and try again."
        )
    else:
        message = f"Connected to Ollama at {host}:{port}. Found {len(models)} model(s)."
    return {
        "ok": True,
        "base_url": openai_url,
        "models": models,
        "message": message,
    }


def test_cloud_connection(
    provider: CloudProvider,
    *,
    api_key: str | None = None,
    timeout: float = PROBE_TIMEOUT_SECONDS,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Check that a cloud provider accepts the configured or submitted API key."""
    key = _resolve_api_key(provider, api_key)
    extra = (key,)
    owns_client = client is None
    http = client or httpx.Client(timeout=timeout, follow_redirects=False)
    try:
        if provider == "openai":
            response = http.get(
                OPENAI_MODELS_URL,
                headers={"Authorization": f"Bearer {key}"},
            )
        else:
            response = http.get(
                ANTHROPIC_MODELS_URL,
                headers={
                    "x-api-key": key,
                    "anthropic-version": ANTHROPIC_VERSION,
                },
            )
    except httpx.TimeoutException as exc:
        raise LlmSetupError(
            f"Timed out connecting to {provider_label(provider)}. Try again in a moment."
        ) from exc
    except httpx.HTTPError as exc:
        raise LlmSetupError(
            _scrub(
                f"Could not reach {provider_label(provider)}. Check network access and try again.",
                extra,
            )
        ) from exc
    finally:
        if owns_client:
            http.close()

    if response.status_code in {401, 403}:
        raise LlmSetupError(
            f"{provider_label(provider)} rejected the API key. Check the key and try again."
        )
    if response.status_code >= 400:
        raise LlmSetupError(
            f"{provider_label(provider)} returned HTTP {response.status_code}. Try again later."
        )
    return {
        "ok": True,
        "provider": provider,
        "message": f"{provider_label(provider)} accepted the API key.",
        "key_configured": True,
    }


def apply_runtime_config(
    *,
    provider: str,
    model: str | None = None,
    ollama_base_url: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Apply provider settings to this process. Returns a secret-free status."""
    chosen = _normalize_provider(provider)
    if chosen == "none":
        return {
            "provider": "none",
            "model": None,
            "model_spec": None,
            "no_llm": True,
            "ollama_base_url": current_ollama_base_url(),
        }

    model_id = _normalize_model_id(model, chosen)
    if chosen == "ollama":
        openai_url, _native = normalize_ollama_urls(ollama_base_url)
        os.environ["OLLAMA_BASE_URL"] = openai_url
        spec = f"ollama:{model_id}"
        os.environ["ENERGY_ADVISOR_MODEL"] = spec
        return {
            "provider": "ollama",
            "model": model_id,
            "model_spec": spec,
            "no_llm": False,
            "ollama_base_url": openai_url,
        }

    submitted = _optional_secret(api_key)
    if submitted:
        variable = "OPENAI_API_KEY" if chosen == "openai" else "ANTHROPIC_API_KEY"
        os.environ[variable] = submitted
    if not key_configured(chosen):
        label = provider_label(chosen)
        raise LlmSetupError(
            f"{label} needs an API key. Paste a key or save one in Add-on Options."
        )
    spec = f"{chosen}:{model_id}"
    os.environ["ENERGY_ADVISOR_MODEL"] = spec
    return {
        "provider": chosen,
        "model": model_id,
        "model_spec": spec,
        "no_llm": False,
        "ollama_base_url": current_ollama_base_url(),
    }


def provider_label(provider: str) -> str:
    labels = {
        "none": "Deterministic (No LLM)",
        "ollama": "Ollama",
        "openai": "OpenAI",
        "anthropic": "Anthropic",
    }
    return labels.get(provider, provider)


def scrub_payload(payload: Mapping[str, Any], extra: Iterable[str] = ()) -> dict[str, Any]:
    """Return a copy of ``payload`` with secrets stripped from string values."""
    cleaned: dict[str, Any] = {}
    extras = tuple(extra)
    for key, value in payload.items():
        if isinstance(value, str):
            cleaned[key] = redact_secrets(value, extra=extras)
        elif isinstance(value, list):
            cleaned[key] = [
                redact_secrets(item, extra=extras) if isinstance(item, str) else item
                for item in value
            ]
        else:
            cleaned[key] = value
    return cleaned


def _llm_ready(model: str | None) -> bool:
    raw = model if model is not None else env_value("ENERGY_ADVISOR_MODEL") or None
    provider, model_id = parse_model_spec(raw)
    if provider == "none" or not model_id:
        return False
    if provider == "ollama":
        return True
    return key_configured(provider)  # type: ignore[arg-type]


def _normalize_provider(provider: str) -> ProviderName:
    chosen = str(provider or "").strip().lower()
    if chosen in {"none", "deterministic", "no-llm", "no_llm"}:
        return "none"
    if chosen in {"ollama", "openai", "anthropic"}:
        return chosen  # type: ignore[return-value]
    raise LlmSetupError("provider must be none, ollama, openai, or anthropic")


def _normalize_model_id(model: str | None, provider: ProviderName) -> str:
    if model is None or not str(model).strip():
        raise LlmSetupError("model name is required")
    text = str(model).strip()
    if len(text) > _MAX_MODEL_CHARS:
        raise LlmSetupError("model name is too long")
    if any(ord(char) < 32 for char in text):
        raise LlmSetupError("model name contains invalid characters")
    if ":" in text:
        prefix, _, rest = text.partition(":")
        if prefix.strip().lower() == provider and rest.strip():
            text = rest.strip()
        elif prefix.strip().lower() in {"ollama", "openai", "anthropic"}:
            raise LlmSetupError(f"model prefix {prefix!r} does not match provider {provider}")
    if not text:
        raise LlmSetupError("model name is required")
    return text


def _optional_secret(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if len(text) > _MAX_KEY_CHARS:
        raise LlmSetupError("API key is too long")
    return text


def _resolve_api_key(provider: CloudProvider, api_key: str | None) -> str:
    submitted = _optional_secret(api_key)
    if submitted:
        return submitted
    variable = "OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"
    existing = env_value(variable)
    if existing:
        return existing
    raise LlmSetupError(
        f"{provider_label(provider)} needs an API key. Paste a key or save one in Add-on Options."
    )


def _ollama_model_names(payload: object) -> list[str]:
    if not isinstance(payload, dict):
        return []
    raw_models = payload.get("models")
    if not isinstance(raw_models, list):
        return []
    names: list[str] = []
    seen: set[str] = set()
    for item in raw_models:
        name = ""
        if isinstance(item, str):
            name = item.strip()
        elif isinstance(item, dict):
            name = str(item.get("name") or item.get("model") or "").strip()
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return names


def _ollama_unreachable(host: str, port: int) -> str:
    hint = ""
    if port == 11434 or port in {80, 443}:
        hint = (
            " If Ollama runs on another machine, start it with OLLAMA_HOST=0.0.0.0 "
            "so it accepts connections from Home Assistant."
        )
    return f"Cannot reach Ollama at {host}:{port}.{hint}"


def _scrub(message: str, extra: Iterable[str]) -> str:
    return redact_secrets(message, extra=extra)
