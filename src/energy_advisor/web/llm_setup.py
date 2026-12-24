"""Probe and apply language-model settings for the Ingress web UI.

Ollama discovery calls the native ``GET /api/tags`` endpoint. OpenAI and
Anthropic checks use a lightweight authenticated models request. API keys
are never returned, logged, or included in error text. Session apply keeps
overrides on a per-app settings object instead of mutating ``os.environ``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal
from urllib.parse import urlparse, urlunparse

import httpx

from energy_advisor.agent.llm import DEFAULT_OLLAMA_BASE_URL
from energy_advisor.ha_env import env_value, redact_secrets

ProviderName = Literal["none", "ollama", "openai", "anthropic"]
CloudProvider = Literal["openai", "anthropic"]

PROBE_TIMEOUT_SECONDS = 8.0
MAX_PROBE_BYTES = 1_000_000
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
    """A user-facing model setup failure with a stable code and English text."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "llm_error",
        params: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.params = dict(params or {})


@dataclass
class RuntimeLlm:
    """Per-app model settings. Secrets stay in this object and are never serialized."""

    no_llm: bool
    model: str | None
    ollama_base_url: str
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    applied: bool = False

    def api_key_for(self, model: str | None) -> str | None:
        provider, _model_id = parse_model_spec(model)
        if provider == "openai":
            return self.openai_api_key or None
        if provider == "anthropic":
            return self.anthropic_api_key or None
        return None

    def secrets(self) -> tuple[str, ...]:
        return tuple(value for value in (self.openai_api_key, self.anthropic_api_key) if value)


def runtime_from_startup(*, no_llm: bool, model: str | None) -> RuntimeLlm:
    """Build session settings from serve flags and the process environment."""
    resolved_model = model if model is not None else env_value("ENERGY_ADVISOR_MODEL") or None
    return RuntimeLlm(
        no_llm=no_llm,
        model=resolved_model,
        ollama_base_url=env_value("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL,
        openai_api_key=env_value("OPENAI_API_KEY"),
        anthropic_api_key=env_value("ANTHROPIC_API_KEY"),
    )


def current_ollama_base_url(runtime: RuntimeLlm | None = None) -> str:
    """Return the configured Ollama URL, or the local default."""
    if runtime is not None and runtime.ollama_base_url:
        return runtime.ollama_base_url
    return env_value("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL


def key_configured(provider: CloudProvider, runtime: RuntimeLlm | None = None) -> bool:
    """Return whether the cloud provider already has an API key."""
    if runtime is not None:
        key = runtime.openai_api_key if provider == "openai" else runtime.anthropic_api_key
        if key:
            return True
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


def llm_status(runtime: RuntimeLlm) -> dict[str, Any]:
    """Return a secret-free snapshot of the current model setup."""
    provider, model_id = parse_model_spec(runtime.model)
    if runtime.no_llm:
        active: ProviderName = "none"
    elif provider != "none":
        active = provider
    else:
        active = "none"
    return {
        "provider": active,
        "model": model_id,
        "model_spec": None if provider == "none" else f"{provider}:{model_id}",
        "no_llm": runtime.no_llm,
        "llm_configured": llm_ready(runtime),
        "ollama_base_url": current_ollama_base_url(runtime),
        "openai_key_configured": key_configured("openai", runtime),
        "anthropic_key_configured": key_configured("anthropic", runtime),
        "openai_models": list(OPENAI_DEFAULT_MODELS),
        "anthropic_models": list(ANTHROPIC_DEFAULT_MODELS),
        "session_applied": runtime.applied,
        "persist_hint": PERSIST_HINT,
    }


def llm_ready(runtime: RuntimeLlm) -> bool:
    """Return whether the session can call a language model."""
    provider, model_id = parse_model_spec(runtime.model)
    if provider == "none" or not model_id:
        return False
    if provider == "ollama":
        return True
    return key_configured(provider, runtime)  # type: ignore[arg-type]


def validate_http_url(raw: str | None, *, field: str = "URL") -> str:
    """Return a cleaned http(s) URL or raise ``LlmSetupError``."""
    if raw is None or not str(raw).strip():
        raise LlmSetupError(f"{field} is required", code="url_required", params={"field": field})
    text = str(raw).strip()
    if len(text) > _MAX_URL_CHARS:
        raise LlmSetupError(f"{field} is too long", code="url_too_long", params={"field": field})
    if any(ord(char) < 32 for char in text):
        raise LlmSetupError(
            f"{field} contains invalid characters",
            code="url_invalid_chars",
            params={"field": field},
        )
    parsed = urlparse(text)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        raise LlmSetupError(
            f"{field} must start with http:// or https://",
            code="url_scheme",
            params={"field": field},
        )
    if parsed.username or parsed.password:
        raise LlmSetupError(
            f"{field} must not include a username or password",
            code="url_credentials",
            params={"field": field},
        )
    if not parsed.hostname:
        raise LlmSetupError(
            f"{field} is missing a host",
            code="url_host",
            params={"field": field},
        )
    if parsed.query or parsed.fragment:
        raise LlmSetupError(
            f"{field} must not include a query or fragment",
            code="url_query",
            params={"field": field},
        )
    try:
        port = parsed.port
    except ValueError as exc:
        raise LlmSetupError(
            f"{field} has an invalid port",
            code="url_invalid_port",
            params={"field": field},
        ) from exc
    if port is not None and not 1 <= port <= 65535:
        raise LlmSetupError(
            f"{field} has an invalid port",
            code="url_invalid_port",
            params={"field": field},
        )
    return text.rstrip("/")


def normalize_ollama_urls(
    base_url: str | None,
    *,
    runtime: RuntimeLlm | None = None,
) -> tuple[str, str]:
    """Return ``(openai_compat_url, native_base_url)`` for an Ollama host.

    Both ``http://host:11434`` and ``http://host:11434/v1`` are accepted.
    """
    raw = (base_url or "").strip() or current_ollama_base_url(runtime)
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
    runtime: RuntimeLlm | None = None,
) -> dict[str, Any]:
    """Call Ollama ``GET /api/tags`` and return installed model names."""
    openai_url, native_url = normalize_ollama_urls(base_url, runtime=runtime)
    parsed = urlparse(native_url)
    host = parsed.hostname or "unknown"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    tags_url = f"{native_url}/api/tags"
    owns_client = client is None
    http = client or httpx.Client(timeout=timeout, follow_redirects=False)
    try:
        status_code, payload = _read_json_capped(http, tags_url)
    except LlmSetupError:
        raise
    except httpx.TimeoutException as exc:
        raise LlmSetupError(
            f"Timed out connecting to Ollama at {host}:{port}. "
            "Check that Ollama is running and reachable from this add-on.",
            code="ollama_timeout",
            params={"host": host, "port": port},
        ) from exc
    except httpx.ConnectError as exc:
        raise LlmSetupError(
            _ollama_unreachable(host, port),
            code="ollama_unreachable",
            params={"host": host, "port": port},
        ) from exc
    except httpx.HTTPError as exc:
        raise LlmSetupError(
            redact_secrets(
                f"Could not reach Ollama at {host}:{port}. "
                "Check the URL and that Ollama is listening on the network."
            ),
            code="ollama_http_error",
            params={"host": host, "port": port},
        ) from exc
    finally:
        if owns_client:
            http.close()

    if status_code >= 400:
        raise LlmSetupError(
            f"Ollama at {host}:{port} returned HTTP {status_code}. "
            "Confirm the base URL and that this is an Ollama server.",
            code="ollama_bad_status",
            params={"host": host, "port": port, "status": status_code},
        )
    if payload is None:
        raise LlmSetupError(
            f"Ollama at {host}:{port} did not return a model list. "
            "Confirm the base URL points at Ollama, not another service.",
            code="ollama_bad_payload",
            params={"host": host, "port": port},
        )
    models = _ollama_model_names(payload)
    if not models:
        message = (
            f"Connected to Ollama at {host}:{port}, but no models are installed. "
            "Run ollama pull llama3.2 (or another model) and try again."
        )
        code = "ollama_no_models"
    else:
        message = f"Connected to Ollama at {host}:{port}. Found {len(models)} model(s)."
        code = "ollama_connected"
    return {
        "ok": True,
        "code": code,
        "params": {"host": host, "port": port, "count": len(models)},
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
    runtime: RuntimeLlm | None = None,
) -> dict[str, Any]:
    """Check that a cloud provider accepts the configured or submitted API key."""
    key = _resolve_api_key(provider, api_key, runtime=runtime)
    extra = (key,)
    owns_client = client is None
    http = client or httpx.Client(timeout=timeout, follow_redirects=False)
    headers = (
        {"Authorization": f"Bearer {key}"}
        if provider == "openai"
        else {"x-api-key": key, "anthropic-version": ANTHROPIC_VERSION}
    )
    url = OPENAI_MODELS_URL if provider == "openai" else ANTHROPIC_MODELS_URL
    try:
        status_code, _payload = _read_json_capped(http, url, headers=headers)
    except LlmSetupError:
        raise
    except httpx.TimeoutException as exc:
        raise LlmSetupError(
            f"Timed out connecting to {provider_label(provider)}. Try again in a moment.",
            code="cloud_timeout",
            params={"provider": provider},
        ) from exc
    except httpx.HTTPError as exc:
        raise LlmSetupError(
            _scrub(
                f"Could not reach {provider_label(provider)}. Check network access and try again.",
                extra,
            ),
            code="cloud_unreachable",
            params={"provider": provider},
        ) from exc
    finally:
        if owns_client:
            http.close()

    if status_code in {401, 403}:
        raise LlmSetupError(
            f"{provider_label(provider)} rejected the API key. Check the key and try again.",
            code="cloud_auth",
            params={"provider": provider},
        )
    if status_code >= 400:
        raise LlmSetupError(
            f"{provider_label(provider)} returned HTTP {status_code}. Try again later.",
            code="cloud_bad_status",
            params={"provider": provider, "status": status_code},
        )
    return {
        "ok": True,
        "code": "cloud_accepted",
        "params": {"provider": provider},
        "provider": provider,
        "message": f"{provider_label(provider)} accepted the API key.",
        "key_configured": True,
    }


def apply_runtime_config(
    runtime: RuntimeLlm,
    *,
    provider: str,
    model: str | None = None,
    ollama_base_url: str | None = None,
    api_key: str | None = None,
) -> RuntimeLlm:
    """Return updated session settings. Does not mutate ``os.environ``."""
    chosen = _normalize_provider(provider)
    if chosen == "none":
        return replace(runtime, no_llm=True, applied=True)

    model_id = _normalize_model_id(model, chosen)
    if chosen == "ollama":
        openai_url, _native = normalize_ollama_urls(ollama_base_url, runtime=runtime)
        return replace(
            runtime,
            no_llm=False,
            model=f"ollama:{model_id}",
            ollama_base_url=openai_url,
            applied=True,
        )

    submitted = _optional_secret(api_key)
    openai_key = runtime.openai_api_key
    anthropic_key = runtime.anthropic_api_key
    if submitted and chosen == "openai":
        openai_key = submitted
    if submitted and chosen == "anthropic":
        anthropic_key = submitted
    updated = replace(
        runtime,
        no_llm=False,
        model=f"{chosen}:{model_id}",
        openai_api_key=openai_key,
        anthropic_api_key=anthropic_key,
        applied=True,
    )
    if not key_configured(chosen, updated):
        label = provider_label(chosen)
        raise LlmSetupError(
            f"{label} needs an API key. Paste a key or save one in Add-on Options.",
            code="cloud_key_required",
            params={"provider": chosen},
        )
    return updated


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
        elif isinstance(value, dict):
            cleaned[key] = scrub_payload(value, extra=extras)
        else:
            cleaned[key] = value
    return cleaned


def error_payload(exc: LlmSetupError, extra: Iterable[str] = ()) -> dict[str, Any]:
    """Return a secret-free error body with a stable translation code."""
    return {
        "error": redact_secrets(str(exc), extra=extra),
        "code": exc.code,
        "params": scrub_payload(exc.params, extra=extra),
    }


def _read_json_capped(
    http: httpx.Client,
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
) -> tuple[int, object | None]:
    """GET ``url`` and parse JSON, aborting if the body exceeds ``MAX_PROBE_BYTES``."""
    with http.stream("GET", url, headers=headers) as response:
        length = response.headers.get("content-length")
        if length is not None:
            try:
                declared = int(length)
            except ValueError:
                declared = 0
            if declared > MAX_PROBE_BYTES:
                raise LlmSetupError(
                    "The provider response is too large to read safely.",
                    code="response_too_large",
                )
        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_bytes():
            total += len(chunk)
            if total > MAX_PROBE_BYTES:
                raise LlmSetupError(
                    "The provider response is too large to read safely.",
                    code="response_too_large",
                )
            chunks.append(chunk)
        body = b"".join(chunks)
        if not body:
            return response.status_code, None
        try:
            return response.status_code, json.loads(body)
        except ValueError:
            return response.status_code, None


def _normalize_provider(provider: str) -> ProviderName:
    chosen = str(provider or "").strip().lower()
    if chosen in {"none", "deterministic", "no-llm", "no_llm"}:
        return "none"
    if chosen in {"ollama", "openai", "anthropic"}:
        return chosen  # type: ignore[return-value]
    raise LlmSetupError(
        "provider must be none, ollama, openai, or anthropic",
        code="provider_invalid",
    )


def _normalize_model_id(model: str | None, provider: ProviderName) -> str:
    if model is None or not str(model).strip():
        raise LlmSetupError("model name is required", code="model_required")
    text = str(model).strip()
    if len(text) > _MAX_MODEL_CHARS:
        raise LlmSetupError("model name is too long", code="model_too_long")
    if any(ord(char) < 32 for char in text):
        raise LlmSetupError("model name contains invalid characters", code="model_invalid")
    if ":" in text:
        prefix, _, rest = text.partition(":")
        if prefix.strip().lower() == provider and rest.strip():
            text = rest.strip()
        elif prefix.strip().lower() in {"ollama", "openai", "anthropic"}:
            raise LlmSetupError(
                f"model prefix {prefix!r} does not match provider {provider}",
                code="model_prefix_mismatch",
                params={"prefix": prefix, "provider": provider},
            )
    if not text:
        raise LlmSetupError("model name is required", code="model_required")
    return text


def _optional_secret(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if len(text) > _MAX_KEY_CHARS:
        raise LlmSetupError("API key is too long", code="key_too_long")
    return text


def _resolve_api_key(
    provider: CloudProvider,
    api_key: str | None,
    *,
    runtime: RuntimeLlm | None,
) -> str:
    submitted = _optional_secret(api_key)
    if submitted:
        return submitted
    if runtime is not None:
        existing = runtime.openai_api_key if provider == "openai" else runtime.anthropic_api_key
        if existing:
            return existing
    variable = "OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"
    fallback = env_value(variable)
    if fallback:
        return fallback
    raise LlmSetupError(
        f"{provider_label(provider)} needs an API key. Paste a key or save one in Add-on Options.",
        code="cloud_key_required",
        params={"provider": provider},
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
