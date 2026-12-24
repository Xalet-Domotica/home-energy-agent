"""Bring-your-own-model factory for the advisor.

Model names use a provider prefix: ``ollama:<model>``, ``openai:<model>``, or
``anthropic:<model>``. Cloud API keys come from the environment. They are never
read from YAML. A Pydantic AI ``Model`` instance, including ``TestModel`` and
``FunctionModel``, is returned unchanged.

HTTP timeouts default to ``DEFAULT_LLM_TIMEOUT_SECONDS`` and can be overridden
with ``timeout=`` or ``ENERGY_ADVISOR_TIMEOUT_SECONDS``. Transport retries stay
on the OpenAI and Anthropic SDK defaults (``max_retries=2``).

``model_capabilities`` is the only place that records provider-family
differences, such as whether follow-up questions should attach tools.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Literal

import httpx2
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_LLM_TIMEOUT_SECONDS = 60.0
_OLLAMA_DUMMY_KEY = "ollama"
_SUPPORTED_PREFIXES = ("ollama", "openai", "anthropic")
_TIMEOUT_ENV = "ENERGY_ADVISOR_TIMEOUT_SECONDS"

ProviderName = Literal["ollama", "openai", "anthropic", "passthrough"]


@dataclass(frozen=True)
class ModelCapabilities:
    """Provider-family behaviour the harness may rely on.

    ``qa_uses_tools`` is false for local Ollama models. Smaller Ollama
    families often emit raw tool-call JSON as text, so follow-up questions
    receive the deterministic snapshot in the prompt instead.
    """

    provider: ProviderName
    qa_uses_tools: bool


def resolve_model(
    model_name: str | Model | None = None,
    *,
    timeout: float | None = None,
    ollama_base_url: str | None = None,
    api_key: str | None = None,
) -> Model:
    """Return a Pydantic AI model for ``model_name`` or ``ENERGY_ADVISOR_MODEL``.

    ``timeout`` is the HTTP timeout in seconds for ``ollama:``, ``openai:``,
    and ``anthropic:`` providers. When it is omitted, ``ENERGY_ADVISOR_TIMEOUT_SECONDS``
    is used, then ``DEFAULT_LLM_TIMEOUT_SECONDS``.

    ``ollama_base_url`` and ``api_key`` override the process environment for
    this call only. The web UI uses those overrides so a session apply does
    not mutate ``os.environ``.

    Raises ``ValueError`` when the name is missing, the provider prefix is
    unsupported, a cloud provider has no API key in the environment, or the
    resolved timeout is not a finite number greater than zero.
    """
    timeout_seconds = resolve_timeout(timeout)
    if isinstance(model_name, Model):
        return model_name

    raw = model_name if model_name is not None else os.environ.get("ENERGY_ADVISOR_MODEL")
    if raw is None or not str(raw).strip():
        raise ValueError(
            "missing model name: pass model_name or set ENERGY_ADVISOR_MODEL "
            "(for example ollama:llama3.2, openai:gpt-4o-mini, or anthropic:claude-sonnet-4-5)"
        )

    spec = str(raw).strip()
    if ":" not in spec:
        raise ValueError(
            f"unsupported model name {spec!r}: expected a provider prefix "
            f"({', '.join(prefix + ':<model>' for prefix in _SUPPORTED_PREFIXES)})"
        )

    prefix, _, model_id = spec.partition(":")
    prefix = prefix.strip().lower()
    model_id = model_id.strip()
    if not model_id:
        raise ValueError(f"model name {spec!r} is missing the model id after '{prefix}:'")

    if prefix == "ollama":
        return _stamp_provider(
            _ollama_model(model_id, timeout_seconds, base_url=ollama_base_url),
            "ollama",
        )
    if prefix == "openai":
        return _stamp_provider(
            _openai_model(model_id, timeout_seconds, api_key=api_key),
            "openai",
        )
    if prefix == "anthropic":
        return _stamp_provider(
            _anthropic_model(model_id, timeout_seconds, api_key=api_key),
            "anthropic",
        )
    raise ValueError(
        f"unsupported provider prefix {prefix!r} in {spec!r}: "
        f"supported prefixes are {', '.join(_SUPPORTED_PREFIXES)}"
    )


def model_capabilities(
    model_name: str | Model | None = None,
    *,
    resolved: Model | None = None,
) -> ModelCapabilities:
    """Return capability flags for a model spec or an already resolved model.

    Offline ``FunctionModel`` and ``TestModel`` doubles keep tool calling so
    existing tests stay on the cloud-style path even when the caller passed
    an ``ollama:`` name. A real Ollama transport disables tools for ``/api/ask``.
    """
    if resolved is not None and _is_test_double(resolved):
        return ModelCapabilities(provider="passthrough", qa_uses_tools=True)
    if isinstance(model_name, Model) and _is_test_double(model_name):
        return ModelCapabilities(provider="passthrough", qa_uses_tools=True)

    if isinstance(model_name, str):
        provider = _provider_from_spec(model_name)
    elif resolved is not None:
        provider = _provider_from_resolved(resolved)
    elif isinstance(model_name, Model):
        provider = _provider_from_resolved(model_name)
    else:
        provider = _provider_from_spec(None)
    if provider is None and resolved is not None:
        provider = _provider_from_resolved(resolved)
    if provider is None:
        provider = "passthrough"
    qa_uses_tools = provider != "ollama"
    override = _qa_mode_override()
    if override == "tools":
        qa_uses_tools = True
    elif override == "context":
        qa_uses_tools = False
    return ModelCapabilities(provider=provider, qa_uses_tools=qa_uses_tools)


def resolve_timeout(timeout: float | None = None) -> float:
    """Return the HTTP timeout in seconds.

    Order: explicit ``timeout``, then ``ENERGY_ADVISOR_TIMEOUT_SECONDS``, then
    ``DEFAULT_LLM_TIMEOUT_SECONDS``.
    """
    if timeout is not None:
        return _validated_timeout(timeout, source="timeout")
    raw = os.environ.get(_TIMEOUT_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_LLM_TIMEOUT_SECONDS
    return _validated_timeout(raw.strip(), source=_TIMEOUT_ENV)


def _validated_timeout(value: object, *, source: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(
            f"{source} must be a finite number of seconds greater than 0, got {value!r}"
        )
    if isinstance(value, str):
        try:
            seconds = float(value)
        except ValueError as exc:
            raise ValueError(
                f"{source} must be a finite number of seconds greater than 0, got {value!r}"
            ) from exc
    else:
        seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(
            f"{source} must be a finite number of seconds greater than 0, got {value!r}"
        )
    return seconds


def _http_client(timeout_seconds: float) -> httpx2.AsyncClient:
    # Both providers use the httpx2 client. A legacy httpx.AsyncClient is
    # rejected by AnthropicProvider and deprecated for OpenAIProvider.
    return httpx2.AsyncClient(timeout=timeout_seconds)


def _ollama_model(
    model_id: str,
    timeout_seconds: float,
    *,
    base_url: str | None = None,
) -> OpenAIChatModel:
    resolved_url = (base_url or "").strip() or (
        os.environ.get("OLLAMA_BASE_URL", "").strip() or DEFAULT_OLLAMA_BASE_URL
    )
    return OpenAIChatModel(
        model_id,
        provider=OpenAIProvider(
            base_url=resolved_url,
            api_key=_OLLAMA_DUMMY_KEY,
            http_client=_http_client(timeout_seconds),
        ),
    )


def _openai_model(
    model_id: str,
    timeout_seconds: float,
    *,
    api_key: str | None = None,
) -> OpenAIChatModel:
    key = _require_key("OPENAI_API_KEY", "openai", api_key)
    return OpenAIChatModel(
        model_id,
        provider=OpenAIProvider(api_key=key, http_client=_http_client(timeout_seconds)),
    )


def _anthropic_model(
    model_id: str,
    timeout_seconds: float,
    *,
    api_key: str | None = None,
) -> AnthropicModel:
    key = _require_key("ANTHROPIC_API_KEY", "anthropic", api_key)
    return AnthropicModel(
        model_id,
        provider=AnthropicProvider(api_key=key, http_client=_http_client(timeout_seconds)),
    )


def _require_key(variable: str, provider: str, override: str | None) -> str:
    value = (override or "").strip() or os.environ.get(variable, "").strip()
    if not value:
        raise ValueError(
            f"{variable} is required for {provider} models and is not read from config YAML"
        )
    return value


_PROVIDER_ATTR = "_energy_advisor_provider"
_QA_MODE_ENV = "ENERGY_ADVISOR_QA_MODE"


def _stamp_provider(model: Model, provider: ProviderName) -> Model:
    """Record the provider chosen by ``resolve_model`` on the transport object."""
    object.__setattr__(model, _PROVIDER_ATTR, provider)
    return model


def _qa_mode_override() -> str | None:
    raw = os.environ.get(_QA_MODE_ENV, "").strip().lower()
    if not raw:
        return None
    if raw not in {"tools", "context"}:
        raise ValueError(f"{_QA_MODE_ENV} must be 'tools' or 'context', got {raw!r}")
    return raw


def _is_test_double(model: Model) -> bool:
    return isinstance(model, (FunctionModel, TestModel))


def _provider_from_spec(model_name: str | Model | None) -> ProviderName | None:
    raw = model_name if isinstance(model_name, str) else os.environ.get("ENERGY_ADVISOR_MODEL")
    if raw is None or not str(raw).strip() or ":" not in str(raw):
        return None
    prefix = str(raw).strip().partition(":")[0].strip().lower()
    if prefix in _SUPPORTED_PREFIXES:
        return prefix  # type: ignore[return-value]
    return None


def _provider_from_resolved(model: Model) -> ProviderName | None:
    if _is_test_double(model):
        return "passthrough"
    stamped = getattr(model, _PROVIDER_ATTR, None)
    if stamped in _SUPPORTED_PREFIXES:
        return stamped  # type: ignore[return-value]
    base_url = str(getattr(model, "base_url", "") or "").rstrip("/")
    if not base_url:
        return None
    configured = (os.environ.get("OLLAMA_BASE_URL", "").strip() or DEFAULT_OLLAMA_BASE_URL).rstrip(
        "/"
    )
    if base_url == configured:
        return "ollama"
    if "openai.com" in base_url:
        return "openai"
    return None
