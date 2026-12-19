"""Bring-your-own-model factory for the advisor.

Model names use a provider prefix: ``ollama:<model>``, ``openai:<model>``, or
``anthropic:<model>``. Cloud API keys come from the environment. They are never
read from YAML. A Pydantic AI ``Model`` instance, including ``TestModel`` and
``FunctionModel``, is returned unchanged.

HTTP timeouts default to ``DEFAULT_LLM_TIMEOUT_SECONDS`` and can be overridden
with ``timeout=`` or ``ENERGY_ADVISOR_TIMEOUT_SECONDS``. Transport retries stay
on the OpenAI and Anthropic SDK defaults (``max_retries=2``).
"""

from __future__ import annotations

import math
import os

import httpx2
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_LLM_TIMEOUT_SECONDS = 60.0
_OLLAMA_DUMMY_KEY = "ollama"
_SUPPORTED_PREFIXES = ("ollama", "openai", "anthropic")
_TIMEOUT_ENV = "ENERGY_ADVISOR_TIMEOUT_SECONDS"


def resolve_model(
    model_name: str | Model | None = None,
    *,
    timeout: float | None = None,
) -> Model:
    """Return a Pydantic AI model for ``model_name`` or ``ENERGY_ADVISOR_MODEL``.

    ``timeout`` is the HTTP timeout in seconds for ``ollama:``, ``openai:``,
    and ``anthropic:`` providers. When it is omitted, ``ENERGY_ADVISOR_TIMEOUT_SECONDS``
    is used, then ``DEFAULT_LLM_TIMEOUT_SECONDS``.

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
        return _ollama_model(model_id, timeout_seconds)
    if prefix == "openai":
        return _openai_model(model_id, timeout_seconds)
    if prefix == "anthropic":
        return _anthropic_model(model_id, timeout_seconds)
    raise ValueError(
        f"unsupported provider prefix {prefix!r} in {spec!r}: "
        f"supported prefixes are {', '.join(_SUPPORTED_PREFIXES)}"
    )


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


def _ollama_model(model_id: str, timeout_seconds: float) -> OpenAIChatModel:
    base_url = os.environ.get("OLLAMA_BASE_URL", "").strip() or DEFAULT_OLLAMA_BASE_URL
    return OpenAIChatModel(
        model_id,
        provider=OpenAIProvider(
            base_url=base_url,
            api_key=_OLLAMA_DUMMY_KEY,
            http_client=_http_client(timeout_seconds),
        ),
    )


def _openai_model(model_id: str, timeout_seconds: float) -> OpenAIChatModel:
    api_key = _require_env_key("OPENAI_API_KEY", "openai")
    return OpenAIChatModel(
        model_id,
        provider=OpenAIProvider(api_key=api_key, http_client=_http_client(timeout_seconds)),
    )


def _anthropic_model(model_id: str, timeout_seconds: float) -> AnthropicModel:
    api_key = _require_env_key("ANTHROPIC_API_KEY", "anthropic")
    return AnthropicModel(
        model_id,
        provider=AnthropicProvider(api_key=api_key, http_client=_http_client(timeout_seconds)),
    )


def _require_env_key(variable: str, provider: str) -> str:
    value = os.environ.get(variable, "").strip()
    if not value:
        raise ValueError(
            f"{variable} is required for {provider} models and is not read from config YAML"
        )
    return value
