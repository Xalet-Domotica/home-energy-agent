"""Bring-your-own-model factory for the advisor.

Model names use a provider prefix: ``ollama:<model>``, ``openai:<model>``, or
``anthropic:<model>``. Cloud API keys come from the environment. They are never
read from YAML. A Pydantic AI ``Model`` instance, including ``TestModel`` and
``FunctionModel``, is returned unchanged.
"""

from __future__ import annotations

import os

from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
_OLLAMA_DUMMY_KEY = "ollama"
_SUPPORTED_PREFIXES = ("ollama", "openai", "anthropic")


def resolve_model(model_name: str | Model | None = None) -> Model:
    """Return a Pydantic AI model for ``model_name`` or ``ENERGY_ADVISOR_MODEL``.

    Raises ``ValueError`` when the name is missing, the provider prefix is
    unsupported, or a cloud provider has no API key in the environment.
    """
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
        return _ollama_model(model_id)
    if prefix == "openai":
        return _openai_model(model_id)
    if prefix == "anthropic":
        return _anthropic_model(model_id)
    raise ValueError(
        f"unsupported provider prefix {prefix!r} in {spec!r}: "
        f"supported prefixes are {', '.join(_SUPPORTED_PREFIXES)}"
    )


def _ollama_model(model_id: str) -> OpenAIChatModel:
    base_url = os.environ.get("OLLAMA_BASE_URL", "").strip() or DEFAULT_OLLAMA_BASE_URL
    return OpenAIChatModel(
        model_id,
        provider=OpenAIProvider(base_url=base_url, api_key=_OLLAMA_DUMMY_KEY),
    )


def _openai_model(model_id: str) -> OpenAIChatModel:
    api_key = _require_env_key("OPENAI_API_KEY", "openai")
    return OpenAIChatModel(model_id, provider=OpenAIProvider(api_key=api_key))


def _anthropic_model(model_id: str) -> AnthropicModel:
    api_key = _require_env_key("ANTHROPIC_API_KEY", "anthropic")
    return AnthropicModel(model_id, provider=AnthropicProvider(api_key=api_key))


def _require_env_key(variable: str, provider: str) -> str:
    value = os.environ.get(variable, "").strip()
    if not value:
        raise ValueError(
            f"{variable} is required for {provider} models and is not read from config YAML"
        )
    return value
