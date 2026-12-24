"""Resolve Home Assistant credentials from the environment.

Standalone installs set ``HA_URL`` and ``HA_TOKEN``. Inside a Home Assistant
add-on, Supervisor injects ``SUPERVISOR_TOKEN`` and proxies Core at
``http://supervisor/core``. Explicit ``HA_URL`` and ``HA_TOKEN`` always win.
Secrets listed in ``SECRET_ENV_VARS`` are stripped from logs and errors.
"""

from __future__ import annotations

import os
from collections.abc import Iterable

SUPERVISOR_CORE_URL = "http://supervisor/core"
SECRET_ENV_VARS = (
    "HA_TOKEN",
    "SUPERVISOR_TOKEN",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
)


def env_value(name: str) -> str:
    """Return a stripped environment value, or ``""`` when unset."""
    return os.environ.get(name, "").strip()


def resolve_home_assistant_auth() -> tuple[str, str]:
    """Return ``(base_url, token)`` for the read-only Home Assistant client.

    When both ``HA_URL`` and ``HA_TOKEN`` are set, those values are used
    unchanged. When neither is set and ``SUPERVISOR_TOKEN`` is present, the
    Supervisor Core proxy is used. Blank values count as missing.
    """
    url = env_value("HA_URL")
    token = env_value("HA_TOKEN")
    if url and token:
        return url, token

    supervisor_token = env_value("SUPERVISOR_TOKEN")
    if not url and not token and supervisor_token:
        return SUPERVISOR_CORE_URL, supervisor_token

    missing = [name for name, value in (("HA_URL", url), ("HA_TOKEN", token)) if not value]
    names = ", ".join(missing)
    raise ValueError(
        f"missing Home Assistant environment variable(s): {names}. "
        "Set HA_URL and HA_TOKEN in the environment; they are not read from config YAML."
    )


def redact_secrets(message: str, extra: Iterable[str] = ()) -> str:
    """Replace environment secrets in ``message`` with ``[REDACTED]``."""
    secrets = [env_value(name) for name in SECRET_ENV_VARS]
    secrets.extend(item.strip() for item in extra if item and str(item).strip())
    for secret in sorted({secret for secret in secrets if secret}, key=len, reverse=True):
        message = message.replace(secret, "[REDACTED]")
    return message
