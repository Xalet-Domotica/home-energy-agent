"""Home Assistant add-on launcher.

Reads Supervisor ``/data/options.json``, maps the options onto environment
variables and ``energy-advisor serve`` flags, and starts the Ingress web UI.
Secrets from the options file are copied into the environment and never
printed.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any

from energy_advisor.ha_env import redact_secrets

DEFAULT_OPTIONS_PATH = Path("/data/options.json")
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8099
# The Supervisor's address on the add-on network. Ingress requests come from it.
SUPERVISOR_INGRESS_IP = "172.30.32.2"
# ``/data`` is the add-on's private storage and survives restarts and updates.
DEFAULT_EVENTS_DB = Path("/data/events.db")
_ENV_FROM_OPTIONS = {
    "model": "ENERGY_ADVISOR_MODEL",
    "ollama_base_url": "OLLAMA_BASE_URL",
    "openai_api_key": "OPENAI_API_KEY",
    "anthropic_api_key": "ANTHROPIC_API_KEY",
    "timezone": "ENERGY_ADVISOR_TIMEZONE",
}


class AddonOptionsError(ValueError):
    """Add-on options are missing or invalid."""


def options_path() -> Path:
    """Return the options file path. Tests may override ``ENERGY_ADVISOR_OPTIONS``."""
    override = os.environ.get("ENERGY_ADVISOR_OPTIONS", "").strip()
    return Path(override) if override else DEFAULT_OPTIONS_PATH


def load_options(path: Path | None = None) -> dict[str, Any]:
    """Load and validate ``options.json``. Missing files raise ``AddonOptionsError``."""
    resolved = path or options_path()
    if not resolved.is_file():
        raise AddonOptionsError(f"add-on options file not found: {resolved}")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AddonOptionsError(f"add-on options file is not valid JSON: {resolved}") from exc
    if not isinstance(payload, dict):
        raise AddonOptionsError("add-on options must be a JSON object")
    validate_options(payload)
    return payload


def validate_options(options: Mapping[str, Any]) -> None:
    """Reject option combinations the serve CLI cannot run."""
    language = str(options.get("language") or "en").strip() or "en"
    if language not in {"en", "es"}:
        raise AddonOptionsError("language must be 'en' or 'es'")

    timeout = options.get("timeout")
    if timeout is not None and timeout != "":
        try:
            seconds = float(timeout)
        except (TypeError, ValueError) as exc:
            raise AddonOptionsError("timeout must be a number of seconds greater than 0") from exc
        if seconds <= 0:
            raise AddonOptionsError("timeout must be a number of seconds greater than 0")

    _as_bool(options.get("allow_automation_apply"), default=False)
    _as_text_list(options, "protected_entities")
    demo = _as_bool(options.get("demo"), default=False)
    auto_discover = _as_bool(options.get("auto_discover"), default=True)
    config_path = _optional_text(options.get("config_path"))
    if demo and config_path:
        raise AddonOptionsError("demo cannot be combined with config_path")
    if not demo and not auto_discover and not config_path:
        raise AddonOptionsError("enable demo or auto_discover, or set config_path")
    if config_path and not Path(config_path).is_file():
        raise AddonOptionsError(f"config file not found: {config_path}")


def apply_options_to_environ(
    options: Mapping[str, Any],
    environ: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Copy non-empty options into environment variables. Returns the applied map."""
    env = os.environ if environ is None else environ
    applied: dict[str, str] = {}
    for option_name, env_name in _ENV_FROM_OPTIONS.items():
        value = _optional_text(options.get(option_name))
        if value is None:
            continue
        env[env_name] = value
        applied[env_name] = value
    timeout = options.get("timeout")
    if timeout is not None and timeout != "":
        env["ENERGY_ADVISOR_TIMEOUT_SECONDS"] = str(timeout)
        applied["ENERGY_ADVISOR_TIMEOUT_SECONDS"] = str(timeout)
    return applied


def serve_argv(options: Mapping[str, Any]) -> list[str]:
    """Translate add-on options into ``energy-advisor serve`` arguments."""
    validate_options(options)
    argv = ["serve", "--host", DEFAULT_HOST, "--port", str(DEFAULT_PORT)]
    argv.append(f"--write-client={SUPERVISOR_INGRESS_IP}")

    demo = _as_bool(options.get("demo"), default=False)
    auto_discover = _as_bool(options.get("auto_discover"), default=True)
    config_path = _optional_text(options.get("config_path"))
    if demo:
        argv.append("--demo")
    elif config_path:
        argv.extend(["--config", config_path])
    elif auto_discover:
        argv.append("--auto-discover")

    if _as_bool(options.get("no_llm"), default=True):
        argv.append("--no-llm")

    model = _optional_text(options.get("model"))
    if model and "--no-llm" not in argv:
        argv.extend(["--model", model])

    language = str(options.get("language") or "en").strip() or "en"
    argv.extend(["--language", language])

    timezone = _optional_text(options.get("timezone"))
    if timezone:
        argv.extend(["--timezone", timezone])

    timeout = options.get("timeout")
    if timeout is not None and timeout != "" and "--no-llm" not in argv:
        argv.extend(["--timeout", str(timeout)])

    charger = _optional_text(options.get("ev_charger_entity"))
    if charger:
        argv.extend(["--ev-charger-entity", charger])
    battery = _optional_text(options.get("battery_soc_entity"))
    if battery:
        argv.extend(["--battery-soc-entity", battery])
    if _as_bool(options.get("allow_automation_apply"), default=False):
        argv.append("--allow-automation-apply")
    # One token each, so a value that starts with "-" cannot become a flag.
    argv.extend(
        f"--protected-entity={glob}" for glob in _as_text_list(options, "protected_entities")
    )
    # Demo proposals never enter the event log.
    if not demo:
        argv.extend(["--events-db", str(DEFAULT_EVENTS_DB)])
    return argv


def public_options_summary(options: Mapping[str, Any]) -> str:
    """Return a log line that never includes API keys or tokens."""
    demo = _as_bool(options.get("demo"), default=False)
    auto_discover = _as_bool(options.get("auto_discover"), default=True)
    config_path = _optional_text(options.get("config_path"))
    if demo:
        source = "demo"
    elif config_path:
        source = "config"
    elif auto_discover:
        source = "auto-discover"
    else:
        source = "unset"
    no_llm = _as_bool(options.get("no_llm"), default=True)
    language = str(options.get("language") or "en").strip() or "en"
    model = _optional_text(options.get("model")) or ""
    return (
        f"starting Xalet Energy add-on source={source} "
        f"no_llm={str(no_llm).lower()} language={language} model={model or '-'}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Load add-on options and start ``energy-advisor serve``."""
    del argv
    try:
        options = load_options()
        apply_options_to_environ(options)
        print(public_options_summary(options), flush=True)
        from energy_advisor.cli import main as cli_main

        return cli_main(serve_argv(options))
    except Exception as exc:
        message = redact_secrets(str(exc).strip() or exc.__class__.__name__)
        print(message, file=sys.stderr)
        return 1


def _as_bool(value: object, *, default: bool) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    raise AddonOptionsError(f"expected a boolean option, got {value!r}")


def _as_text_list(options: Mapping[str, Any], name: str) -> tuple[str, ...]:
    """Return a list option, unchanged. A missing key is an empty list."""
    value = options.get(name, [])
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise AddonOptionsError(f"{name} must be a list of strings")
    return tuple(value)


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


if __name__ == "__main__":
    raise SystemExit(main())
