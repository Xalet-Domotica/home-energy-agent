"""Command-line interface for the read-only energy advisor.

``energy-advisor analyze`` loads a YAML config, discovers one from the Home
Assistant Energy Dashboard, or uses the built-in demo home, then runs the
deterministic engine and optionally asks the language-model advisor to
explain the result. ``energy-advisor discover`` prints that mapped YAML.
``energy-advisor serve`` starts the local read-only web UI.
Secrets stay in the environment. Expected user errors print a short message
on stderr and never dump a traceback or a token.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import httpx
import httpx2
import yaml
from pydantic import ValidationError
from pydantic_ai.exceptions import AgentRunError

from energy_advisor.agent.advisor import run_analysis_sync
from energy_advisor.agent.deps import AdvisorDeps
from energy_advisor.config import AdvisorConfig, apply_entity_overrides, load_config
from energy_advisor.demo_data import DemoDataSource, demo_advisor_config
from energy_advisor.formatters import (
    DeterministicResult,
    Language,
    OutputFormat,
    format_deterministic,
    format_energy_report,
)
from energy_advisor.ha_client import HomeAssistantClient, HomeAssistantError
from energy_advisor.ha_env import redact_secrets
from energy_advisor.inventory.discovery import (
    discover_from_env,
    notes_after_entity_overrides,
)
from energy_advisor.inventory.energy_prefs import config_to_yaml
from energy_advisor.inventory.models import DiscoveryError, DiscoveryResult

_RUNTIME_ERRORS = (
    HomeAssistantError,
    DiscoveryError,
    AgentRunError,
    httpx.HTTPError,
    httpx2.HTTPError,
    ValueError,
    ValidationError,
    yaml.YAMLError,
    OSError,
)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2


class CliError(Exception):
    """An expected CLI failure with a message safe to print on stderr."""

    def __init__(self, message: str, exit_code: int = EXIT_ERROR) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, run ``analyze``, and return a process exit code."""
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return EXIT_OK
        return int(code) if isinstance(code, int) else EXIT_USAGE

    if args.command not in {"analyze", "discover", "serve"}:
        parser.print_help(sys.stderr)
        return EXIT_USAGE

    if args.command == "serve":
        try:
            run_serve(args)
        except CliError as exc:
            print(_public_error(exc), file=sys.stderr)
            return exc.exit_code
        except _RUNTIME_ERRORS as exc:
            print(_public_error(exc), file=sys.stderr)
            return EXIT_ERROR
        except KeyboardInterrupt:
            return EXIT_OK
        except Exception as exc:
            print(_public_error(exc), file=sys.stderr)
            return EXIT_ERROR
        return EXIT_OK

    try:
        output = run_discover(args) if args.command == "discover" else run_analyze(args)
    except CliError as exc:
        print(_public_error(exc), file=sys.stderr)
        return exc.exit_code
    except _RUNTIME_ERRORS as exc:
        print(_public_error(exc), file=sys.stderr)
        return EXIT_ERROR
    except Exception as exc:
        print(_public_error(exc), file=sys.stderr)
        return EXIT_ERROR

    sys.stdout.write(output)
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    """Return the ``energy-advisor`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="energy-advisor",
        description="Read-only Home Assistant energy advisor.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    analyze = subparsers.add_parser(
        "analyze",
        help="Analyse a date window and print the summary.",
    )
    _add_source_arguments(analyze)
    analyze.add_argument(
        "--days",
        type=_positive_int,
        default=7,
        help="Analysis window in days (default: 7).",
    )
    analyze.add_argument(
        "--no-llm",
        action="store_true",
        help="Print engine metrics, findings, and sensor health. No model or API key.",
    )
    _add_advisor_arguments(analyze)
    analyze.add_argument(
        "--format",
        dest="output_format",
        choices=("markdown", "text", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    discover = subparsers.add_parser(
        "discover",
        help="Print a YAML config mapped from the Home Assistant Energy Dashboard.",
    )
    discover.add_argument(
        "--format",
        dest="output_format",
        choices=("yaml", "json"),
        default="yaml",
        help="Discovery output format (default: yaml).",
    )
    serve = subparsers.add_parser(
        "serve",
        help="Start the local read-only web UI.",
    )
    serve.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address (default: 127.0.0.1). Use 0.0.0.0 in Docker or Home Assistant.",
    )
    serve.add_argument(
        "--port",
        type=_tcp_port,
        default=8099,
        help="TCP port (default: 8099, the Home Assistant Ingress port).",
    )
    _add_source_arguments(serve)
    serve.add_argument(
        "--no-llm",
        action="store_true",
        help="Start in deterministic mode. The UI can still request the advisor later.",
    )
    _add_advisor_arguments(serve)
    serve.add_argument(
        "--allow-automation-apply",
        action="store_true",
        help="Let the policy mark proposals as needing approval. Nothing is applied yet.",
    )
    serve.add_argument(
        "--protected-entity",
        action="append",
        default=[],
        metavar="GLOB",
        help=(
            "Entity id glob that no proposal may target, such as switch.*pump*. "
            "Added to the built-in list. Repeat for more than one."
        ),
    )
    serve.add_argument(
        "--write-client",
        action="append",
        default=[],
        metavar="IP",
        help=(
            "Address that may call the proposal routes, in addition to 127.0.0.1 and ::1. "
            "Repeat for more than one."
        ),
    )
    serve.add_argument(
        "--events-db",
        type=Path,
        metavar="PATH",
        help="SQLite event log. There is no default. Cannot be used with --demo.",
    )
    return parser


def run_serve(args: argparse.Namespace) -> None:
    """Validate serve options and start the local web server."""
    from energy_advisor.web.app import DEFAULT_WRITE_CLIENTS, ServeSettings, run_server

    auto_discover = _validate_source_selection(args)
    if args.config is not None and not args.config.is_file():
        raise CliError(f"config file not found: {args.config}")
    if args.timezone:
        from energy_advisor.agent.deps import resolve_timezone

        try:
            resolve_timezone(args.timezone)
        except ValueError as exc:
            raise CliError(str(exc)) from exc
    if not args.demo:
        try:
            client = HomeAssistantClient.from_env()
        except ValueError as exc:
            raise CliError(str(exc)) from exc
        client.close()

    settings = ServeSettings(
        demo=bool(args.demo),
        auto_discover=auto_discover,
        config_path=args.config,
        no_llm=bool(args.no_llm),
        model=args.model,
        language=args.language,
        timezone=args.timezone,
        timeout=args.timeout,
        ev_charger_entity=args.ev_charger_entity,
        battery_soc_entity=args.battery_soc_entity,
        allow_automation_apply=bool(args.allow_automation_apply),
        events_db=args.events_db,
        protected_entities=tuple(args.protected_entity),
        write_clients=DEFAULT_WRITE_CLIENTS | frozenset(args.write_client),
    )
    run_server(settings, host=args.host, port=args.port)


def run_discover(args: argparse.Namespace) -> str:
    """Read Energy Dashboard prefs and return YAML or JSON. No secrets."""
    try:
        result = discover_from_env()
    except ValueError as exc:
        raise CliError(str(exc)) from exc
    _emit_discovery_messages(result)
    if result.config is None:
        details = "; ".join(result.warnings) or "Energy Dashboard prefs are incomplete"
        raise CliError(f"could not build a config from Energy Dashboard prefs: {details}")
    if args.output_format == "json":
        payload = {
            "entities": result.config.entities.model_dump(),
            "tariff": result.config.tariff.model_dump(),
            "warnings": list(result.warnings),
            "notes": list(result.notes),
        }
        return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    return result.yaml_text


def run_analyze(args: argparse.Namespace) -> str:
    """Execute ``analyze`` and return formatted output."""
    _validate_source_selection(args)
    if args.no_llm and (args.model is not None or args.timeout is not None):
        raise CliError("--no-llm cannot be combined with --model or --timeout", EXIT_USAGE)

    config = _load_run_config(args)
    language: Language = args.language
    output_format: OutputFormat = args.output_format
    timezone = args.timezone

    if args.demo:
        return _run_with_source(
            config,
            DemoDataSource(),
            days=args.days,
            no_llm=args.no_llm,
            model=args.model,
            language=language,
            timezone=timezone,
            timeout=args.timeout,
            output_format=output_format,
        )

    try:
        client = HomeAssistantClient.from_env()
    except ValueError as exc:
        raise CliError(str(exc)) from exc
    with client:
        return _run_with_source(
            config,
            client,
            days=args.days,
            no_llm=args.no_llm,
            model=args.model,
            language=language,
            timezone=timezone,
            timeout=args.timeout,
            output_format=output_format,
        )


def _run_with_source(
    config: AdvisorConfig,
    data_source: DemoDataSource | HomeAssistantClient,
    *,
    days: int,
    no_llm: bool,
    model: str | None,
    language: Language,
    timezone: str | None,
    timeout: float | None,
    output_format: OutputFormat,
) -> str:
    if no_llm:
        deps = AdvisorDeps(
            config=config,
            data_source=data_source,
            days=days,
            language=language,
            timezone=timezone,
        )
        result = DeterministicResult(
            period_days=days,
            metrics=deps.period_metrics(),
            findings=deps.findings(),
            health=deps.sensor_health(),
        )
        return format_deterministic(result, output_format=output_format, language=language)

    report = run_analysis_sync(
        config,
        data_source,
        days=days,
        model=model,
        language=language,
        timezone=timezone,
        timeout=timeout,
    )
    return format_energy_report(report, output_format=output_format, language=language)


def _load_run_config(args: argparse.Namespace) -> AdvisorConfig:
    if getattr(args, "auto_discover", False):
        try:
            result = discover_from_env()
        except ValueError as exc:
            raise CliError(str(exc)) from exc
        result = _discovery_with_override_notes(result, args)
        _emit_discovery_messages(result)
        if result.config is None:
            details = "; ".join(result.warnings) or "Energy Dashboard prefs are incomplete"
            raise CliError(f"could not build a config from Energy Dashboard prefs: {details}")
        return _apply_cli_overrides(result.config, args)
    if args.config is None:
        config = demo_advisor_config()
    else:
        path = args.config
        if not path.is_file():
            raise CliError(f"config file not found: {path}")
        try:
            config = load_config(path)
        except (OSError, ValueError, ValidationError, yaml.YAMLError) as exc:
            raise CliError(f"invalid config {path}: {_public_error(exc)}") from exc
    return _apply_cli_overrides(config, args)


def _add_source_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the shared ``--config`` / ``--demo`` / ``--auto-discover`` flags."""
    parser.add_argument(
        "--config",
        type=Path,
        help="Path to YAML config. Required unless --demo or --auto-discover is set.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use the built-in 7-day demo home. Does not need HA_URL or HA_TOKEN.",
    )
    parser.add_argument(
        "--auto-discover",
        action="store_true",
        help="Read Energy Dashboard prefs from Home Assistant instead of a YAML file.",
    )
    parser.add_argument(
        "--ev-charger-entity",
        help=(
            "Optional cumulative kWh EV charger sensor. Layers on top of "
            "--auto-discover or a YAML config."
        ),
    )
    parser.add_argument(
        "--battery-soc-entity",
        help=(
            "Optional battery state-of-charge sensor in percent. Layers on top of "
            "--auto-discover or a YAML config."
        ),
    )


def _add_advisor_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the shared model, language, timezone, and timeout flags."""
    parser.add_argument(
        "--model",
        help="Model spec: ollama:<model>, openai:<model>, or anthropic:<model>. "
        "Falls back to ENERGY_ADVISOR_MODEL.",
    )
    parser.add_argument(
        "--language",
        choices=("en", "es"),
        default="en",
        help="Output language (default: en).",
    )
    parser.add_argument(
        "--timezone",
        help="IANA timezone for a live window. Falls back to ENERGY_ADVISOR_TIMEZONE.",
    )
    parser.add_argument(
        "--timeout",
        type=_positive_float,
        help="LLM HTTP timeout in seconds. Falls back to ENERGY_ADVISOR_TIMEOUT_SECONDS.",
    )


def _discovery_with_override_notes(
    result: DiscoveryResult,
    args: argparse.Namespace,
) -> DiscoveryResult:
    notes = notes_after_entity_overrides(
        result.notes,
        ev_charger_entity=getattr(args, "ev_charger_entity", None),
        battery_soc_entity=getattr(args, "battery_soc_entity", None),
    )
    if notes == result.notes:
        return result
    yaml_text = result.yaml_text
    if result.config is not None:
        config = _apply_cli_overrides(result.config, args)
        yaml_text = config_to_yaml(config, warnings=result.warnings, notes=notes)
    return replace(result, notes=notes, yaml_text=yaml_text)


def _apply_cli_overrides(config: AdvisorConfig, args: argparse.Namespace) -> AdvisorConfig:
    try:
        return apply_entity_overrides(
            config,
            ev_charger_entity=getattr(args, "ev_charger_entity", None),
            battery_soc_entity=getattr(args, "battery_soc_entity", None),
        )
    except ValueError as exc:
        raise CliError(str(exc), EXIT_USAGE) from exc


def _validate_source_selection(args: argparse.Namespace) -> bool:
    """Reject incompatible or missing data-source flags. Return ``auto_discover``."""
    auto_discover = bool(getattr(args, "auto_discover", False))
    if args.demo and auto_discover:
        raise CliError("--demo cannot be combined with --auto-discover", EXIT_USAGE)
    if args.config is None and not args.demo and not auto_discover:
        raise CliError(
            "missing --config: pass a YAML path, use --demo, or use --auto-discover",
            EXIT_USAGE,
        )
    if args.config is not None and auto_discover:
        raise CliError("--config cannot be combined with --auto-discover", EXIT_USAGE)
    return auto_discover


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {value!r}") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _tcp_port(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {value!r}") from exc
    if number < 1 or number > 65535:
        raise argparse.ArgumentTypeError("must be a TCP port from 1 to 65535")
    return number


def _positive_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid number: {value!r}") from exc
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than 0")
    return number


def _emit_discovery_messages(result: DiscoveryResult) -> None:
    for warning in result.warnings:
        print(f"warning: {_public_error(RuntimeError(warning))}", file=sys.stderr)
    for note in result.notes:
        print(f"note: {_public_error(RuntimeError(note))}", file=sys.stderr)


def _public_error(exc: BaseException) -> str:
    """Return an error string that does not include environment secrets."""
    message = str(exc).strip() or exc.__class__.__name__
    return redact_secrets(message)


if __name__ == "__main__":
    raise SystemExit(main())
