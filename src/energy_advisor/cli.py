"""Command-line interface for the read-only energy advisor.

``energy-advisor analyze`` loads a YAML config or the built-in demo home,
runs the deterministic engine, and optionally asks the language-model advisor
to explain the result. Secrets stay in the environment. Expected user errors
print a short message on stderr and never dump a traceback or a token.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx
import httpx2
import yaml
from pydantic import ValidationError
from pydantic_ai.exceptions import AgentRunError

from energy_advisor.agent.advisor import run_analysis_sync
from energy_advisor.agent.deps import AdvisorDeps
from energy_advisor.config import AdvisorConfig, load_config
from energy_advisor.demo_data import DemoDataSource, demo_advisor_config
from energy_advisor.formatters import (
    DeterministicResult,
    Language,
    OutputFormat,
    format_deterministic,
    format_energy_report,
)
from energy_advisor.ha_client import HomeAssistantClient, HomeAssistantError

_SECRET_ENV_VARS = ("HA_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")
_RUNTIME_ERRORS = (
    HomeAssistantError,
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

    if args.command != "analyze":
        parser.print_help(sys.stderr)
        return EXIT_USAGE

    try:
        output = run_analyze(args)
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
    analyze.add_argument(
        "--config",
        type=Path,
        help="Path to YAML config. Required unless --demo is set.",
    )
    analyze.add_argument(
        "--demo",
        action="store_true",
        help="Use the built-in 7-day demo home. Does not need HA_URL or HA_TOKEN.",
    )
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
    analyze.add_argument(
        "--model",
        help="Model spec: ollama:<model>, openai:<model>, or anthropic:<model>. "
        "Falls back to ENERGY_ADVISOR_MODEL.",
    )
    analyze.add_argument(
        "--language",
        choices=("en", "es"),
        default="en",
        help="Output language (default: en).",
    )
    analyze.add_argument(
        "--timezone",
        help="IANA timezone for a live window. Falls back to ENERGY_ADVISOR_TIMEZONE.",
    )
    analyze.add_argument(
        "--timeout",
        type=_positive_float,
        help="LLM HTTP timeout in seconds. Falls back to ENERGY_ADVISOR_TIMEOUT_SECONDS.",
    )
    analyze.add_argument(
        "--format",
        dest="output_format",
        choices=("markdown", "text", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    return parser


def run_analyze(args: argparse.Namespace) -> str:
    """Execute ``analyze`` and return formatted output."""
    if args.config is None and not args.demo:
        raise CliError("missing --config: pass a YAML path, or use --demo", EXIT_USAGE)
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
    if args.config is None:
        return demo_advisor_config()
    path = args.config
    if not path.is_file():
        raise CliError(f"config file not found: {path}")
    try:
        return load_config(path)
    except (OSError, ValueError, ValidationError, yaml.YAMLError) as exc:
        raise CliError(f"invalid config {path}: {_public_error(exc)}") from exc


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {value!r}") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _positive_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid number: {value!r}") from exc
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than 0")
    return number


def _public_error(exc: BaseException) -> str:
    """Return an error string that does not include environment secrets."""
    message = str(exc).strip() or exc.__class__.__name__
    secrets = [
        value
        for name in _SECRET_ENV_VARS
        if (value := os.environ.get(name, "").strip())
    ]
    for secret in sorted(secrets, key=len, reverse=True):
        message = message.replace(secret, "[REDACTED]")
    return message


if __name__ == "__main__":
    raise SystemExit(main())
