"""Read-only Pydantic AI advisor.

The model explains deterministic tool output. It does not calculate euros or
kilowatt-hours, and it cannot control Home Assistant devices. An output
validator rejects a report whose totals, savings, or data gaps disagree with
the engine.
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Literal

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models import Model

from energy_advisor.agent.deps import (
    AdvisorDeps,
    FindingView,
    PeriodMetrics,
    SensorHealth,
    TariffAndSetup,
)
from energy_advisor.agent.llm import resolve_model
from energy_advisor.agent.models import EnergyReport
from energy_advisor.config import AdvisorConfig
from energy_advisor.ha_client import EnergyDataSource

_TOLERANCE = Decimal("0.01")

SYSTEM_PROMPT = """\
You are a strictly read-only home energy advisor.

Rules:
- Never claim to control devices, call Home Assistant services, or change any
  Home Assistant setting. You only read tool output and explain it.
- Never invent numbers, totals, rates, or savings. Rely exclusively on tool
  outputs. Copy kilowatt-hour and euro figures from those tools.
- Call the tools before you write the report. Use get_tariff_and_setup,
  get_period_metrics, get_detected_findings, and get_sensor_health.
- Report every unavailable or unknown sensor and every missing import hour in
  data_gaps. If the sensor-health tool reports any of those, data_gaps must
  not be empty.
- estimated_savings_eur on a recommendation must come from the matching
  deterministic finding. Do not invent savings, and do not exceed the finding.
- period_days, total_cost_eur, total_import_kwh, total_export_kwh, and
  self_consumption_pct must match get_period_metrics.
- Write the report in English unless an instruction asks for another language.
"""

energy_advisor_agent: Agent[AdvisorDeps, EnergyReport] = Agent(
    None,
    deps_type=AdvisorDeps,
    output_type=EnergyReport,
    system_prompt=SYSTEM_PROMPT,
    defer_model_check=True,
    retries={"output": 2},
    name="energy_advisor",
)


@energy_advisor_agent.instructions
def language_instruction(ctx: RunContext[AdvisorDeps]) -> str:
    """Ask for Spanish only when the caller requested it."""
    if ctx.deps.language == "es":
        return "Respond in Spanish. Keep numbers, entity ids, and finding codes unchanged."
    return ""


@energy_advisor_agent.tool
def get_tariff_and_setup(ctx: RunContext[AdvisorDeps]) -> TariffAndSetup:
    """Return the tariff type, rates, and configured sensor roles. No secrets."""
    return ctx.deps.tariff_and_setup()


@energy_advisor_agent.tool
def get_period_metrics(ctx: RunContext[AdvisorDeps]) -> PeriodMetrics:
    """Return deterministic period totals in euros and kilowatt-hours."""
    return ctx.deps.period_metrics()


@energy_advisor_agent.tool
def get_detected_findings(ctx: RunContext[AdvisorDeps]) -> list[FindingView]:
    """Return deterministic findings with exact euro impacts from the engine."""
    return ctx.deps.findings()


@energy_advisor_agent.tool
def get_sensor_health(ctx: RunContext[AdvisorDeps]) -> SensorHealth:
    """Return unavailable or unknown sensors and missing import hours."""
    return ctx.deps.sensor_health()


@energy_advisor_agent.output_validator
def validate_energy_report(ctx: RunContext[AdvisorDeps], report: EnergyReport) -> EnergyReport:
    """Reject totals, savings, or omitted data gaps that the engine contradicts."""
    metrics = ctx.deps.period_metrics()
    if report.period_days != metrics.period_days:
        raise ModelRetry(
            f"period_days is {report.period_days}, but the analysis window is "
            f"{metrics.period_days} day(s). Copy period_days from get_period_metrics."
        )
    _require_close("total_cost_eur", report.total_cost_eur, metrics.total_cost_eur)
    _require_close("total_import_kwh", report.total_import_kwh, metrics.total_import_kwh)
    _require_close("total_export_kwh", report.total_export_kwh, metrics.total_export_kwh)
    _require_optional_close(
        "self_consumption_pct",
        report.self_consumption_pct,
        metrics.self_consumption_pct,
    )
    _check_savings(report, ctx.deps.findings())
    _check_data_gaps(report, ctx.deps.sensor_health())
    return report


def _require_close(field: str, reported: Decimal, expected: Decimal) -> None:
    if abs(reported - expected) > _TOLERANCE:
        raise ModelRetry(
            f"{field} is {reported}, but the deterministic engine computed {expected}. "
            f"Copy the tool value. A difference of more than {_TOLERANCE} is rejected."
        )


def _require_optional_close(
    field: str,
    reported: Decimal | None,
    expected: Decimal | None,
) -> None:
    if reported is None and expected is None:
        return
    if reported is None or expected is None:
        raise ModelRetry(
            f"{field} is {reported}, but the deterministic engine computed {expected}. "
            "Copy the tool value, including null when the engine has no percentage."
        )
    _require_close(field, reported, expected)


def _check_savings(report: EnergyReport, findings: list[FindingView]) -> None:
    savings_by_code: dict[str, Decimal] = {}
    for finding in findings:
        if finding.estimated_impact_eur is None:
            continue
        previous = savings_by_code.get(finding.code)
        if previous is None or finding.estimated_impact_eur > previous:
            savings_by_code[finding.code] = finding.estimated_impact_eur

    for recommendation in report.recommendations:
        savings = recommendation.estimated_savings_eur
        if savings is None:
            continue
        finding_type = recommendation.finding_type
        if finding_type in savings_by_code:
            cap = savings_by_code[finding_type]
        else:
            raise ModelRetry(
                f"recommendation {recommendation.title!r} reports estimated_savings_eur="
                f"{savings}, but no deterministic finding reports savings for "
                f"{finding_type!r}. Set estimated_savings_eur to null unless a matching "
                "finding includes estimated_impact_eur."
            )
        if savings > cap + _TOLERANCE:
            raise ModelRetry(
                f"recommendation {recommendation.title!r} reports estimated_savings_eur="
                f"{savings}, which exceeds the deterministic finding savings of {cap}. "
                "Copy estimated_impact_eur from get_detected_findings; do not inflate it."
            )


def _check_data_gaps(report: EnergyReport, health: SensorHealth) -> None:
    missing = health.missing_import_hours > 0 or bool(health.unavailable_sensors)
    if missing and not report.data_gaps:
        details: list[str] = []
        if health.unavailable_sensors:
            ids = ", ".join(sensor.entity_id for sensor in health.unavailable_sensors)
            details.append(f"unavailable sensors: {ids}")
        if health.missing_import_hours:
            details.append(f"missing import hours: {health.missing_import_hours}")
        raise ModelRetry(
            "data_gaps is empty, but sensor health reports "
            + "; ".join(details)
            + ". Add a data_gaps entry for each unavailable sensor and for the missing hours."
        )


async def run_analysis(
    config: AdvisorConfig,
    data_source: EnergyDataSource,
    *,
    days: int = 7,
    model: str | Model | None = None,
    language: Literal["en", "es"] = "en",
) -> EnergyReport:
    """Run the read-only advisor and return a validated ``EnergyReport``."""
    deps = AdvisorDeps(config=config, data_source=data_source, days=days, language=language)
    resolved = resolve_model(model)
    prompt = (
        f"Analyse the last {days} day(s) of home energy data and return an EnergyReport. "
        "Use the tools for every number."
    )
    result = await energy_advisor_agent.run(prompt, deps=deps, model=resolved)
    return result.output


def run_analysis_sync(
    config: AdvisorConfig,
    data_source: EnergyDataSource,
    *,
    days: int = 7,
    model: str | Model | None = None,
    language: Literal["en", "es"] = "en",
) -> EnergyReport:
    """Synchronous wrapper around ``run_analysis``."""
    return asyncio.run(
        run_analysis(config, data_source, days=days, model=model, language=language)
    )
