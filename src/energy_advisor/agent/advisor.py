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
from energy_advisor.agent.models import EnergyReport, Recommendation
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
- Report every unavailable or unknown sensor and the missing import hours in
  data_gaps. Each unavailable sensor needs its own entry, and missing import
  hours need an entry for the grid-import sensor.
- estimated_savings_eur on a recommendation must equal one specific matching
  finding's estimated_impact_eur. Do not invent savings, reuse another
  finding's amount, or report a negative value.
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
    _check_data_gaps(report, ctx.deps.sensor_health(), ctx.deps.config.entities.grid_import)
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
    unused: list[FindingView] = [
        finding for finding in findings if finding.estimated_impact_eur is not None
    ]

    for recommendation in report.recommendations:
        savings = recommendation.estimated_savings_eur
        if savings is None:
            continue
        if savings < 0:
            raise ModelRetry(
                f"recommendation {recommendation.title!r} reports negative "
                f"estimated_savings_eur={savings}. Savings cannot be negative."
            )
        match_index = _matching_finding_index(unused, recommendation, savings)
        if match_index is None:
            known = [
                finding.estimated_impact_eur
                for finding in unused
                if finding.code == recommendation.finding_type
            ]
            raise ModelRetry(
                f"recommendation {recommendation.title!r} reports estimated_savings_eur="
                f"{savings} for {recommendation.finding_type!r}, but no unused deterministic "
                f"finding of that type matches that impact ({known or 'none'}). Copy "
                "estimated_impact_eur from one specific finding, including its date when "
                "the finding has one; do not reuse another finding's savings."
            )
        unused.pop(match_index)


def _matching_finding_index(
    findings: list[FindingView],
    recommendation: Recommendation,
    savings: Decimal,
) -> int | None:
    blob = f"{recommendation.title} {recommendation.evidence}"
    for index, finding in enumerate(findings):
        impact = finding.estimated_impact_eur
        if finding.code != recommendation.finding_type or impact is None:
            continue
        if abs(savings - impact) > _TOLERANCE:
            continue
        date = finding.evidence.get("date")
        if isinstance(date, str) and date and date not in blob:
            continue
        return index
    return None


def _check_data_gaps(report: EnergyReport, health: SensorHealth, grid_import: str) -> None:
    covered_ids = {gap.entity_id for gap in report.data_gaps if gap.entity_id}
    missing_sensors = [
        sensor.entity_id
        for sensor in health.unavailable_sensors
        if sensor.entity_id not in covered_ids
    ]
    missing_import = health.missing_import_hours > 0 and not _covers_missing_import(
        report, grid_import
    )
    if not missing_sensors and not missing_import:
        return
    details: list[str] = []
    if missing_sensors:
        details.append("unavailable sensors: " + ", ".join(missing_sensors))
    if missing_import:
        details.append(f"missing import hours: {health.missing_import_hours}")
    raise ModelRetry(
        "data_gaps does not cover "
        + "; ".join(details)
        + ". Add a data_gaps entry for each unavailable sensor and for the missing import hours."
    )


def _covers_missing_import(report: EnergyReport, grid_import: str) -> bool:
    for gap in report.data_gaps:
        if gap.entity_id == grid_import:
            return True
        text = f"{gap.description} {gap.impact}".lower()
        if gap.entity_id is None and "import" in text and "missing" in text:
            return True
    return False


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
