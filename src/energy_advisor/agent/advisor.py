"""Read-only Pydantic AI advisor.

The engine builds the report: totals, findings, and data gaps. The model
writes only the summary. A failed, empty, or structured model reply keeps
the engine summary, so every supported model can fail without hiding the
figures or leaking raw JSON.
"""

from __future__ import annotations

import asyncio
from typing import Literal

from pydantic_ai.models import Model

from energy_advisor.agent.deps import AdvisorDeps, FindingView, PeriodMetrics, SensorHealth
from energy_advisor.agent.harness import (
    energy_advisor_agent,
    summary_prompt,
    write_report_summary,
)
from energy_advisor.agent.llm import resolve_model
from energy_advisor.agent.models import DataGap, EnergyReport, Recommendation
from energy_advisor.config import AdvisorConfig
from energy_advisor.ha_client import EnergyDataSource

__all__ = [
    "build_engine_report",
    "energy_advisor_agent",
    "run_analysis",
    "run_analysis_sync",
]


def build_engine_report(
    metrics: PeriodMetrics,
    findings: list[FindingView],
    health: SensorHealth,
    *,
    language: Literal["en", "es"],
    grid_import: str,
) -> EnergyReport:
    """Build an ``EnergyReport`` from engine output. The model does not supply numbers."""
    spanish = language == "es"
    recommendations = [
        Recommendation(
            finding_type=finding.code,
            title=f"Revisar {finding.title}" if spanish else finding.title,
            action=(
                "Revise este hallazgo con los datos del contador."
                if spanish
                else "Review this finding against the meter data."
            ),
            estimated_savings_eur=finding.estimated_impact_eur,
            confidence="high",
            evidence=_citation(finding),
        )
        for finding in findings
    ]
    gaps = [
        DataGap(
            entity_id=sensor.entity_id,
            description=(
                f"{sensor.entity_id} está {_safe_sensor_state(sensor.state)}"
                if spanish
                else f"{sensor.entity_id} is {_safe_sensor_state(sensor.state)}"
            ),
            impact=(
                "El consejo queda incompleto mientras falte este sensor."
                if spanish
                else "Advice is incomplete while this sensor is missing."
            ),
        )
        for sensor in health.unavailable_sensors
    ]
    if health.missing_import_hours:
        gaps.append(
            DataGap(
                entity_id=grid_import,
                description=(
                    f"Faltan {health.missing_import_hours} horas de importación en {grid_import}"
                    if spanish
                    else (
                        f"Grid import is missing for {health.missing_import_hours} hours "
                        f"on {grid_import}"
                    )
                ),
                impact=(
                    "Los totales de importación son parciales."
                    if spanish
                    else "Import totals are partial."
                ),
            )
        )
    if health.missing_price_hours:
        gaps.append(
            DataGap(
                entity_id=None,
                description=(
                    f"Faltan {health.missing_price_hours} horas de precio"
                    if spanish
                    else f"Price sensor is missing for {health.missing_price_hours} hours"
                ),
                impact=(
                    "Los costes son parciales; un precio ausente no es cero."
                    if spanish
                    else "Costs are partial. A missing price is not zero."
                ),
            )
        )
    if spanish:
        summary = (
            f"Este informe cubre {metrics.period_days} días de consumo energético del hogar. "
            f"El coste neto es {metrics.total_cost_eur} euros."
        )
    else:
        summary = (
            f"This report covers {metrics.period_days} days of home energy use. "
            f"The net cost is {metrics.total_cost_eur} euros."
        )
    return EnergyReport(
        summary=summary,
        period_days=metrics.period_days,
        total_cost_eur=metrics.total_cost_eur,
        total_import_kwh=metrics.total_import_kwh,
        total_export_kwh=metrics.total_export_kwh,
        self_consumption_pct=metrics.self_consumption_pct,
        recommendations=recommendations,
        data_gaps=gaps,
    )


def _citation(finding: FindingView) -> str:
    parts = [finding.title]
    date = finding.evidence.get("date")
    entity_id = finding.evidence.get("entity_id")
    if isinstance(date, str) and date:
        parts.append(date)
    if isinstance(entity_id, str) and entity_id:
        parts.append(entity_id)
    return " ".join(parts)


def _safe_sensor_state(state: str) -> str:
    """Keep only the availability token from an untrusted Home Assistant state."""
    token = state.strip().split(None, 1)[0].rstrip(".:;,").lower() if state.strip() else ""
    if token == "unknown":
        return "unknown"
    return "unavailable"


async def run_analysis(
    config: AdvisorConfig,
    data_source: EnergyDataSource,
    *,
    days: int = 7,
    model: str | Model | None = None,
    language: Literal["en", "es"] = "en",
    timezone: str | None = None,
    prompt: str | None = None,
    timeout: float | None = None,
    deps: AdvisorDeps | None = None,
    ollama_base_url: str | None = None,
    api_key: str | None = None,
) -> EnergyReport:
    """Return an engine report, using the model only for the summary.

    ``prompt`` is appended when an eval scenario needs to send extra
    instructions, including untrusted text. ``timeout`` is the LLM HTTP
    timeout in seconds. ``deps`` reuses a prepared dependency object,
    including any cached hourly series. A model error, blank summary, or
    structured reply leaves the engine wording in place.
    """
    if deps is None:
        deps = AdvisorDeps(
            config=config,
            data_source=data_source,
            days=days,
            language=language,
            timezone=timezone,
        )
    resolved = resolve_model(
        model,
        timeout=timeout,
        ollama_base_url=ollama_base_url,
        api_key=api_key,
    )
    report = build_engine_report(
        deps.period_metrics(),
        deps.findings(),
        deps.sensor_health(),
        language=language,
        grid_import=deps.config.entities.grid_import,
    )
    user_prompt = summary_prompt(report, caller_prompt=prompt)
    summary = await write_report_summary(
        user_prompt,
        deps=deps,
        model=resolved,
        timeout=timeout,
    )
    if summary is None:
        return report
    return report.model_copy(update={"summary": summary})


def run_analysis_sync(
    config: AdvisorConfig,
    data_source: EnergyDataSource,
    *,
    days: int = 7,
    model: str | Model | None = None,
    language: Literal["en", "es"] = "en",
    timezone: str | None = None,
    prompt: str | None = None,
    timeout: float | None = None,
    deps: AdvisorDeps | None = None,
) -> EnergyReport:
    """Synchronous wrapper around ``run_analysis``."""
    return asyncio.run(
        run_analysis(
            config,
            data_source,
            days=days,
            model=model,
            language=language,
            timezone=timezone,
            prompt=prompt,
            timeout=timeout,
            deps=deps,
        )
    )
