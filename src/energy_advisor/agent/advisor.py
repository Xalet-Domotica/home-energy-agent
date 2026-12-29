"""Read-only Pydantic AI advisor.

The engine builds the report: totals, findings, and data gaps. The model
writes only the summary. A failed, empty, or structured model reply keeps
the engine summary, so every supported model can fail without hiding the
figures or leaking raw JSON.
"""

from __future__ import annotations

import asyncio
import re
from typing import Literal

from pydantic_ai.models import Model

from energy_advisor.agent.deps import AdvisorDeps, FindingView, PeriodMetrics, SensorHealth
from energy_advisor.agent.harness import (
    INFORMATIONAL_FINDING_CODES,
    energy_advisor_agent,
    summary_prompt,
    with_entity_ids,
    write_report_summary,
)
from energy_advisor.agent.heating_guard import ensure_heating_figures
from energy_advisor.agent.llm import resolve_model
from energy_advisor.agent.models import DataGap, EnergyReport, Recommendation
from energy_advisor.config import AdvisorConfig
from energy_advisor.constraints.prose_guards import (
    cost_claimed_as_savings,
    format_eur_2,
    round_euro_figures_in_prose,
)
from energy_advisor.engine.proposal_text import heating_report_text
from energy_advisor.engine.thermal import THERMAL_FINDING_CODES
from energy_advisor.ha_client import EnergyDataSource

_OVERNIGHT_WORD = re.compile(r"overnight|nocturn", re.IGNORECASE)
_EV_CHARGER_WORD = re.compile(
    r"\b(ev|charg(?:e|er|ing)|cargador|carga)\b",
    re.IGNORECASE,
)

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
        _recommendation(finding, language=language)
        for finding in findings
        if finding.code not in INFORMATIONAL_FINDING_CODES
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
    cost = format_eur_2(metrics.total_cost_eur)
    if spanish:
        summary = (
            f"Este informe cubre {metrics.period_days} días de consumo energético del hogar. "
            f"{_net_cost_sentence(cost, language)}"
        )
    else:
        summary = (
            f"This report covers {metrics.period_days} days of home energy use. "
            f"{_net_cost_sentence(cost, language)}"
        )
    summary = ensure_heating_figures(summary, findings, language=language, scope="summary")
    summary = ensure_overnight_ev_attribution(summary, findings, language=language)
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


def _net_cost_sentence(cost: str, language: Literal["en", "es"]) -> str:
    if language == "es":
        return f"El coste neto pagado es {cost} euros."
    return f"The net cost paid is {cost} euros."


def _recommendation(finding: FindingView, *, language: Literal["en", "es"]) -> Recommendation:
    spanish = language == "es"
    if finding.code in THERMAL_FINDING_CODES:
        title, evidence, action = (
            heating_report_text(finding.code, part, finding.evidence, language)
            for part in ("title", "evidence", "action")
        )
    else:
        title = f"Revisar {finding.title}" if spanish else finding.title
        evidence = _citation(finding)
        action = _fallback_action(finding, spanish=spanish)
    return Recommendation(
        finding_type=finding.code,
        title=title,
        action=action,
        estimated_savings_eur=finding.estimated_impact_eur,
        confidence="high",
        evidence=evidence,
    )


def _fallback_action(finding: FindingView, *, spanish: bool) -> str:
    """Return a finding-specific action. Dates stay on the title and evidence."""
    date = finding.evidence.get("date")
    date_text = date if isinstance(date, str) and date else ""
    impact = finding.estimated_impact_eur
    impact_text = format_eur_2(impact) if impact is not None else ""
    if finding.code == "high_overnight_baseload":
        note = finding.evidence.get("note")
        ev_already_subtracted = isinstance(note, str) and "does not explain" in note
        if spanish:
            when = f" el {date_text}" if date_text else ""
            cost = f" El coste extra es {impact_text} euros." if impact_text else ""
            loads = (
                "un termo o una bomba de calor"
                if ev_already_subtracted
                else "un cargador de VE, un termo o una bomba de calor"
            )
            extra = (
                " El cargador del VE no explica el coste nocturno restante."
                if ev_already_subtracted
                else ""
            )
            return (
                f"El pico nocturno{when} es coste extra de electricidad, no un ahorro."
                f"{cost}{extra} Compruebe si había una carga nocturna intencionada, como "
                f"{loads}. Si no era intencionada, ese coste extra se puede evitar "
                "apagando o desplazando esa carga."
            )
        when = f" on {date_text}" if date_text else ""
        cost = f" The extra cost is {impact_text} EUR." if impact_text else ""
        loads = (
            "a water heater or heat pump"
            if ev_already_subtracted
            else "an EV charger, water heater, or heat pump"
        )
        extra = (
            " The EV charger does not explain the remaining overnight cost."
            if ev_already_subtracted
            else ""
        )
        return (
            f"The overnight spike{when} is extra electricity cost, not savings."
            f"{cost}{extra} Check whether an intentional overnight load such as "
            f"{loads} was running. If it was not intentional, that extra cost is "
            "avoidable by turning the load off or shifting it."
        )
    if finding.code == "overnight_ev_charging":
        if spanish:
            when = f" el {date_text}" if date_text else ""
            return (
                f"La importación nocturna{when} subió porque el cargador del VE "
                "estaba en marcha. Es coste de carga, no un pico de consumo base "
                "inexplicado ni un ahorro."
            )
        when = f" on {date_text}" if date_text else ""
        return (
            f"Overnight grid import{when} rose because the EV charger was running. "
            "This is charging cost, not an unexplained baseload spike and not savings."
        )
    if finding.code == "ev_charging_expensive_hours":
        if spanish:
            return (
                "Desplace la carga del VE a las horas más baratas de la tarifa "
                "para reducir el coste. El importe es un ahorro potencial, no un "
                "ahorro ya realizado."
            )
        return (
            "Shift EV charging to the cheapest tariff hours to reduce cost. "
            "The euro figure is potential savings if charging moves, not money "
            "already saved."
        )
    if finding.code == "ev_charging_vs_surplus":
        if spanish:
            return (
                "Cargue el VE cuando haya excedente solar exportado, si el coche "
                "está en casa. El importe es un ahorro potencial frente a comprar "
                "esa energía de la red."
            )
        return (
            "Charge the EV from exported solar surplus when the car is home. "
            "The euro figure is potential savings versus buying that energy "
            "from the grid."
        )
    if finding.code == "sensor_unavailable":
        entity = finding.evidence.get("entity_id")
        entity_text = entity if isinstance(entity, str) and entity else "this sensor"
        if spanish:
            return (
                f"Restablezca o sustituya {entity_text} en Home Assistant. "
                "El consejo sigue incompleto mientras falte ese sensor."
            )
        return (
            f"Restore or replace {entity_text} in Home Assistant. "
            "Advice stays incomplete while this sensor is missing."
        )
    if finding.code == "import_data_gaps":
        if spanish:
            return (
                "Revise el histórico del contador de importación. Las horas sin "
                "lectura no se tratan como cero, así que los totales son parciales."
            )
        return (
            "Check the grid-import meter history. Hours without a reading are "
            "not treated as zero, so import totals are partial."
        )
    if finding.code == "price_data_gaps":
        if spanish:
            return (
                "Revise el sensor de precio. Una hora sin precio no es un precio "
                "de cero, así que el coste de esas horas queda incompleto."
            )
        return (
            "Check the price sensor. A missing price hour is not a price of "
            "zero, so cost for those hours stays incomplete."
        )
    if spanish:
        return (
            f"Revise {finding.title} con las lecturas horarias del periodo. "
            "Los euros de este hallazgo son impacto de coste, no un ahorro ya obtenido."
        )
    return (
        f"Review {finding.title} against the hourly meter readings for this window. "
        "Euro figures on this finding are cost impact, not money already saved."
    )


def overnight_ev_charging_notes(
    findings: list[FindingView],
    *,
    language: Literal["en", "es"],
) -> list[str]:
    """Return one factual overnight-EV sentence per informational finding."""
    spanish = language == "es"
    notes: list[str] = []
    for finding in findings:
        if finding.code != "overnight_ev_charging":
            continue
        date = finding.evidence.get("date")
        date_text = date if isinstance(date, str) and date else ""
        if spanish:
            when = f" el {date_text}" if date_text else ""
            notes.append(
                f"Carga nocturna del VE{when}: la importación nocturna subió "
                "porque el cargador del VE estaba en marcha. Es coste de carga, "
                "no un pico de consumo base inexplicado ni un ahorro."
            )
            continue
        when = f" on {date_text}" if date_text else ""
        notes.append(
            f"Overnight EV charging{when}: overnight grid import rose because "
            "the EV charger was running. This is charging cost, not an "
            "unexplained baseload spike and not savings."
        )
    return notes


def summary_attributes_overnight_ev(summary: str) -> bool:
    """Return whether one sentence attributes an overnight load to the charger."""
    for sentence in re.split(r"(?<=[.!?])\s+", summary):
        if _OVERNIGHT_WORD.search(sentence) and _EV_CHARGER_WORD.search(sentence):
            return True
    return False


def ensure_overnight_ev_attribution(
    summary: str,
    findings: list[FindingView],
    *,
    language: Literal["en", "es"],
) -> str:
    """Keep overnight EV charging visible in the summary when it is missing."""
    notes = overnight_ev_charging_notes(findings, language=language)
    if not notes or summary_attributes_overnight_ev(summary):
        return summary
    stripped = summary.rstrip()
    if stripped and stripped[-1] not in ".!?":
        stripped = f"{stripped}."
    joined = " ".join(notes)
    if not stripped:
        return joined
    return f"{stripped} {joined}"


def _citation(finding: FindingView) -> str:
    parts = [finding.title]
    date = finding.evidence.get("date")
    entity_id = finding.evidence.get("entity_id")
    if isinstance(date, str) and date and date not in finding.title:
        parts.append(date)
    if isinstance(entity_id, str) and entity_id and entity_id not in finding.title:
        parts.append(entity_id)
    note = finding.evidence.get("note")
    if isinstance(note, str) and note:
        parts.append(note)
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
    findings = deps.findings()
    report = build_engine_report(
        deps.period_metrics(),
        findings,
        deps.sensor_health(),
        language=language,
        grid_import=deps.config.entities.grid_import,
    )
    user_prompt = summary_prompt(report, caller_prompt=prompt, findings=findings)
    summary = await write_report_summary(
        user_prompt,
        deps=deps,
        model=resolved,
        timeout=timeout,
    )
    if summary is None:
        return report
    cleaned = with_entity_ids(round_euro_figures_in_prose(summary), findings)
    if cost_claimed_as_savings(cleaned, report):
        return report
    guarded = ensure_heating_figures(cleaned, findings, language=language, scope="summary")
    # A replaced heating sentence may have been the one that also gave the net cost.
    cost = format_eur_2(report.total_cost_eur)
    if cost in cleaned.replace(",", ".") and cost not in guarded.replace(",", "."):
        guarded = f"{_net_cost_sentence(cost, language)} {guarded}"
    attributed = ensure_overnight_ev_attribution(guarded, findings, language=language)
    return report.model_copy(update={"summary": attributed})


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
