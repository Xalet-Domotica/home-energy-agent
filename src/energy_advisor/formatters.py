"""Render advisor output as markdown, plain text, or JSON.

Currency and energy figures stay ``Decimal``. Markdown and text show euros and
kilowatt-hours to 2 decimal places. JSON keeps the exact ``Decimal`` string so
a later reader can compare it with the engine without binary float drift.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Literal

from energy_advisor.agent.deps import FindingView, PeriodMetrics, SensorHealth
from energy_advisor.agent.models import EnergyReport
from energy_advisor.engine.proposal_text import heating_report_text
from energy_advisor.engine.thermal import THERMAL_FINDING_CODES

OutputFormat = Literal["markdown", "text", "json"]
Language = Literal["en", "es"]

_MONEY = Decimal("0.01")
_ENERGY = Decimal("0.01")
_PERCENT = Decimal("0.01")

_LABELS: dict[Language, dict[str, str]] = {
    "en": {
        "title_llm": "Home energy report",
        "title_deterministic": "Home energy summary",
        "mode_llm": "Language-model advisor",
        "mode_deterministic": "Deterministic engine (no LLM)",
        "period": "Period",
        "days": "days",
        "metrics": "Period metrics",
        "import_kwh": "Grid import",
        "export_kwh": "Grid export",
        "import_cost": "Import cost",
        "export_credit": "Export credit",
        "net_cost": "Net energy cost",
        "self_consumption": "Self-consumption",
        "missing_import": "Missing import hours",
        "missing_price": "Missing price hours",
        "points": "Hourly points",
        "summary": "Summary",
        "recommendations": "Recommendations",
        "findings": "Findings",
        "data_gaps": "Data gaps",
        "sensor_health": "Sensor health",
        "unavailable": "Unavailable sensors",
        "none": "None",
        "savings": "Potential savings",
        "impact": "Estimated extra cost",
        "euro_impact": "Euro impact",
        "confidence": "Confidence",
        "evidence": "Evidence",
        "action": "Action",
        "severity": "Severity",
        "no_euro": "n/a",
        "kwh": "kWh",
        "eur": "EUR",
    },
    "es": {
        "title_llm": "Informe de energía del hogar",
        "title_deterministic": "Resumen de energía del hogar",
        "mode_llm": "Asesor con modelo de lenguaje",
        "mode_deterministic": "Motor determinista (sin LLM)",
        "period": "Periodo",
        "days": "días",
        "metrics": "Métricas del periodo",
        "import_kwh": "Importación de red",
        "export_kwh": "Exportación a red",
        "import_cost": "Coste de importación",
        "export_credit": "Crédito por exportación",
        "net_cost": "Coste energético neto",
        "self_consumption": "Autoconsumo",
        "missing_import": "Horas de importación ausentes",
        "missing_price": "Horas de precio ausentes",
        "points": "Puntos horarios",
        "summary": "Resumen",
        "recommendations": "Recomendaciones",
        "findings": "Hallazgos",
        "data_gaps": "Huecos de datos",
        "sensor_health": "Salud de sensores",
        "unavailable": "Sensores no disponibles",
        "none": "Ninguno",
        "savings": "Ahorro potencial",
        "impact": "Coste extra estimado",
        "euro_impact": "Impacto en euros",
        "confidence": "Confianza",
        "evidence": "Evidencia",
        "action": "Acción",
        "severity": "Severidad",
        "no_euro": "n/d",
        "kwh": "kWh",
        "eur": "EUR",
    },
}


@dataclass(frozen=True, slots=True)
class DeterministicResult:
    """Engine output for ``--no-llm``: metrics, findings, and sensor health."""

    period_days: int
    metrics: PeriodMetrics
    findings: list[FindingView]
    health: SensorHealth


def format_energy_report(
    report: EnergyReport,
    *,
    output_format: OutputFormat = "markdown",
    language: Language = "en",
) -> str:
    """Render an ``EnergyReport``. The engine supplies the figures."""
    if output_format == "json":
        payload = {
            "mode": "llm",
            "language": language,
            "report": _jsonable(report.model_dump(mode="python")),
        }
        return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    labels = _LABELS[language]
    markdown = output_format == "markdown"
    lines = _header(
        labels,
        labels["title_llm"],
        labels["mode_llm"],
        report.period_days,
        markdown=markdown,
    )
    lines.extend(_llm_metrics_block(report, labels, markdown=markdown))
    lines.append("")
    lines.append(_heading(labels["summary"], markdown=output_format == "markdown"))
    lines.append(report.summary)
    lines.append("")
    lines.append(_heading(labels["recommendations"], markdown=output_format == "markdown"))
    if not report.recommendations:
        lines.append(labels["none"])
    for recommendation in report.recommendations:
        savings = _format_optional_eur(recommendation.estimated_savings_eur, labels)
        euro_label = _recommendation_euro_label(recommendation.finding_type, labels)
        if output_format == "markdown":
            lines.append(f"- **{recommendation.title}** (`{recommendation.finding_type}`)")
            lines.append(f"  - {labels['action']}: {recommendation.action}")
            if recommendation.finding_type not in THERMAL_FINDING_CODES:
                lines.append(f"  - {euro_label}: {savings}")
            lines.append(f"  - {labels['confidence']}: {recommendation.confidence}")
            lines.append(f"  - {labels['evidence']}: {recommendation.evidence}")
        else:
            lines.append(f"- {recommendation.title} [{recommendation.finding_type}]")
            lines.append(f"  {labels['action']}: {recommendation.action}")
            if recommendation.finding_type not in THERMAL_FINDING_CODES:
                lines.append(f"  {euro_label}: {savings}")
            lines.append(f"  {labels['confidence']}: {recommendation.confidence}")
            lines.append(f"  {labels['evidence']}: {recommendation.evidence}")
    lines.append("")
    lines.append(_heading(labels["data_gaps"], markdown=output_format == "markdown"))
    if not report.data_gaps:
        lines.append(labels["none"])
    for gap in report.data_gaps:
        lines.append(
            _format_data_gap(gap.entity_id, gap.description, gap.impact, markdown=markdown)
        )
    return "\n".join(lines) + "\n"


def format_deterministic(
    result: DeterministicResult,
    *,
    output_format: OutputFormat = "markdown",
    language: Language = "en",
) -> str:
    """Render metrics, findings, and sensor health without a language model."""
    if output_format == "json":
        payload = {
            "mode": "deterministic",
            "language": language,
            "period_days": result.period_days,
            "metrics": _jsonable(result.metrics.model_dump(mode="python")),
            "findings": _jsonable(
                [finding.model_dump(mode="python") for finding in result.findings]
            ),
            "sensor_health": _jsonable(result.health.model_dump(mode="python")),
        }
        return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    labels = _LABELS[language]
    markdown = output_format == "markdown"
    lines = _header(
        labels,
        labels["title_deterministic"],
        labels["mode_deterministic"],
        result.period_days,
        markdown=markdown,
    )
    lines.extend(_engine_metrics_block(result.metrics, labels, markdown=markdown))
    lines.append("")
    lines.append(_heading(labels["findings"], markdown=markdown))
    if not result.findings:
        lines.append(labels["none"])
    for finding in result.findings:
        if finding.code in THERMAL_FINDING_CODES:
            lines.extend(_heating_lines(finding, labels, language=language, markdown=markdown))
            continue
        impact = _format_optional_eur(finding.estimated_impact_eur, labels)
        evidence = _format_evidence(finding.evidence)
        if markdown:
            lines.append(f"- **{finding.title}** (`{finding.code}`, {finding.severity})")
            lines.append(f"  - {labels['impact']}: {impact}")
            lines.append(f"  - {labels['evidence']}: {evidence}")
        else:
            lines.append(f"- {finding.title} [{finding.code}, {finding.severity}]")
            lines.append(f"  {labels['impact']}: {impact}")
            lines.append(f"  {labels['evidence']}: {evidence}")
    lines.append("")
    lines.append(_heading(labels["sensor_health"], markdown=markdown))
    missing = f"{labels['missing_import']}: {result.health.missing_import_hours}"
    unavailable = f"{labels['unavailable']}:"
    if markdown:
        lines.append(f"- **{labels['missing_import']}:** {result.health.missing_import_hours}")
        lines.append(f"- **{labels['unavailable']}:**")
    else:
        lines.append(missing)
        lines.append(unavailable)
    if not result.health.unavailable_sensors:
        lines.append(f"  - {labels['none']}" if markdown else labels["none"])
    for sensor in result.health.unavailable_sensors:
        if markdown:
            lines.append(f"  - `{sensor.entity_id}` ({sensor.state})")
        else:
            lines.append(f"- {sensor.entity_id} ({sensor.state})")
    if result.health.missing_import_timestamps:
        stamps = ", ".join(
            _format_timestamp(stamp) for stamp in result.health.missing_import_timestamps
        )
        if markdown:
            lines.append(f"- **{labels['data_gaps']}:** {stamps}")
        else:
            lines.append(f"{labels['data_gaps']}: {stamps}")
    if result.health.missing_price_hours:
        if markdown:
            lines.append(
                f"- **{labels['missing_price']}:** {result.health.missing_price_hours}"
            )
        else:
            lines.append(f"{labels['missing_price']}: {result.health.missing_price_hours}")
        if result.health.missing_price_timestamps:
            stamps = ", ".join(
                _format_timestamp(stamp) for stamp in result.health.missing_price_timestamps
            )
            if markdown:
                lines.append(f"- **{labels['missing_price']}:** {stamps}")
            else:
                lines.append(f"{labels['missing_price']}: {stamps}")
    return "\n".join(lines) + "\n"


def _heating_lines(
    finding: FindingView,
    labels: dict[str, str],
    *,
    language: Language,
    markdown: bool,
) -> list[str]:
    """A heating finding in the report language, with no euro line."""
    title = heating_report_text(finding.code, "title", finding.evidence, language)
    evidence = heating_report_text(finding.code, "evidence", finding.evidence, language)
    if markdown:
        return [
            f"- **{title}** (`{finding.code}`, {finding.severity})",
            f"  - {labels['evidence']}: {evidence}",
        ]
    return [
        f"- {title} [{finding.code}, {finding.severity}]",
        f"  {labels['evidence']}: {evidence}",
    ]


def format_eur(value: Decimal) -> str:
    """Format euros to 2 decimal places, half-up."""
    return f"{value.quantize(_MONEY, rounding=ROUND_HALF_UP):.2f}"


def format_kwh(value: Decimal) -> str:
    """Format kilowatt-hours to 2 decimal places, half-up."""
    return f"{value.quantize(_ENERGY, rounding=ROUND_HALF_UP):.2f}"


def format_percent(value: Decimal) -> str:
    """Format a percentage to 2 decimal places, half-up."""
    return f"{value.quantize(_PERCENT, rounding=ROUND_HALF_UP):.2f}"


def decimal_json(value: Decimal) -> str:
    """Return the exact ``Decimal`` digits, without scientific notation."""
    return format(value, "f")


def _header(
    labels: dict[str, str],
    title: str,
    mode: str,
    days: int,
    *,
    markdown: bool,
) -> list[str]:
    heading = f"# {title}" if markdown else title
    return [
        heading,
        mode,
        f"{labels['period']}: {days} {labels['days']}",
        "",
    ]


def _heading(title: str, *, markdown: bool) -> str:
    if markdown:
        return f"## {title}"
    return title


def _llm_metrics_block(
    report: EnergyReport,
    labels: dict[str, str],
    *,
    markdown: bool,
) -> list[str]:
    self_consumption = (
        f"{format_percent(report.self_consumption_pct)}%"
        if report.self_consumption_pct is not None
        else labels["no_euro"]
    )
    rows = [
        (labels["import_kwh"], f"{format_kwh(report.total_import_kwh)} {labels['kwh']}"),
        (labels["export_kwh"], f"{format_kwh(report.total_export_kwh)} {labels['kwh']}"),
        (labels["net_cost"], f"{format_eur(report.total_cost_eur)} {labels['eur']}"),
        (labels["self_consumption"], self_consumption),
    ]
    return _metric_lines(labels["metrics"], rows, markdown=markdown)


def _engine_metrics_block(
    metrics: PeriodMetrics,
    labels: dict[str, str],
    *,
    markdown: bool,
) -> list[str]:
    self_consumption = (
        f"{format_percent(metrics.self_consumption_pct)}%"
        if metrics.self_consumption_pct is not None
        else labels["no_euro"]
    )
    rows = [
        (labels["import_kwh"], f"{format_kwh(metrics.total_import_kwh)} {labels['kwh']}"),
        (labels["export_kwh"], f"{format_kwh(metrics.total_export_kwh)} {labels['kwh']}"),
        (labels["import_cost"], f"{format_eur(metrics.import_cost_eur)} {labels['eur']}"),
        (labels["export_credit"], f"{format_eur(metrics.export_credit_eur)} {labels['eur']}"),
        (labels["net_cost"], f"{format_eur(metrics.total_cost_eur)} {labels['eur']}"),
        (labels["self_consumption"], self_consumption),
        (labels["missing_import"], str(metrics.missing_import_hours)),
        (labels["points"], str(metrics.points_count)),
    ]
    if metrics.missing_price_hours:
        rows.insert(-1, (labels["missing_price"], str(metrics.missing_price_hours)))
    return _metric_lines(labels["metrics"], rows, markdown=markdown)


def _metric_lines(
    title: str,
    rows: list[tuple[str, str]],
    *,
    markdown: bool,
) -> list[str]:
    lines = [_heading(title, markdown=markdown)]
    for name, value in rows:
        if markdown:
            lines.append(f"- **{name}:** {value}")
        else:
            lines.append(f"{name}: {value}")
    return lines


def _recommendation_euro_label(finding_type: str, labels: dict[str, str]) -> str:
    if finding_type == "high_overnight_baseload":
        return labels["impact"]
    if finding_type.startswith("ev_"):
        return labels["savings"]
    return labels["euro_impact"]


def _format_optional_eur(value: Decimal | None, labels: dict[str, str]) -> str:
    if value is None:
        return labels["no_euro"]
    return f"{format_eur(value)} {labels['eur']}"


def _format_evidence(evidence: dict[str, float | int | str]) -> str:
    parts: list[str] = []
    for key, value in evidence.items():
        if isinstance(value, float):
            parts.append(f"{key}={format(Decimal(str(value)), 'f')}")
        else:
            parts.append(f"{key}={value}")
    return ", ".join(parts)


def _format_data_gap(
    entity_id: str | None,
    description: str,
    impact: str,
    *,
    markdown: bool,
) -> str:
    detail = f"{description} ({impact})"
    if entity_id is None:
        return f"- {detail}"
    if markdown:
        return f"- `{entity_id}`: {detail}"
    return f"- {entity_id}: {detail}"


def _format_timestamp(stamp: datetime) -> str:
    return stamp.isoformat(sep=" ", timespec="minutes")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Decimal):
        return decimal_json(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value
