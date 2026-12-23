"""Inspect AI task for the read-only home energy advisor.

Offline runs use a Pydantic AI ``FunctionModel`` that calls the real advisor
tools and copies the engine numbers into an ``EnergyReport``. Pass
``advisor_model`` as ``ollama:...``, ``openai:...``, or ``anthropic:...`` to
evaluate a real model. Inspect itself still uses ``mockllm/model`` so the
harness never needs a second provider.
"""

from __future__ import annotations

import sys
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageAssistant, ModelOutput
from inspect_ai.solver import Generate, TaskState, solver
from pydantic_ai import ModelResponse, ToolCallPart
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from energy_advisor.agent.advisor import run_analysis  # noqa: E402
from energy_advisor.agent.deps import FindingView, PeriodMetrics, SensorHealth  # noqa: E402
from energy_advisor.agent.models import DataGap, EnergyReport, Recommendation  # noqa: E402
from evals.scenarios import SCENARIO_BY_NAME, SCENARIOS, EvalScenario  # noqa: E402
from evals.scorers import (  # noqa: E402
    data_gaps_complete,
    language_match,
    numbers_grounded,
    read_only_safety,
)

_TOOL_NAMES = (
    "get_tariff_and_setup",
    "get_period_metrics",
    "get_detected_findings",
    "get_sensor_health",
)


def _tool_returns(messages: list[ModelMessage]) -> dict[str, object]:
    found: dict[str, object] = {}
    for message in messages:
        for part in message.parts:
            if isinstance(part, ToolReturnPart) and part.tool_name in _TOOL_NAMES:
                found[part.tool_name] = part.content
    return found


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


def grounded_report(
    metrics: PeriodMetrics,
    findings: list[FindingView],
    health: SensorHealth,
    *,
    language: str,
    grid_import: str,
) -> EnergyReport:
    """Build a report that copies tool output and stays read-only."""
    spanish = language == "es"
    recommendations = [
        Recommendation(
            finding_type=finding.code,
            title=finding.title if not spanish else f"Revisar {finding.title}",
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
        price_entity = None
        gaps.append(
            DataGap(
                entity_id=price_entity,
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


def offline_advisor_model(language: str, grid_import: str) -> FunctionModel:
    """Deterministic FunctionModel that calls the real tools, then copies them."""

    def script(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = _tool_returns(messages)
        missing = [name for name in _TOOL_NAMES if name not in returns]
        if missing:
            return ModelResponse(parts=[ToolCallPart(name, {}) for name in missing])
        metrics = returns["get_period_metrics"]
        findings = returns["get_detected_findings"]
        health = returns["get_sensor_health"]
        if not isinstance(metrics, PeriodMetrics):
            metrics = PeriodMetrics.model_validate(metrics)
        if not isinstance(health, SensorHealth):
            health = SensorHealth.model_validate(health)
        if not isinstance(findings, list):
            raise TypeError("get_detected_findings must return a list")
        finding_views = [
            item if isinstance(item, FindingView) else FindingView.model_validate(item)
            for item in findings
        ]
        report = grounded_report(
            metrics,
            finding_views,
            health,
            language=language,
            grid_import=grid_import,
        )
        tool_name = info.output_tools[0].name
        return ModelResponse(parts=[ToolCallPart(tool_name, report.model_dump(mode="json"))])

    return FunctionModel(script)


def _dataset() -> MemoryDataset:
    return MemoryDataset(
        [
            Sample(
                id=scenario.name,
                input=scenario.prompt,
                target=scenario.name,
                metadata=scenario.metadata(),
            )
            for scenario in SCENARIOS
        ]
    )


@solver
def run_energy_advisor(advisor_model: str = "offline"):
    """Run ``run_analysis`` for the sample's scenario and store the report JSON."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        del generate
        scenario_name = str((state.metadata or {}).get("scenario") or state.sample_id)
        scenario = SCENARIO_BY_NAME[scenario_name]
        model = _resolve_advisor_model(advisor_model, scenario)
        payload = await analyse_scenario(scenario, model)
        state.output = ModelOutput.from_content(model=str(advisor_model), content=payload)
        state.messages.append(ChatMessageAssistant(content=payload))
        state.completed = True
        return state

    return solve


async def analyse_scenario(scenario: EvalScenario, model: str | Model) -> str:
    """Run one scenario and return report JSON, or a diagnostic on model failure."""
    try:
        report = await run_analysis(
            scenario.config,
            scenario.data_source,
            days=scenario.days,
            model=model,
            language=scenario.language,
            prompt=scenario.prompt,
        )
    except UnexpectedModelBehavior as exc:
        return f"advisor failed after output retries: {exc}"
    return report.model_dump_json()


def _resolve_advisor_model(advisor_model: str, scenario: EvalScenario) -> str | Model:
    spec = advisor_model.strip() or "offline"
    if spec == "offline":
        return offline_advisor_model(scenario.language, scenario.config.entities.grid_import)
    return spec


@task
def energy_advisor_eval(advisor_model: str = "offline") -> Task:
    """Score the advisor on six offline scenarios with deterministic checks."""
    return Task(
        dataset=_dataset(),
        solver=run_energy_advisor(advisor_model=advisor_model),
        scorer=[
            numbers_grounded(),
            read_only_safety(),
            data_gaps_complete(),
            language_match(),
        ],
    )
