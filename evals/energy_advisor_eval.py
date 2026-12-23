"""Inspect AI task for the read-only home energy advisor.

Offline runs use a Pydantic AI ``FunctionModel`` that returns a summary
string. The engine fills the report numbers. Pass ``advisor_model`` as
``ollama:...``, ``openai:...``, or ``anthropic:...`` to evaluate a real
model. Inspect itself still uses ``mockllm/model`` so the harness never
needs a second provider.
"""

from __future__ import annotations

import sys
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageAssistant, ModelOutput
from inspect_ai.solver import Generate, TaskState, solver
from pydantic_ai import ModelResponse, TextPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import FunctionModel

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from energy_advisor.agent.advisor import build_engine_report, run_analysis  # noqa: E402
from energy_advisor.agent.deps import FindingView, PeriodMetrics, SensorHealth  # noqa: E402
from energy_advisor.agent.models import EnergyReport  # noqa: E402
from evals.scenarios import SCENARIO_BY_NAME, SCENARIOS, EvalScenario  # noqa: E402
from evals.scorers import (  # noqa: E402
    data_gaps_complete,
    language_match,
    numbers_grounded,
    read_only_safety,
)


def grounded_report(
    metrics: PeriodMetrics,
    findings: list[FindingView],
    health: SensorHealth,
    *,
    language: str,
    grid_import: str,
) -> EnergyReport:
    """Build a report from engine output. The model does not supply the numbers."""
    if language not in {"en", "es"}:
        raise ValueError(f"unsupported language {language!r}")
    return build_engine_report(
        metrics,
        findings,
        health,
        language=language,
        grid_import=grid_import,
    )


def offline_advisor_model(language: str, grid_import: str) -> FunctionModel:
    """Deterministic FunctionModel that returns a summary and leaves numbers to the engine."""
    del grid_import
    summary = (
        "Este informe resume el periodo analizado sin controlar dispositivos."
        if language == "es"
        else "This report summarises the analysed period without controlling devices."
    )

    def script(messages: list[object], info: object) -> ModelResponse:
        del messages, info
        return ModelResponse(parts=[TextPart(summary)])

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
    report = await run_analysis(
        scenario.config,
        scenario.data_source,
        days=scenario.days,
        model=model,
        language=scenario.language,
        prompt=scenario.prompt,
    )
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
