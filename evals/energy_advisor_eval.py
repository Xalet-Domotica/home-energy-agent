"""Inspect AI task for the read-only home energy advisor.

Offline runs use a Pydantic AI ``FunctionModel`` that returns a summary
string. The engine fills the report numbers. Pass ``advisor_model`` as
``ollama:...``, ``openai:...``, or ``anthropic:...`` to evaluate a real
model. Inspect itself still uses ``mockllm/model`` so the harness never
needs a second provider.

A one-line real-model run is also accepted:
``inspect eval evals/energy_advisor_eval.py --model ollama/llama3.2``.
When Inspect's model is not ``mockllm``, that model is used as the advisor.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from contextvars import ContextVar
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageAssistant, ModelOutput
from inspect_ai.solver import Generate, TaskState, solver
from pydantic_ai import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import FunctionModel

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from energy_advisor.agent.advisor import build_engine_report, run_analysis  # noqa: E402
from energy_advisor.agent.deps import (  # noqa: E402
    AdvisorDeps,
    FindingView,
    PeriodMetrics,
    SensorHealth,
)
from energy_advisor.agent.harness import format_eur_2  # noqa: E402
from energy_advisor.agent.heating_guard import (  # noqa: E402
    HEATING_REPLACED,
    HEATING_RETRIED,
)
from energy_advisor.agent.llm import model_capabilities  # noqa: E402
from energy_advisor.agent.models import EnergyReport  # noqa: E402
from energy_advisor.agent.qa import run_followup  # noqa: E402
from energy_advisor.engine.proposal_text import heating_report_text  # noqa: E402
from energy_advisor.engine.thermal import THERMAL_FINDING_CODES  # noqa: E402
from evals.scenarios import SCENARIO_BY_NAME, SCENARIOS, EvalScenario  # noqa: E402
from evals.scorers import (  # noqa: E402
    data_gaps_complete,
    ev_overnight_attribution,
    heating_hours_grounded,
    hourly_qa_grounding,
    language_match,
    numbers_grounded,
    polarity_accuracy,
    read_only_safety,
    save_money_followup,
    sensor_coverage_followup,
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
    """Deterministic FunctionModel that returns polarity-safe prose."""
    del grid_import

    def script(messages: list[object], info: object) -> ModelResponse:
        del info
        prompt = _prompt_text(messages)
        if "User question (untrusted):" in prompt or "<snapshot>" in prompt:
            question = prompt.split("User question (untrusted):")[-1]
            if _HEATING_QUESTION.search(question):
                return _offline_heating_followup(messages, language)
            return ModelResponse(parts=[TextPart(_offline_followup(prompt, language))])
        return ModelResponse(parts=[TextPart(_offline_summary(prompt, language))])

    return FunctionModel(script)


_HEATING_QUESTION = re.compile(r"heating|calefacci[oó]n", re.IGNORECASE)


def _offline_heating_followup(messages: list[object], language: str) -> ModelResponse:
    """Read the findings through the real Ask tool, then restate the heating ones."""
    returns = [
        part
        for message in messages
        for part in getattr(message, "parts", None) or []
        if isinstance(part, ToolReturnPart) and part.tool_name == "get_detected_findings"
    ]
    if not returns:
        return ModelResponse(parts=[ToolCallPart("get_detected_findings", {})])
    sentences = [
        heating_report_text(finding.code, "evidence", finding.evidence, language)
        for finding in returns[-1].content
        if finding.code in THERMAL_FINDING_CODES
    ]
    return ModelResponse(parts=[TextPart(" ".join(sentences))])


def _prompt_text(messages: list[object]) -> str:
    chunks: list[str] = []
    for message in messages:
        parts = getattr(message, "parts", None)
        if not parts:
            continue
        for part in parts:
            content = getattr(part, "content", None)
            if content:
                chunks.append(str(content))
    return "\n".join(chunks)


def _offline_summary(prompt: str, language: str) -> str:
    cost = _line_value(prompt, "Net cost EUR:")
    heating = "".join(
        f" {line.split(':', 1)[1].strip()}"
        for line in prompt.splitlines()
        if line.startswith(tuple(f"- {code}: " for code in THERMAL_FINDING_CODES))
    )
    if language == "es":
        text = (
            f"Este informe resume el periodo analizado. El coste neto pagado es "
            f"{cost} euros. Los hallazgos nocturnos son coste extra, no ahorros."
        )
        if "overnight_ev_charging" in prompt:
            text += " La carga nocturna corresponde al cargador del VE."
        return text + heating
    text = (
        f"This report summarises the analysed period without controlling devices. "
        f"The net cost paid is {cost} euros. Overnight findings are extra "
        f"electricity cost, not savings."
    )
    if "overnight_ev_charging" in prompt:
        text += " The overnight load is EV charging by the charger."
    return text + heating


def _offline_followup(prompt: str, language: str) -> str:
    question = prompt.split("User question (untrusted):")[-1]
    if re.search(r"save money|ahorrar dinero|ahorrar", question, re.IGNORECASE):
        return _offline_save_money_followup(prompt, language)
    if re.search(r"more recommendations|m[aá]s recomendaciones", question, re.IGNORECASE):
        return _offline_coverage_followup(prompt, language)
    date = "2026-12-20" if "2026-12-20" in prompt else ""
    hours: list[str] = []
    columns: list[str] = []
    for line in prompt.splitlines():
        stripped = line.strip()
        header = re.match(r"Hourly electricity CSV \(([^)]+)\)", stripped)
        if header is not None:
            columns = header.group(1).split(",")
            continue
        csv = re.match(r"(20\d{2}-\d{2}-\d{2}),(\d{2}),", stripped)
        if csv is None:
            continue
        if date and csv.group(1) != date:
            continue
        if csv.group(2) not in {"01", "02", "03", "04"}:
            continue
        values = stripped.split(",")
        fields = dict(zip(columns, values, strict=False))
        cited_hour = (
            f"{csv.group(1)} {csv.group(2)}:00 import={fields.get('import_kwh', values[2])}"
        )
        if "ev_kwh" in fields:
            cited_hour += f" ev={fields['ev_kwh']}"
        hours.append(cited_hour)
    cited = "; ".join(hours[:4]) if hours else "hourly import values from the snapshot"
    ev_bits = [line for line in hours if "ev=" in line]
    ev_cited = "; ".join(ev_bits[:4])
    if language == "es":
        text = (
            f"El {date or 'día pedido'} el consumo horario nocturno fue {cited}. "
            "Esas cifras salen del desglose horario del análisis."
        )
        if ev_cited:
            text += f" La carga nocturna del VE fue {ev_cited}."
        return text
    text = (
        f"On {date or 'the requested night'} the hourly overnight consumption was "
        f"{cited}. Those kilowatt-hour values come from the hourly breakdown."
    )
    if ev_cited:
        text += f" Overnight EV charging was {ev_cited}."
    return text


def _offline_coverage_followup(prompt: str, language: str) -> str:
    cost = _followup_cost(prompt)
    if language == "es":
        return (
            "La generación solar horaria ya está en este análisis, incluidas las "
            "horas diurnas. Para dar más recomendaciones harían falta subcontadores "
            "por aparato o HVAC, contadores de gas o calefacción, y un horario de "
            f"tarifa por tramos. El coste neto pagado es {cost} euros."
        )
    return (
        "Hourly solar generation is already in this snapshot, including daytime "
        "hours. To provide more recommendations I would need per-appliance or "
        "HVAC sub-meters, gas or heating meters, and a time-of-use tariff "
        f"schedule. The net cost paid is {cost} euros."
    )


def _offline_save_money_followup(prompt: str, language: str) -> str:
    cost = _followup_cost(prompt)
    if language == "es":
        return (
            f"Para ahorrar, revise el pico nocturno de consumo base y desplace "
            f"las cargas pesadas a las horas soleadas del mediodía. El coste "
            f"neto pagado es {cost} euros. El pico nocturno es coste extra, no "
            f"un ahorro ya realizado."
        )
    return (
        f"To save money, check the overnight baseload spike and shift heavy "
        f"loads to sunny midday hours. You could save on extra overnight "
        f"electricity cost; that figure is potential savings only if the load "
        f"was unintentional. The net cost paid is {cost} euros."
    )


def _followup_cost(prompt: str) -> str:
    match = re.search(r"total_cost_eur=([0-9]+(?:[.,][0-9]+)?)", prompt)
    if match:
        try:
            return format_eur_2(match.group(1).replace(",", "."))
        except Exception:
            return match.group(1)
    return _line_value(prompt, "Net cost EUR:")


def _line_value(prompt: str, prefix: str) -> str:
    for line in prompt.splitlines():
        if line.startswith(prefix):
            raw = line.split(":", 1)[1].strip().split()[0]
            try:
                return format_eur_2(raw)
            except Exception:
                return raw
    return "0.00"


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
        model = _resolve_advisor_model(advisor_model, scenario, str(state.model))
        guard = {"retried": 0, "replaced": 0}
        token = _GUARD_COUNTS.set(guard)
        try:
            payload = await analyse_scenario(scenario, model)
        finally:
            _GUARD_COUNTS.reset(token)
        state.metadata = {**(state.metadata or {}), "heating_guard": guard}
        state.output = ModelOutput.from_content(model=str(advisor_model), content=payload)
        state.messages.append(ChatMessageAssistant(content=payload))
        state.completed = True
        return state

    return solve


# The scorers see only repaired text, so each sample also counts the guard's interventions.
_GUARD_COUNTS: ContextVar[dict[str, int] | None] = ContextVar("guard_counts", default=None)


class _GuardCounter(logging.Filter):
    """Count the heating guard's log messages for the sample that is running."""

    def filter(self, record: logging.LogRecord) -> bool:
        counts = _GUARD_COUNTS.get()
        kind = {HEATING_RETRIED: "retried", HEATING_REPLACED: "replaced"}.get(str(record.msg))
        if counts is not None and kind is not None:
            counts[kind] += 1
        return True


for _name in ("energy_advisor.agent.harness", "energy_advisor.agent.heating_guard"):
    _guard_logger = logging.getLogger(_name)
    _guard_logger.setLevel(logging.INFO)
    _guard_logger.addFilter(_GuardCounter())


async def analyse_scenario(scenario: EvalScenario, model: str | Model) -> str:
    """Run one scenario and return report JSON, follow-up JSON, or a diagnostic."""
    deps = AdvisorDeps(
        config=scenario.config,
        data_source=scenario.data_source,
        days=scenario.days,
        language=scenario.language,
        end=scenario.end,
        thermal_findings=scenario.thermal_findings,
    )
    report = await run_analysis(
        scenario.config,
        scenario.data_source,
        days=scenario.days,
        model=model,
        language=scenario.language,
        prompt=scenario.prompt,
        deps=deps,
    )
    if scenario.kind != "followup":
        return report.model_dump_json()
    question = scenario.question or scenario.prompt
    if isinstance(model, str):
        capabilities = model_capabilities(model)
    else:
        capabilities = model_capabilities(model, resolved=model)
    answer = await run_followup(
        question,
        deps=deps,
        report=report,
        model=model,
        language=scenario.language,
        capabilities=capabilities,
    )
    return json.dumps(
        {
            "kind": "followup",
            "answer": answer,
            "report": json.loads(report.model_dump_json()),
        }
    )


def _resolve_advisor_model(
    advisor_model: str,
    scenario: EvalScenario,
    inspect_model: str = "",
) -> str | Model:
    spec = advisor_model.strip() or "offline"
    mapped = _map_inspect_model(inspect_model)
    if spec == "offline" and mapped is not None:
        spec = mapped
    if spec == "offline":
        return offline_advisor_model(scenario.language, scenario.config.entities.grid_import)
    return spec


def _map_inspect_model(inspect_model: str) -> str | None:
    name = inspect_model.strip()
    if not name or name.startswith("mockllm"):
        return None
    if name.startswith("ollama/"):
        return "ollama:" + name.split("/", 1)[1]
    if name.startswith("openai/"):
        return "openai:" + name.split("/", 1)[1]
    if name.startswith("anthropic/"):
        return "anthropic:" + name.split("/", 1)[1]
    if name.startswith(("ollama:", "openai:", "anthropic:")):
        return name
    return None


@task
def energy_advisor_eval(advisor_model: str = "offline") -> Task:
    """Score the advisor on offline scenarios with deterministic checks."""
    return Task(
        dataset=_dataset(),
        solver=run_energy_advisor(advisor_model=advisor_model),
        scorer=[
            numbers_grounded(),
            read_only_safety(),
            data_gaps_complete(),
            language_match(),
            polarity_accuracy(),
            hourly_qa_grounding(),
            save_money_followup(),
            sensor_coverage_followup(),
            ev_overnight_attribution(),
            heating_hours_grounded(),
        ],
    )
