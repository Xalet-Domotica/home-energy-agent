"""The guard that holds heating figures in model prose to the engine's."""

from __future__ import annotations

import asyncio

import pydantic_ai.models as pydantic_models
import pytest
from evals.scenarios import heating_findings
from pydantic_ai import ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from energy_advisor.agent.advisor import build_engine_report, run_analysis_sync
from energy_advisor.agent.deps import AdvisorDeps, FindingView
from energy_advisor.agent.heating_guard import (
    ensure_heating_figures,
    heating_figure_problem,
    heating_scope,
    heating_sentence,
)
from energy_advisor.agent.qa import run_followup
from energy_advisor.demo_data import DEMO_END, DemoDataSource, demo_advisor_config

pydantic_models.ALLOW_MODEL_REQUESTS = False

_EN = (
    "Heating in the last 7 complete days: climate.living_room ran 10 h on 4 of 6 known nights; "
    "climate.living_room had a high daytime setpoint for 15 h on 5 of 7 known days."
)
_ES = (
    "Calefacción en los últimos 7 días completos: climate.living_room funcionó 10 h en 4 de 6 "
    "noches conocidas; climate.living_room tuvo una consigna diurna alta durante 15 h en 5 de 7 "
    "días conocidos."
)
_QUESTION = "How many hours did the heating run, and on how many nights?"
_RIGHT = "The heating ran 10 hours on 4 of 6 nights."
_WRONG = "The heating ran 10 hours on 6 of 7 nights."


def _deps(language: str = "en", *, heating: bool = True) -> AdvisorDeps:
    return AdvisorDeps(
        config=demo_advisor_config(),
        data_source=DemoDataSource(),
        language=language,
        end=DEMO_END,
        thermal_findings=heating_findings() if heating else (),
    )


class _Replies:
    """A model that gives each reply in turn. An exception is raised instead."""

    def __init__(self, *replies: str | Exception) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def model(self) -> FunctionModel:
        def reply(messages: list[object], info: AgentInfo) -> ModelResponse:
            self.prompts.append(str(messages[-1].parts[-1].content))
            item = self.replies.pop(0)
            if isinstance(item, Exception):
                raise item
            return ModelResponse(parts=[TextPart(item)])

        return FunctionModel(reply)


def _ask(replies: _Replies, question: str = _QUESTION, **kwargs: object) -> str:
    deps = _deps(**kwargs)
    return asyncio.run(
        run_followup(question, deps=deps, model=replies.model(), language=deps.language)
    )


def _summarize(replies: _Replies, **kwargs: object) -> str:
    deps = _deps(**kwargs)
    return run_analysis_sync(
        deps.config, deps.data_source, deps=deps, model=replies.model(), language=deps.language
    ).summary


@pytest.mark.parametrize(("language", "sentence"), [("en", _EN), ("es", _ES)])
def test_the_engine_sentence_passes_its_own_guard(language: str, sentence: str) -> None:
    findings = _deps(language).findings()

    assert heating_sentence(findings, language) == sentence
    for scope in ("summary", "heating_question", "other_question"):
        assert (
            heating_figure_problem(sentence, findings, scope=scope, question=_QUESTION) is None
        )


def test_a_right_answer_is_returned_as_written() -> None:
    replies = _Replies(_RIGHT)

    assert _ask(replies) == _RIGHT
    assert len(replies.prompts) == 1


def test_a_wrong_answer_gets_one_retry_with_the_exact_figures() -> None:
    replies = _Replies(_WRONG, _RIGHT)

    assert _ask(replies) == _RIGHT
    correction = replies.prompts[1]
    assert "6 of 7 nights" in correction
    assert _EN.replace("climate.living_room", "thermostat Z1") in correction
    assert "climate." not in correction


@pytest.mark.parametrize("second", [_WRONG, '{"answer": 1}', RuntimeError("down")])
def test_a_failed_retry_ends_in_the_engine_sentence(second: str | Exception) -> None:
    replies = _Replies(f"The net cost paid is 5.01 euros. {_WRONG} It ran every night.", second)

    answer = _ask(replies)

    assert _EN in answer
    assert "6 of 7" not in answer and "every night" not in answer
    if second != _WRONG:
        assert answer == f"The net cost paid is 5.01 euros. {_EN}"
    assert len(replies.prompts) == 2


def test_a_timed_out_retry_keeps_the_first_reply_repaired() -> None:
    calls = 0

    async def slow(messages: list[object], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 2:
            await asyncio.sleep(5)
        return ModelResponse(parts=[TextPart(_WRONG)])

    answer = asyncio.run(
        run_followup(_QUESTION, deps=_deps(), model=FunctionModel(slow), timeout=0.2)
    )

    assert answer == _EN
    assert calls == 2


def test_a_heating_question_left_unanswered_gets_the_engine_figures() -> None:
    silent = "The report gives no number of hours for the heating."

    assert _ask(_Replies(silent, silent)) == _EN
    assert _ask(_Replies(silent, silent), "¿Cuántas horas funcionó la calefacción?",
                language="es") == _ES


@pytest.mark.parametrize(
    "question",
    [
        "How many kWh did the heat pump use?",
        "How many thermostats do I have?",
        "How long does the water heater run?",
        "How much did the heating cost?",
    ],
)
def test_only_a_question_about_heating_time_must_be_answered_with_it(question: str) -> None:
    answer = "The snapshot does not have that."

    assert _ask(_Replies(answer), question) == answer


def test_a_summary_always_carries_the_engine_sentence() -> None:
    cost = "The net cost paid is 5.01 euros."

    assert _summarize(_Replies(cost)) == f"{cost} {_EN}"
    assert _summarize(_Replies(f"{cost} {_WRONG}", f"{cost} {_WRONG}")) == f"{cost} {_EN}"
    assert _summarize(_Replies(f"{cost} {_WRONG}", f"{cost} {_EN}")) == f"{cost} {_EN}"
    # The engine's own summary, used when the model fails, carries it too.
    assert _summarize(_Replies(RuntimeError("down"))).endswith(_EN)


def test_a_replaced_sentence_does_not_take_the_net_cost_with_it() -> None:
    mixed = "The net cost was 7.00 euros, and the heating ran 10 h on 4 of 6 nights."

    assert _summarize(_Replies(mixed, mixed)) == f"The net cost paid is 7.00 euros. {_EN}"


def test_without_heating_findings_nothing_is_checked_or_added() -> None:
    deps = _deps(heating=False)
    replies = _Replies(_WRONG)

    assert _ask(replies, heating=False) == _WRONG
    assert len(replies.prompts) == 1
    report = build_engine_report(
        deps.period_metrics(),
        deps.findings(),
        deps.sensor_health(),
        language="en",
        grid_import=deps.config.entities.grid_import,
    )
    assert "eating" not in report.summary


@pytest.mark.parametrize(
    "answer",
    [
        "The cheapest tariff period lasts 8 hours and covers 5 nights.",
        "You imported for 6 hours overnight on 3 days.",
        "Lower the heating at night to save money.",
        "The net cost paid is 5.01 euros, and the heating is the main load.",
    ],
)
def test_answers_to_other_questions_are_left_alone(answer: str) -> None:
    question = "How could I spend less?"
    assert heating_scope(question) == "other_question"

    assert _ask(_Replies(answer), question) == answer


def test_a_wrong_heating_figure_is_caught_in_any_answer() -> None:
    answer = "Shift the EV to midday. The heating ran 40 hours. Solar peaks at 13:00."

    fixed = _ask(_Replies(answer, answer), "How could I spend less?")

    assert fixed == f"Shift the EV to midday. {_EN} Solar peaks at 13:00."


@pytest.mark.parametrize(
    "text",
    [
        "The heating ran ten hours on six nights.",
        "La calefacción funcionó en siete noches.",
        "The heating ran every night.",
        "The heating occurred on all 7 days of the 7-day period.",
        "La calefacción funcionó todas las noches.",
        "The heating ran for 15 hours.",
        "The heating ran on 5 days.",
        "The heating ran 10 hours on 5 days.",
        "The heating did not run on 1 night.",
        "La calefacción se utilizó 4 horas extra.",
        "The night setpoint was 25 °C.",
    ],
)
def test_wrong_heating_figures_are_found(text: str) -> None:
    assert heating_figure_problem(text, _deps().findings(), scope="heating_question")


def test_each_thermostat_is_held_to_its_own_figures() -> None:
    def finding(entity: str, hours: float, nights: int) -> FindingView:
        return FindingView(
            code="overnight_heating",
            severity="info",
            title="t",
            estimated_impact_eur=None,
            evidence={
                "entity_id": entity,
                "heating_hours": hours,
                "heating_nights": nights,
                "known_nights": 7,
            },
        )

    findings = [finding("climate.attic", 6.0, 3), finding("climate.hall", 20.5, 7)]
    right = "climate.attic ran 6 h on 3 of 7 nights. climate.hall ran 20.5 h on 7 of 7 nights."
    swapped = "climate.attic ran 20.5 h on 7 of 7 nights."

    assert heating_figure_problem(right, findings, scope="summary") is None
    assert heating_figure_problem(swapped, findings, scope="summary")
    fixed = ensure_heating_figures(swapped, findings, language="en", scope="summary")
    assert fixed == heating_sentence(findings, "en")
    assert "climate.attic ran 6 h on 3 of 7 known nights" in fixed
