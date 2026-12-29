"""The guard that holds heating figures in model prose to the engine's."""

from __future__ import annotations

import asyncio
import time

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


@pytest.mark.parametrize(
    ("mixed", "cost"),
    [
        # Beside the heating clause, in one of its own.
        (
            "The net cost was 7.00 euros, and the heating ran 10 h on 4 of 6 nights.",
            "The net cost paid is 7.00 euros.",
        ),
        # Inside the heating clause.
        (
            "The heating ran 10 h on 4 of 6 nights at a net cost of 7.00 euros.",
            "The net cost paid is 7.00 euros.",
        ),
    ],
)
def test_a_replaced_sentence_does_not_take_the_net_cost_with_it(mixed: str, cost: str) -> None:
    assert _summarize(_Replies(mixed, mixed)) == f"{cost} {_EN}"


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
        "Lowering the setpoint by 1 °C overnight and charging the EV from 02:00 to 06:00 are "
        "the two best steps.",
        "Baja la consigna de noche 1 °C y carga el coche de 02:00 a 06:00.",
        "Lower the thermostat by 1 °C at night.",
        "Set the thermostat to 18 °C at night.",
        "Run the water heater for 2 hours at midday.",
        "Programa el calentador de agua 2 horas en esa franja.",
        "Enciende el termo eléctrico 3 horas al mediodía.",
        "The evening setpoint of the thermostat was 20 °C.",
        "The extra overnight cost of 0.19 euros on 18 June is not from heating.",
        "The heating may run more than needed; consider lowering the setpoint by 2 °C.",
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


@pytest.mark.parametrize(
    "text",
    [
        # Number words.
        "The heating ran twenty hours.",
        "The heating ran sixteen hours.",
        "The heating ran for one hour.",
        "The heating ran thirty-two hours.",
        "La calefacción funcionó veinte horas.",
        "La calefacción funcionó dieciséis horas.",
        "La calefacción funcionó una hora.",
        "The heating ran 10 hours on 4 nights. That adds up to twenty hours.",
        # Markdown, reversed pairs, averages and partial figures.
        "The heating ran for **30** hours on **7** nights.",
        "The heating ran 10 hours on 4 nights of 7.",
        "The heating ran on 4 nights out of 7.",
        "La calefacción funcionó 4 noches de 7.",
        "The heating ran 10 hours nightly.",
        "The heating ran 10 h daily.",
        "La calefacción funcionó 10 horas diarias.",
        "The heating ran between 8 and 10 hours.",
        "The heating ran 8-10 hours.",
        "The heating ran 10h30.",
        "La calefacción funcionó 10 horas y media.",
        # The topic carries over abbreviations, lists and follow-on sentences.
        "The heating ran for approx. 30 hours on 7 nights.",
        "Heating:\n- 30 hours in total\n- 6 of 7 nights",
        "Heating was the main thing. The system ran 30 hours on 7 nights.",
        "The heating was on overnight. In total, 30 hours on 7 nights.",
        "You should know the heating is running 40 hours a week.",
        # Not advice, despite "set", "may", "suggests" and "by".
        "The heating is set to 25 °C at night.",
        "La calefacción está programada a 25 °C por la noche.",
        "Your overnight baseload may be caused by the heating running 40 hours.",
        "The data suggests the heating runs on 6 of 7 nights.",
        "The heating runs for a total of 40 hours by night.",
        "You can see that the heating runs 40 hours on 6 of 7 nights.",
        "The heating ran 3 hours daily.",
        "The heating ran 10 hours on 4 nights of 6 days.",
        "Turn down the heating: 40 hours is a lot.",
        # Money given to heating.
        "The heating was not cheap: 20 euros.",
        "The heating cost you 20 euros this week.",
        "Heating used 35 kWh, so lower it.",
        "The living room thermostat could save you 15 euros a month.",
        "La calefacción te ha costado 20 euros.",
    ],
)
def test_wrong_figures_are_found_whatever_the_question(text: str) -> None:
    for scope in ("summary", "heating_question", "other_question"):
        assert heating_figure_problem(text, _deps().findings(), scope=scope), scope


@pytest.mark.parametrize(
    "text",
    [
        "The living room ran 10 hours on all 7 days.",
        "The living room ran 10 hours on 3 days.",
        "The living room was warm for 10 h on 6 of 7 days.",
        "The living room ran on 7 of 7 nights.",
    ],
)
def test_a_summary_count_is_checked_without_a_heating_word(text: str) -> None:
    findings = _deps().findings()

    assert heating_figure_problem(text, findings, scope="summary")
    assert ensure_heating_figures(text, findings, language="en", scope="summary") == _EN


def test_naming_the_data_does_not_excuse_a_wrong_figure() -> None:
    text = "Based on the data it ran for 30 hours on 6 nights."

    assert heating_figure_problem(text, _deps().findings(), scope="heating_question")


@pytest.mark.parametrize(
    "text",
    [
        "In the past week (7 days) the heating ran 10 hours on 4 of 6 nights.",
        "Durante la última semana (7 días) la calefacción funcionó 10 horas en 4 noches.",
        "The heating ran ten hours on four of six nights.",
        "The heating ran for **10** hours on **4** nights.",
        "The heating ran 2 and a half hours per night.",
        "The heating ran 10 hours on 4 nights out of 6.",
    ],
)
def test_right_figures_pass_in_other_phrasings(text: str) -> None:
    for scope in ("summary", "heating_question", "other_question"):
        assert heating_figure_problem(text, _deps().findings(), scope=scope) is None


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (
            "How long was the heating on last night?",
            "The snapshot only has 7-day heating totals, so I cannot say.",
        ),
        (
            "How long does the heating take to warm the house?",
            "The snapshot does not measure how fast the heating warms the house.",
        ),
        (
            "How long should I run the heating at night?",
            "Lower the thermostat before bed and raise it in the morning.",
        ),
        (
            "¿Cuánto tiempo estuvo la calefacción encendida anoche?",
            "Solo hay totales de calefacción de 7 días.",
        ),
        (
            "How many nights was climate.garage heating on?",
            "There is no heating finding for that thermostat.",
        ),
    ],
)
def test_an_honest_answer_outside_the_findings_is_kept(question: str, answer: str) -> None:
    replies = _Replies(answer)

    assert _ask(replies, question) == answer
    assert len(replies.prompts) == 1


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (
            "Should I lower the thermostat at night?",
            "Yes, lowering the thermostat by 1 °C at night could save energy.",
        ),
        (
            "¿Bajo la consigna del termostato por la noche?",
            "Puedes bajar la consigna 1 o 2 °C por la noche para ahorrar.",
        ),
        (
            "Did the heating run every night?",
            "No, the heating did not run every night. It ran on 4 of 6 nights.",
        ),
    ],
)
def test_a_heating_question_keeps_its_advice_and_denials(question: str, answer: str) -> None:
    assert _ask(_Replies(answer), question) == answer


def test_a_missing_figure_is_added_without_losing_the_rest() -> None:
    answer = "It was cold this week. The heating runs mostly overnight."

    assert _ask(_Replies(answer, answer)) == f"{answer} {_EN}"


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (
            "Charging the EV cost 3.10 euros and the heating ran 40 hours.",
            f"Charging the EV cost 3.10 euros. {_EN}",
        ),
        (
            "You imported 40.00 kWh, paid 5.01 euros, and the heating ran 40 hours.",
            f"You imported 40.00 kWh, paid 5.01 euros. {_EN}",
        ),
        (
            "The heating ran 40 hours, and the EV should charge at midday.",
            f"{_EN} The EV should charge at midday.",
        ),
        # What cannot stand alone goes with the heating.
        ("There were high overnight loads for the EV, and the heating ran 40 hours.",
         f"There were high overnight loads for the EV. {_EN}"),
        ("The heating ran 40 hours, or opportunities for EV charging.", _EN),
        ("The heating ran 40 hours, and expensive EV charging, which could be moved.", _EN),
        ("Based on the data of the grid, the heating ran 40 hours.", _EN),
        ("The two main loads are the EV charger and the heating, which ran 40 hours.", _EN),
        ("Solar covered most of the day (63 kWh exported) and the heating ran 40 hours.", _EN),
        ("The heating ran 40 hours (the battery sensor was unavailable).", _EN),
        ("**The EV charged at night, and the heating ran 40 hours.**", _EN),
    ],
)
def test_other_facts_of_a_replaced_sentence_are_kept(answer: str, expected: str) -> None:
    fixed = ensure_heating_figures(
        answer, _deps().findings(), language="en", scope="other_question"
    )

    assert fixed == expected


def _night_finding(entity: str, hours: float, nights: int, **extra: float) -> FindingView:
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
            **extra,
        },
    )


@pytest.mark.parametrize(
    "text",
    [
        "climate.attic ran 20.5 h on 7 of 7 nights and climate.hall ran 6 h on 3 of 7 nights.",
        "climate.attic ran overnight. It ran 20.5 h on 7 of 7 nights.",
        "The heating ran 6 h on 7 of 7 nights.",
    ],
)
def test_figures_of_two_thermostats_cannot_be_swapped_or_mixed(text: str) -> None:
    findings = [_night_finding("climate.attic", 6.0, 3), _night_finding("climate.hall", 20.5, 7)]
    right = "climate.attic ran 6 h on 3 of 7 nights and climate.hall ran 20.5 h on 7 of 7 nights."

    assert heating_figure_problem(text, findings, scope="summary")
    assert heating_figure_problem(right, findings, scope="summary") is None


def test_every_setpoint_the_model_sees_may_be_stated() -> None:
    findings = [
        _night_finding(
            "climate.hall",
            6.0,
            3,
            median_evening_setpoint_c=21.5,
            min_setpoint_23_07_c=18.0,
        )
    ]
    for text in (
        "The evening setpoint of the thermostat was 21.5 °C.",
        "The lowest night setpoint of the thermostat was 18 °C.",
    ):
        assert heating_figure_problem(text, findings, scope="heating_question") is None
    wrong = "The night setpoint of the thermostat was 21.5 °C."
    assert heating_figure_problem(wrong, findings, scope="heating_question")


@pytest.mark.parametrize(
    "text",
    [
        "The heating ran 10 hours, " * 1000,
        "heating" + " " * 40_000 + "x",
        "The heating ran 10 hours on 4 nights. " * 600,
        "heating " + "1 " * 20_000,
    ],
)
def test_repetitive_text_is_checked_quickly(text: str) -> None:
    findings = _deps().findings()
    start = time.perf_counter()

    ensure_heating_figures(text, findings, language="en", scope="summary")

    assert time.perf_counter() - start < 2
