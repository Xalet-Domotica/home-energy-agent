"""Hold the heating figures in a model's prose to the engine's.

A small model can read the right heating findings and still restate them wrongly
("10 hours on 6 of 7 days"). This module finds such figures. The harness then asks the
model once more with the exact engine figures, and ``ensure_heating_figures`` replaces the
heating sentences with an engine-built one when the reply is still wrong.

The check leans strict on purpose. A false alarm costs one retry and an engine-built
sentence; a miss shows the user a wrong figure.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from decimal import Decimal
from typing import Literal

from energy_advisor.agent.deps import FindingView
from energy_advisor.engine.proposal_text import heating_sentence_text
from energy_advisor.engine.thermal import THERMAL_FINDING_CODES

# What the text is about. A summary, or an answer to a question about heating, may be
# describing the heating without naming it, so there an unattributed figure is checked too.
HeatingScope = Literal["summary", "heating_question", "other_question"]

_HEATING_WORD = re.compile(
    r"\b(?:heating|heated|heats?|boilers?|radiators?|thermostats?|setbacks?|set-?points?|"
    r"calefacci[oó]n|calefactor(?:es)?|calent\w+|calderas?|radiador(?:es)?|termostatos?|"
    r"consignas?|reducci[oó]n nocturna)\b|\bclimate\.",
    re.IGNORECASE,
)
# The engine's baseload note names these beside a euro figure, so they put hours and counts
# on the heating topic but not money.
_HEAT_SOURCE = re.compile(
    r"\b(?:heat[\s-]?pumps?|(?<!water )(?<!water-)heaters?|bombas? de calor)\b", re.IGNORECASE
)
_WATER_HEATER = re.compile(r"\b(?:water heaters?|heat[\s-]?pumps?)\b", re.IGNORECASE)
_OTHER_TOPIC = re.compile(
    r"\b(?:grid|import\w*|export\w*|batter(?:y|ies)|evs?|car|vehicles?|charg(?:er|ers|ing|ed)|"
    r"solar|pv|sensors?|data|missing|readings?|tariffs?|prices?|baseload|(?-i:VE)|red|"
    r"bater[ií]as?|veh[ií]culos?|coche|cargador|carga|carg[oó]|fotovoltaic[ao]s?|"
    r"sensor(?:es)?|datos|lecturas?|faltan?|tarifas?|precios?)\b",
    re.IGNORECASE,
)
_BACK_REFERENCE = re.compile(
    r"^\W*(?:(?:and|but|so|also|y|pero|adem[aá]s|tambi[eé]n)\b\W*)?"
    r"(?:that|this|these|those|it|they|which|eso|esto|ello|esa|ese|estas?|estos)\b",
    re.IGNORECASE,
)
_NIGHT = re.compile(r"night|setback|\bnoches?\b|nocturn", re.IGNORECASE)
_DAYTIME = re.compile(
    r"daytime|\bby day\b|\bday set-?point|\b(?:during|in) the day\b|\bde d[ií]a\b|diurn|"
    r"\bdurante el d[ií]a\b",
    re.IGNORECASE,
)
# The day finding is about time at a high setpoint, not about the heating running.
_SETPOINT = re.compile(
    r"daytime|\bset-?points?\b|\bset (?:to|at|high)\b|temperature|\bhigh\b|[°º]|\bdegrees?\b|"
    r"consigna|temperatura|\balt[ao]s?\b|\bgrados?\b|diurn",
    re.IGNORECASE,
)
# A high setpoint is the day finding, unless its clause names the night.
_HIGH_SETPOINT = re.compile(
    r"\b(?:set-?points?|consignas?)\b.*\b(?:high|above|alt[ao]s?)\b|"
    r"\b(?:high|above|alt[ao]s?)\b.*\b(?:set-?points?|consignas?)\b",
    re.IGNORECASE,
)
_CLAUSE_BREAK = re.compile(
    r"[;:,]\s|\s(?:and|but|while|whereas|so|because|although|though|despite|"
    r"y|pero|mientras|porque|aunque)\s|\s[-–]\s|[—()]",
    re.IGNORECASE,
)
_BARE_CLAUSE = re.compile(
    r"\W*(?:(?:lasting|for|about|around|approximately|roughly|a total of|totall?ing|"
    r"durante|unas?|unos|aproximadamente|un total de)\s+)*"
    r"\d+(?:[.,]\d+)?(?:\s+(?:of|out of|de)\s+\d+)?[\s-]*"
    r"(?:h|hrs?|hours?|horas?|min|mins|minutes?|minutos?|nights?|noches?|days?|d[ií]as?)"
    r"(?:\s+(?:in total|total|en total))?\W*",
    re.IGNORECASE,
)

_UNITS = r"(?P<unit>nights?|noches?|days?|d[ií]as?)\b"
_FIGURE = r"(?<![\d.,])(?P<value>\d+(?:[.,]\d+)?)"
_HOURS = re.compile(_FIGURE + r"[\s-]*(?:h|hrs?|hours?|horas?)\b", re.IGNORECASE)
_MINUTES = re.compile(_FIGURE + r"[\s-]*(?:min|mins|minutes?|minutos?)\b", re.IGNORECASE)
_TEMPERATURE = re.compile(
    _FIGURE + r"\s*(?:[°º]\s*[CF]?(?!\w)|℃|C\b|(?i:degrees?|grados?)\b)"
)
_AVERAGE = re.compile(
    r"\s*(?:on average\s+|de media\s+)?(?:per|a|each|every|por|cada|al)\s+" + _UNITS,
    re.IGNORECASE,
)
_PAIR = re.compile(
    r"(?<![\d.,])(?P<count>\d+)\s*(?:out of|of|de|/)\s*(?:(?:a total of|un total de|the|las|los)"
    r"\s+)?(?P<known>\d+)\s+(?:known\s+|complete\s+|full\s+)?" + _UNITS,
    re.IGNORECASE,
)
_KNOWN_COUNT = re.compile(
    r"(?:\b(?:of|de)\s+(?:the|las|los)\s+(?P<of>\d+)\s+(?:known\s+)?|"
    r"(?<![\d.,])(?P<known>\d+)\s+known\s+)" + _UNITS + r"|"
    r"(?<![\d.,])(?P<es>\d+)\s+(?P<es_unit>noches|d[ií]as)\s+conocid[ao]s",
    re.IGNORECASE,
)
_COUNT = re.compile(
    r"(?<![\d.,])(?P<count>\d+)\s+(?:[a-záéíóú]+\s+)?" + _UNITS, re.IGNORECASE
)
# "every night" is a count as well: all the known ones.
_EVERY = re.compile(
    r"\b(?:all|every|each|todas?|todos?|cada)\s+(?:(?:of|the|las|los|de)\s+)*"
    r"(?:(?:last|past|[uú]ltim[ao]s)\s+)?(?:\d+\s+)?(?:known\s+|complete\s+|full\s+)?" + _UNITS,
    re.IGNORECASE,
)
_WINDOW = re.compile(
    r"\b7-day\b|\b(?:(?:last|past|previous|covers?|covering|cubre|[uú]ltimos?|period of|"
    r"per[ií]odo de)|(?:across|over|during|in|within) the|(?:en|durante|a lo largo de) los)"
    r"(?:\s+[uú]ltimos)?\s+7\s+(?:complete\s+|full\s+|known\s+)?(?:days?|d[ií]as)\b"
    r"(?:\s+(?:completos|analizados))?",
    re.IGNORECASE,
)
_GAS = re.compile(r"\d\s*(?:m³|m\^?3\b|cubic\s+met\w+|metros?\s+c[uú]bicos?)", re.IGNORECASE)
_MONEY = re.compile(
    r"(?:€|\beur)\s*\d|\d\s*(?:€|(?:eur|euros?|cents?|c[eé]ntimos?)\b|kwh|kilowatt|kilovatio)",
    re.IGNORECASE,
)
_SAVING = re.compile(r"\b(?:sav(?:e|es|ed|ing|ings)|ahorr\w*)\b", re.IGNORECASE)
_NEGATED = re.compile(r"\b(?:no|not|never|cannot|without|nunca|tampoco|sin)\b|n['’]t\b", re.I)
_CLIMATE_ID = re.compile(r"climate\.[a-z0-9_]+", re.IGNORECASE)
_CLOCK = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b|\b\d{1,2}:\d{2}(?:\s*h\b)?")
_NUMBER_WORDS = {
    word: str(value)
    for value, words in enumerate(
        (
            "two dos",
            "three tres",
            "four cuatro",
            "five cinco",
            "six seis",
            "seven siete",
            "eight ocho",
            "nine nueve",
            "ten diez",
            "eleven once",
            "twelve doce",
            "thirteen trece",
            "fourteen catorce",
            "fifteen quince",
        ),
        start=2,
    )
    for word in words.split()
}
# Only beside a unit: "once" is also an English word.
_NUMBER_WORD = re.compile(
    r"\b(" + "|".join(_NUMBER_WORDS) + r")\b(?=\s+(?:(?:of|out of|de)\b|(?:[a-záéíóú]+\s+)?"
    r"(?:hours?|horas?|nights?|noches?|days?|d[ií]as?)\b))",
    re.IGNORECASE,
)

_HEATING_QUESTION = re.compile(
    _HEATING_WORD.pattern + "|" + _HEAT_SOURCE.pattern, re.IGNORECASE
)
_QUANTITY_QUESTION = re.compile(
    r"\bhow (?:long|much time|many (?:hours|nights|days))\b|"
    r"\bcu[aá]nt[ao]s (?:horas|noches|d[ií]as)\b|\bcu[aá]nto tiempo\b",
    re.IGNORECASE,
)
_SETPOINT_QUESTION = re.compile(r"\bset-?points?\b|\bconsignas?\b", re.IGNORECASE)

_SEPARATOR = re.compile(r"((?<=[.!?])\s+|\s*\n+)")
# The evidence keys of each finding: hours, count, known count, and the unit counted.
_KEYS = {
    "overnight_heating": ("heating_hours", "heating_nights", "known_nights", "night"),
    "high_daytime_setpoint": ("high_hours", "high_days", "known_days", "day"),
}
_SETPOINT_KEYS = {
    "night": ("median_night_setpoint_c",),
    "day": ("median_day_setpoint_c", "median_setpoint_c"),
}


def heating_findings(findings: Iterable[FindingView]) -> list[FindingView]:
    """Only the heating findings."""
    return [finding for finding in findings if finding.code in THERMAL_FINDING_CODES]


def heating_scope(question: str) -> HeatingScope:
    """How strictly to read an answer to ``question``."""
    return "heating_question" if _HEATING_QUESTION.search(question) else "other_question"


def heating_sentence(findings: Iterable[FindingView], language: Literal["en", "es"]) -> str:
    """The engine's heating figures as one sentence, or ``""`` without heating findings."""
    heating = heating_findings(findings)
    if not heating:
        return ""
    return heating_sentence_text([(item.code, item.evidence) for item in heating], language)


def heating_figure_problem(
    text: str,
    findings: Iterable[FindingView],
    *,
    scope: HeatingScope,
    question: str = "",
) -> str | None:
    """Why ``text`` does not match the engine's heating figures, or ``None``.

    For a question that asks for a heating quantity, leaving the figure out is a problem.
    """
    heating = heating_findings(findings)
    if not heating:
        return None
    for sentence, about_heating in _sentences(text):
        problem = _sentence_problem(sentence, about_heating, heating, scope)
        if problem:
            return problem
    return _missing_figure(text, heating, question)


def ensure_heating_figures(
    text: str,
    findings: Iterable[FindingView],
    *,
    language: Literal["en", "es"],
    scope: HeatingScope,
    question: str = "",
) -> str:
    """``text`` with no heating figure that differs from the engine's.

    When one does, every heating sentence gives way to the engine's sentence. A summary
    always ends up with that sentence.
    """
    heating = heating_findings(findings)
    if not heating:
        return text
    engine_sentence = heating_sentence(heating, language)
    if heating_figure_problem(text, heating, scope=scope, question=question) is None:
        if scope != "summary" or engine_sentence in text:
            return text
        return _joined(text, engine_sentence)

    kept: list[str] = []
    placed = False
    pieces = _SEPARATOR.split(text)
    marks = iter(_sentences(text))
    for index in range(0, len(pieces), 2):
        separator = pieces[index + 1] if index + 1 < len(pieces) else ""
        if not pieces[index].strip():
            kept.append(pieces[index] + separator)
            continue
        sentence, about_heating = next(marks)
        if not about_heating and not _sentence_problem(sentence, False, heating, scope):
            kept.append(sentence + separator)
        elif not placed:
            kept.append(engine_sentence + separator)
            placed = True
    replaced = "".join(kept).strip()
    return replaced if placed else _joined(replaced, engine_sentence)


def heating_correction(problem: str, engine_sentence: str) -> str:
    """The one corrective prompt, with the exact figures to use."""
    return (
        f"Your previous reply does not match the engine's heating figures: {problem}. "
        "Write the whole reply again in plain prose. Use exactly these heating figures and "
        f"no others: {engine_sentence} Keep heating in its own sentence, without any cost, "
        "kilowatt-hours or savings."
    )


def _joined(text: str, sentence: str) -> str:
    stripped = text.rstrip()
    if stripped and stripped[-1] not in ".!?":
        stripped += "."
    return f"{stripped} {sentence}".strip()


def _sentences(text: str) -> Iterator[tuple[str, bool]]:
    """Each sentence, and whether it is about heating or points back at one that is."""
    previous = False
    for sentence in _SEPARATOR.split(text)[::2]:
        if not sentence.strip():
            continue
        named = _HEATING_WORD.search(_WATER_HEATER.sub(" ", sentence)) is not None
        previous = (
            named
            or (_HEAT_SOURCE.search(sentence) is not None and _MONEY.search(sentence) is None)
            or (previous and _BACK_REFERENCE.search(sentence) is not None)
        )
        yield sentence, previous


def _sentence_problem(
    sentence: str, about_heating: bool, heating: list[FindingView], scope: HeatingScope
) -> str | None:
    if not about_heating and scope == "other_question":
        return None
    findings = _named(sentence, heating)
    plain = _CLOCK.sub(" ", _CLIMATE_ID.sub("thermostat", sentence))
    plain = _NUMBER_WORD.sub(lambda match: _NUMBER_WORDS[match.group(1).lower()], plain)
    problem = _duration_problem(plain, findings) or _temperature_problem(plain, findings)
    if problem is None and (about_heating or scope == "heating_question"):
        problem = _count_problem(plain, findings)
    if problem is None and scope != "other_question":
        gas = _GAS.search(plain)
        if gas is not None:
            return f"{gas.group(0)!r} is a gas figure, and there is none"
        if about_heating:
            problem = _money_problem(plain)
    return problem


def _named(sentence: str, heating: list[FindingView]) -> list[FindingView]:
    """The findings of the thermostats ``sentence`` names, or all of them."""
    ids = {match.group(0).rstrip("_").lower() for match in _CLIMATE_ID.finditer(sentence)}
    return [item for item in heating if str(item.evidence["entity_id"]).lower() in ids] or heating


def _number(raw: object) -> Decimal:
    return Decimal(str(raw).replace(",", "."))


def _clause(sentence: str, position: int) -> tuple[int, str]:
    """The start and the text of the clause at ``position``."""
    start, end = 0, len(sentence)
    for match in _CLAUSE_BREAK.finditer(sentence):
        if match.end() <= position:
            start = match.end()
        elif match.start() >= position:
            end = match.start()
            break
    return start, sentence[start:end]


def _names_other_topic(sentence: str, position: int) -> bool:
    """Whether the figure at ``position`` belongs to something other than heating.

    A clause that is only a quantity takes its topic from the clause before it.
    """
    start, clause = _clause(sentence, position)
    if _BARE_CLAUSE.fullmatch(clause):
        for earlier in reversed(_CLAUSE_BREAK.split(sentence[:start])):
            if earlier.strip() and not _BARE_CLAUSE.fullmatch(earlier):
                clause = earlier
                break
    heats = _HEATING_WORD.search(clause) or _HEAT_SOURCE.search(clause)
    return heats is None and _OTHER_TOPIC.search(clause) is not None


def _unit(raw: str) -> str:
    return "night" if raw.lower().startswith("n") else "day"


def _counts(findings: list[FindingView], unit: str) -> list[tuple[int, int]]:
    return [
        (int(item.evidence[count]), int(item.evidence[known]))
        for item in findings
        for _hours, count, known, counted in [_KEYS[item.code]]
        if counted == unit
    ]


def _period(sentence: str, position: int, findings: list[FindingView]) -> str | None:
    """``"night"`` or ``"day"`` for the figure at ``position``, when the text says so."""
    clause = _WINDOW.sub(" ", _clause(sentence, position)[1])
    for part in (clause, _WINDOW.sub(" ", sentence)):
        # Only a day count the engine has makes this the day figure. A wrong one is
        # reported as a wrong count, not blamed on the hours beside it.
        day_counts = {count for count, _known in _counts(findings, "day")}
        night = _NIGHT.search(part) is not None
        day = _DAYTIME.search(part) is not None or any(
            _unit(match["unit"]) == "day" and int(match["count"]) in day_counts
            for pattern in (_PAIR, _COUNT)
            for match in pattern.finditer(part)
        )
        if not night and _HIGH_SETPOINT.search(part):
            day = True
        if night != day:
            return "night" if night else "day"
    return None


def _duration_problem(sentence: str, findings: list[FindingView]) -> str | None:
    for pattern, per_hour in ((_HOURS, 1), (_MINUTES, 60)):
        for match in pattern.finditer(sentence):
            if _names_other_topic(sentence, match.start()):
                continue
            value = _number(match["value"])
            average = _AVERAGE.match(sentence, match.end())
            if average is not None:
                if not _is_average(value / per_hour, _unit(average["unit"]), findings):
                    return f"{match.group(0)!r} per {_unit(average['unit'])} is wrong"
                continue
            period = _period(sentence, match.start(), findings)
            allowed = {
                _number(item.evidence[hours]) * per_hour
                for item in findings
                for hours, _count, _known, counted in [_KEYS[item.code]]
                if period in (None, counted)
                and (counted == "night" or _SETPOINT.search(sentence) is not None)
            }
            if value not in allowed:
                return f"{match.group(0)!r} is not a heating figure of the engine"
    return None


def _is_average(value: Decimal, unit: str, findings: list[FindingView]) -> bool:
    for item in findings:
        hours, count, _known, counted = _KEYS[item.code]
        number = int(item.evidence[count])
        # Allows an average rounded to one decimal.
        if counted == unit and abs(value * number - _number(item.evidence[hours])) <= (
            Decimal("0.05") * number
        ):
            return True
    return False


def _temperature_problem(sentence: str, findings: list[FindingView]) -> str | None:
    for match in _TEMPERATURE.finditer(sentence):
        period = _period(sentence, match.start(), findings)
        allowed = {
            _number(item.evidence[key])
            for item in findings
            for kind, keys in _SETPOINT_KEYS.items()
            for key in keys
            if period in (None, kind) and key in item.evidence
        }
        if _number(match["value"]) not in allowed:
            return f"{match.group(0)!r} is not a setpoint of the engine"
    return None


def _count_problem(sentence: str, findings: list[FindingView]) -> str | None:
    """The first night or day count, digits or "every", that the engine does not have."""

    def wrong(match: re.Match[str], ok: bool, unit: str) -> str | None:
        # The engine counts days of a high setpoint, never days of heating.
        if unit == "day" and _SETPOINT.search(sentence) is None:
            ok = False
        if ok or _names_other_topic(text, match.start()):
            return None
        return f"{match.group(0).strip()!r} is not a heating count of the engine"

    text = _HOURS.sub(lambda match: " " * len(match.group(0)), sentence)
    for match in _EVERY.finditer(text):
        before = sentence[: match.start()].rstrip()
        hours = [*_HOURS.finditer(before)] + [*_MINUTES.finditer(before)]
        if any(item.end() == len(before) for item in hours):
            continue  # an average, checked with the hours
        unit = _unit(match["unit"])
        ok = any(count == known for count, known in _counts(findings, unit))
        problem = wrong(match, ok, unit)
        if problem:
            return problem
    text = _WINDOW.sub(" ", _EVERY.sub(" ", text))
    for match in _PAIR.finditer(text):
        unit = _unit(match["unit"])
        ok = (int(match["count"]), int(match["known"])) in _counts(findings, unit)
        problem = wrong(match, ok, unit)
        if problem:
            return problem
    text = _PAIR.sub(" ", text)
    for match in _KNOWN_COUNT.finditer(text):
        unit = _unit(match["unit"] or match["es_unit"])
        number = int(match["of"] or match["known"] or match["es"])
        problem = wrong(match, number in {known for _, known in _counts(findings, unit)}, unit)
        if problem:
            return problem
    text = _KNOWN_COUNT.sub(" ", text)
    for match in _COUNT.finditer(text):
        unit = _unit(match["unit"])
        ok = int(match["count"]) in {count for count, _ in _counts(findings, unit)}
        problem = wrong(match, ok, unit)
        if problem:
            return problem
    return None


def _money_problem(sentence: str) -> str | None:
    money = _MONEY.search(sentence)
    if money is not None:
        return "heating has no cost or energy figure"
    for match in _SAVING.finditer(sentence):
        if _NEGATED.search(sentence[: match.start()]) is None:
            return "heating has no savings figure"
    return None


def _missing_figure(text: str, heating: list[FindingView], question: str) -> str | None:
    """What a question about a heating quantity asked for and ``text`` does not state."""
    named = _HEATING_WORD.search(_WATER_HEATER.sub(" ", question))
    if named is None or _QUANTITY_QUESTION.search(question) is None:
        return None
    code = (
        "high_daytime_setpoint" if _SETPOINT_QUESTION.search(question) else "overnight_heating"
    )
    said_hours: set[Decimal] = set()
    said_counts: set[tuple[int, str]] = set()
    for sentence, _about in _sentences(text):
        plain = _CLOCK.sub(" ", _CLIMATE_ID.sub("thermostat", sentence))
        for match in _HOURS.finditer(plain):
            if not _names_other_topic(plain, match.start()):
                said_hours.add(_number(match["value"]))
        for pattern in (_PAIR, _COUNT):
            said_counts |= {
                (int(match["count"]), _unit(match["unit"])) for match in pattern.finditer(plain)
            }
    for item in _named(question, heating):
        if item.code != code:
            continue
        hours, count, _known, unit = _KEYS[code]
        if _number(item.evidence[hours]) not in said_hours:
            return f"it does not state the {_number(item.evidence[hours]):f} h"
        if (int(item.evidence[count]), unit) not in said_counts:
            return f"it does not state the {item.evidence[count]} {unit}s"
    return None
