"""Hold the heating figures in a model's prose to the engine's.

A small model can read the right heating findings and still restate them wrongly
("10 hours on 6 of 7 days"). This module finds such figures. The harness then asks the
model once more with the exact engine figures, and ``ensure_heating_figures`` replaces the
heating clauses with an engine-built sentence when the reply is still wrong.

It matches words, so it cannot find every wrong claim ("most nights"). Where a sentence
is clearly about heating it leans strict: a false alarm costs one retry and an
engine-built sentence, a miss shows the user a wrong figure.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from energy_advisor.agent.deps import FindingView
from energy_advisor.engine.proposal_text import heating_sentence_text
from energy_advisor.engine.thermal import THERMAL_FINDING_CODES

_LOGGER = logging.getLogger(__name__)
# Log messages the eval counts.
HEATING_RETRIED = "advisor reply has wrong or missing heating figures"
HEATING_REPLACED = "heating figures replaced by the engine's"

# What the text is about. A summary, or an answer to a question about heating, may be
# describing the heating without naming it, so there an unattributed figure is checked too.
HeatingScope = Literal["summary", "heating_question", "other_question"]

# A longer sentence is a model repeating itself. It is not scanned: the scan takes time
# quadratic in its length.
_MAX_SENTENCE_CHARS = 2000

# --- Topics -------------------------------------------------------------------------

_HEATING_WORD = re.compile(
    r"\b(?:heating|heated|heats?|boilers?|radiators?|thermostats?|setbacks?|set-?points?|"
    r"calefacci[oó]n|calefactor(?:es)?|calent\w+|calderas?|radiador(?:es)?|termostatos?|"
    r"consignas?|reducci[oó]n nocturna)\b|\bclimate\.",
    re.IGNORECASE,
)
# The engine's baseload note names these beside a euro figure, so they put hours and counts
# on the heating topic but not money.
_HEAT_SOURCE = re.compile(r"\b(?:heat[\s-]?pumps?|heaters?|bombas? de calor)\b", re.IGNORECASE)
_HEAT_PUMP = re.compile(r"\bheat[\s-]?pumps?\b", re.IGNORECASE)
_WATER_HEATER = re.compile(
    r"\bwater[\s-]heaters?\b|\bcalentador(?:es)?\b(?: de agua\b)?|"
    r"\btermos?\b(?: el[eé]ctricos?\b)?",
    re.IGNORECASE,
)
_OTHER_TOPIC = re.compile(
    r"\b(?:grid|import\w*|export\w*|batter(?:y|ies)|evs?|car|vehicles?|charg(?:er|ers|ing|ed)|"
    r"solar|pv|sensors?|data|missing|readings?|tariffs?|prices?|cheap(?:er|est)?|expensive|"
    r"baseload|appliances?|dishwashers?|washing|washers?|dryers?|ovens?|(?-i:VE)|red|"
    r"bater[ií]as?|veh[ií]culos?|coche|cargador|carga|carg[oó]|fotovoltaic[ao]s?|"
    r"sensor(?:es)?|datos|lecturas?|faltan?|tarifas?|precios?|baratas?|caras?|lavadora|"
    r"lavavajillas|secadora|horno|electrodom[eé]sticos?)\b",
    re.IGNORECASE,
)
_BILL = re.compile(
    r"\b(?:net cost|total cost|bill|paid|coste (?:neto|total)|factura|pag(?:ado|[oó]|aste))\b",
    re.IGNORECASE,
)
_BACK_REFERENCE = re.compile(
    r"^\W*(?:(?:and|but|so|also|y|pero|adem[aá]s|tambi[eé]n)\b\W*)?"
    r"(?:that|this|these|those|it|they|which|eso|esto|ello|esa|ese|estas?|estos)\b",
    re.IGNORECASE,
)
# A clause that opens like this hangs on the one before it.
_ATTACHED = re.compile(
    r"^\W*(?:that|this|these|those|it|they|which|with|including|costing|worth|using|consuming|"
    r"importing|exporting|and|at|for|by|costs?|used|consumed|eso|esto|ello|lo que|lo cual|que|"
    r"con|costando|usando|consumiendo|por|a un|cost[oó]|consumi[oó]|gast[oó]|supuso)\b",
    re.IGNORECASE,
)
_DEPENDENT = re.compile(
    r"^\W*(?:due to|because|since|although|though|while|whereas|despite|when|if|as|during|"
    r"debido a|porque|aunque|mientras|cuando|si|como|durante|a pesar)\b",
    re.IGNORECASE,
)
_RUNNING = re.compile(
    r"\b(?:ran|runs?|running|warm|active|on for|system|unit|encendid[ao]|activ[ao]|"
    r"funcion\w+|sistema)\b",
    re.IGNORECASE,
)
# Advice gives figures of its own ("lower it by 1 °C"). A clause that also reports what
# happened is not advice.
_ADVICE = re.compile(
    r"\b(?:should|could|can|may|might|would|consider\w*|try|recommend\w*|suggest\w*|lower|"
    r"lowering|reduc(?:e|ing)|rais(?:e|ing)|turn(?:ing)?|"
    r"set(?:ting)?(?=\s+(?:the|your|it|a)\b)|drop(?:ping)?|keep(?:ing)?|"
    r"by(?=\s+(?:(?:about|around)\s+)?\d)|less|fewer|podr\w+|puedes?|deber\w+|considera\w*|valora|prueba|recom\w+|baj(?:a|e|ar|"
    r"ando)|reduc(?:ir|iendo|zca)|sub(?:e|ir|iendo)|pon(?:er|ga)?|ajust\w+|programa\w*|menos)\b",
    re.IGNORECASE,
)
_REPORTED = re.compile(
    r"\b(?:(?:is|are) (?:currently )?(?:running|set|on|programmed|at)|runs|funcionan?|"
    r"(?:heating|thermostats?|system) running|"
    r"est[aá]n? (?:funcionando|(?:encendid|programad|ajustad|puest)[ao]s?)|"
    r"ran|was|were|had|has|have|been|did|heated|used|lasted|stayed|kept|occurred|"
    r"funcion[oó]|estuvo|fue|fueron|calent[oó]|utiliz[oó]|mantuvo|tuvo|hubo|ha|han)\b",
    re.IGNORECASE,
)

# --- Night or day -------------------------------------------------------------------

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
_HIGH = re.compile(r"\b(?:high|above|alt[ao]s?)\b", re.IGNORECASE)
_SETPOINT_NOUN = re.compile(r"\b(?:set-?points?|consignas?)\b", re.IGNORECASE)

# --- Sentences and clauses ----------------------------------------------------------

_SEPARATOR = re.compile(
    r"((?<=[.!?])(?<!\bapprox\.)(?<!\baprox\.)(?<!\be\.g\.)(?<!\bp\.ej\.)(?<!\bvs\.)\s+|\s*\n+)",
    re.IGNORECASE,
)
_LIST_ITEM = re.compile(r"^\s*(?:[-–*•]|\d+[.)])\s*")
_CLAUSE_BREAK = re.compile(
    r"[;:,]\s|\s(?:and|but|while|whereas|so|because|although|though|despite|"
    r"y|pero|mientras|porque|aunque)\s|\s[-–]\s|[—()]",
    re.IGNORECASE,
)
_LEADING_AND = re.compile(r"^(?:and|but|so|y|pero)\s+", re.IGNORECASE)
# A clause kept from a replaced sentence needs a verb, or it is a fragment.
_VERB = re.compile(
    r"\b(?:is|are|was|were|has|have|had|can|could|should|will|would|may|might|costs?|paid|"
    r"imported|exported|charged|used|consumed|generated|produced|saves?|shift|move|charge|run|"
    r"es|son|fue|fueron|est[aá]n?|hay|hubo|ha|han|tiene|puedes?|deber[ií]as?|cost[oó]|cuesta|"
    r"pag[oó]|pagaste|import[oó]|importaste|export[oó]|exportaste|carg[oó]|cargaste|carga|"
    r"consumi[oó]|gener[oó]|produjo|conviene|mueve)\b",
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

# --- Figures ------------------------------------------------------------------------

_UNITS = r"(?P<unit>nights?|noches?|days?|d[ií]as?)\b"
_FIGURE = r"(?<![\d.,])(?P<value>\d+(?:[.,]\d+)?)"
# "between 8 and 10 hours", "8-10 hours": the engine gives no range.
_RANGE = re.compile(
    r"(?<![\d.,])\d+(?:[.,]\d+)?\s*(?:[-–]|\b(?:to|and|or|a|y|o)\b)\s*\d+(?:[.,]\d+)?\s*"
    r"(?:h|hrs?|hours?|horas?)\b",
    re.IGNORECASE,
)
_HOURS = re.compile(_FIGURE + r"[\s-]*(?:h|hrs?|hours?|horas?)\b", re.IGNORECASE)
_MINUTES = re.compile(_FIGURE + r"[\s-]*(?:min|mins|minutes?|minutos?)\b", re.IGNORECASE)
_TEMPERATURE = re.compile(
    _FIGURE + r"\s*(?:[°º]\s*[CF]?(?!\w)|℃|C\b|(?i:degrees?|grados?)\b)"
)
_AVERAGE = re.compile(
    r"\s*(?:(?:on average\s+|de media\s+)?(?:per|a|each|every|por|cada|al)\s+" + _UNITS
    + r"|(?P<nightly>nightly)\b|(?P<daily>daily|diari[oa]s?)\b)",
    re.IGNORECASE,
)
_PAIR = re.compile(
    r"(?<![\d.,])(?P<count>\d+)\s*(?:out of|of|de|/)\s*(?:(?:a total of|un total de|the|las|los)"
    r"\s+)?(?P<known>\d+)\s+(?:known\s+|complete\s+|full\s+)?" + _UNITS,
    re.IGNORECASE,
)
_REVERSED_PAIR = re.compile(
    r"(?<![\d.,])(?P<count>\d+)\s+" + _UNITS + r"\s*(?:out of|of|de)\s*(?:(?:a total of|"
    r"un total de|the|las|los)\s+)?(?P<known>\d+)\b(?![.,]\d|[\s-]*(?:known\s+)?"
    r"(?:h|hrs?|hours?|horas?|nights?|noches?|days?|d[ií]as?)\b)",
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
    r"\b7-day\b|\(\s*(?:the\s+)?7\s+(?:days|d[ií]as)\s*\)|"
    r"\btotal(?:s|es)(?:\s+\w+){0,3}\s+(?:for|over|de)\s+7\s+(?:days|d[ií]as)\b|"
    r"\b(?:(?:last|past|previous|covers?|covering|cubre|[uú]ltimos?|these|estos|period of|"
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
_BARE_AMOUNT = re.compile(
    r"\W*(?:(?:about|around|roughly|approximately|unos|aproximadamente)\s+)?€?\s*\d+(?:[.,]\d+)?"
    r"\s*(?:€|eur|euros?|kwh)?(?:\s+(?:in total|total|en total))?\W*",
    re.IGNORECASE,
)
_NOT_FROM = re.compile(
    r"\bnot\s+(?:from|due to|caused by|related to|because of)\b|"
    r"\bno\s+(?:viene|se debe|es (?:de|por)|procede)\b",
    re.IGNORECASE,
)
_SAVING = re.compile(r"\b(?:sav(?:e|es|ed|ing|ings)|ahorr\w*)\b", re.IGNORECASE)
_NEGATED = re.compile(
    r"\b(?:no|not|never|cannot|without|nunca|tampoco|sin)\b|n['’]t\b", re.IGNORECASE
)

# --- Normalizing --------------------------------------------------------------------

_CLIMATE_ID = re.compile(r"climate\.[a-z0-9_]+", re.IGNORECASE)
_TOKEN = re.compile(r"thermostat@([a-z]+)")
_UNKNOWN_TOKEN = "unknown"
# "Based on the data, it ran 30 hours": naming the source does not make data the topic.
_SOURCE = re.compile(
    r"\b(?:based on|according to|from|seg[uú]n|de acuerdo con|bas[aá]ndo(?:me|nos|se) en)\s+"
    r"(?:the|this|los|el|la|las|estos)\s+(?:\w+\s+)?(?:data|readings?|datos|lecturas?)\b",
    re.IGNORECASE,
)
_CLOCK = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b|\b\d{1,2}:\d{2}(?:\s*h\b)?")
_EMPHASIS = re.compile(r"[*`]+|_+(?=\d)|(?<=\d)_+")
_HOURS_AND_MINUTES = re.compile(r"\b(\d+)\s?h\s?(\d{2})(?:\s?min\w*)?\b", re.IGNORECASE)
_HALF = re.compile(
    r"\b(\d+)(?:\s+and\s+a\s+half\s+hours?|\s+horas?\s+y\s+media)\b", re.IGNORECASE
)


def _number_words() -> dict[str, int]:
    small = (
        "one una",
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
        "sixteen dieciséis dieciseis",
        "seventeen diecisiete",
        "eighteen dieciocho",
        "nineteen diecinueve",
        "twenty veinte",
    )
    words = {word: n for n, names in enumerate(small, 1) for word in names.split()}
    units = [names.split() for names in small[:9]]
    for tens, (english, spanish) in {
        20: ("twenty", ""),
        30: ("thirty", "treinta"),
        40: ("forty", "cuarenta"),
        50: ("fifty", "cincuenta"),
        60: ("sixty", "sesenta"),
    }.items():
        words[english] = tens
        if spanish:
            words[spanish] = tens
        for unit, (en_unit, es_unit) in enumerate(units, 1):
            words[f"{english}-{en_unit}"] = words[f"{english} {en_unit}"] = tens + unit
            if spanish:
                words[f"{spanish} y {es_unit}"] = tens + unit
            else:
                words[f"veinti{es_unit}"] = tens + unit
    return words | {"veintidós": 22, "veintitrés": 23, "veintiséis": 26}


_NUMBER_WORDS = _number_words()
# Only beside a unit: "once" is also an English word, and "una noche" is rarely a count.
_NUMBER_WORD = re.compile(
    r"\b(?:(?P<any>"
    + "|".join(sorted((w for w, n in _NUMBER_WORDS.items() if n > 1), key=len, reverse=True))
    + r")(?=\s+(?:(?:of|out of|de)\b|(?:[a-záéíóú]+\s+)?"
    r"(?:hours?|horas?|nights?|noches?|days?|d[ií]as?)\b|and a half\b))|"
    r"(?P<one>one|una)(?=\s+(?:hours?|horas?)\b))",
    re.IGNORECASE,
)

# --- Questions ----------------------------------------------------------------------

_QUANTITY_QUESTION = re.compile(
    r"\bhow (?:long|much time|many (?:hours|nights|days))\b|"
    r"\bcu[aá]nt[ao]s (?:horas|noches|d[ií]as)\b|\bcu[aá]nto tiempo\b",
    re.IGNORECASE,
)
# Advice, warm-up times and single dates: the engine only has totals for the week.
_NOT_THE_WEEK = re.compile(
    r"\b(?:should|takes?|will|would|need|last night|tonight|yesterday|today|tomorrow|this "
    r"morning|deber\w+|tard\w+|conviene|hace falta|necesit\w+|anoche|ayer|hoy|ma[ñn]ana)\b|"
    r"\b20\d{2}-\d{2}-\d{2}\b|\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b|"
    r"\b(?:lunes|martes|mi[eé]rcoles|jueves|viernes|s[aá]bado|domingo)\b",
    re.IGNORECASE,
)

# The evidence keys of each finding: hours, count, known count, and the unit counted.
_KEYS = {
    "overnight_heating": ("heating_hours", "heating_nights", "known_nights", "night"),
    "high_daytime_setpoint": ("high_hours", "high_days", "known_days", "day"),
}


@dataclass(frozen=True)
class _Sentence:
    raw: str
    plain: str  # normalized: ids as tokens, figures as digits
    about_heating: bool
    # The one thermostat the sentence before named, for "It ran 10 h".
    carried: str | None


def heating_findings(findings: Iterable[FindingView]) -> list[FindingView]:
    """Only the heating findings."""
    return [finding for finding in findings if finding.code in THERMAL_FINDING_CODES]


def heating_scope(question: str) -> HeatingScope:
    """How strictly to read an answer to ``question``."""
    plain = _WATER_HEATER.sub(" ", question)
    about = _HEATING_WORD.search(plain) or _HEAT_SOURCE.search(plain)
    return "heating_question" if about else "other_question"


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
    text = _collapsed(text)
    return _wrong_figure(text, heating, scope) or _missing_figure(text, heating, question)


def ensure_heating_figures(
    text: str,
    findings: Iterable[FindingView],
    *,
    language: Literal["en", "es"],
    scope: HeatingScope,
    question: str = "",
) -> str:
    """``text`` with no recognized heating figure that differs from the engine's.

    When one does, the engine's sentence replaces everything said about heating. Clauses
    about something else are kept. A summary always ends up with the engine's sentence.
    """
    heating = heating_findings(findings)
    if not heating:
        return text
    engine_sentence = heating_sentence(heating, language)
    text = _collapsed(text)
    if _wrong_figure(text, heating, scope) is None:
        if _missing_figure(text, heating, question) is not None:
            _LOGGER.info(HEATING_REPLACED)
            return _joined(_without_denials(text, heating), engine_sentence)
        if scope != "summary" or engine_sentence in text:
            return text
        return _joined(text, engine_sentence)

    _LOGGER.info(HEATING_REPLACED)
    kept: list[str] = []
    placed = False
    for sentence, separator in _sentences(text, heating):
        if not sentence.about_heating and not _sentence_problem(sentence, heating, scope):
            kept.append(sentence.raw + separator)
            continue
        before, after = _other_clauses(sentence.raw, heating, scope)
        parts = [before, "" if placed else engine_sentence, after]
        placed = True
        replacement = " ".join(part for part in parts if part)
        if replacement:
            kept.append(replacement + separator)
    return "".join(kept).strip()


def heating_correction(problem: str, engine_sentence: str) -> str:
    """The one corrective prompt, with the exact figures to use."""
    return (
        f"Your previous reply does not match the engine's heating figures: {problem}. "
        "Write the whole reply again in plain prose. Use exactly these heating figures and "
        f"no others: {engine_sentence} Keep heating in its own sentence, without any cost, "
        "kilowatt-hours or savings."
    )


def _collapsed(text: str) -> str:
    """Runs of blanks as one, so no pattern has to walk a long one."""
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]{2,}", " ", text))


def _joined(text: str, sentence: str) -> str:
    stripped = text.rstrip()
    if stripped and stripped[-1] not in ".!?":
        stripped += "."
    return f"{stripped} {sentence}".strip()


def _token(index: int) -> str:
    """A thermostat's stand-in while scanning. It has no digits to mistake for a figure."""
    return "thermostat@" + "".join(chr(ord("a") + int(digit)) for digit in str(index))


def _entity_ids(heating: Sequence[FindingView]) -> list[str]:
    return sorted({str(item.evidence["entity_id"]).lower() for item in heating})


def _plain(sentence: str, heating: Sequence[FindingView]) -> str:
    tokens = {entity_id: _token(n) for n, entity_id in enumerate(_entity_ids(heating))}

    def token(match: re.Match[str]) -> str:
        entity_id = match.group(0).rstrip("_").lower()
        return tokens.get(entity_id, f"thermostat@{_UNKNOWN_TOKEN}")

    def digits(match: re.Match[str]) -> str:
        return str(_NUMBER_WORDS[(match["any"] or match["one"]).lower()])

    def decimal_hours(match: re.Match[str]) -> str:
        hours = int(match.group(1)) + Decimal(match.group(2)) / 60
        return f"{round(hours, 2).normalize():f} h"

    plain = _WATER_HEATER.sub("appliance", _CLIMATE_ID.sub(token, sentence))
    plain = _SOURCE.sub(" ", _CLOCK.sub(" ", _EMPHASIS.sub("", plain)))
    plain = _NUMBER_WORD.sub(digits, plain)
    plain = _HOURS_AND_MINUTES.sub(decimal_hours, plain)
    return _HALF.sub(r"\1.5 hours", plain)


def _sentences(text: str, heating: Sequence[FindingView]) -> Iterator[tuple[_Sentence, str]]:
    """Each sentence with the separator after it.

    A sentence is about heating when it names it. After such a sentence, so is one that
    points back at it, one that gives hours or nights of nothing else, and an item of the
    list it opens.
    """
    previous = in_list = False
    carried: str | None = None
    pieces = _SEPARATOR.split(text)
    for index in range(0, len(pieces), 2):
        raw = pieces[index]
        separator = pieces[index + 1] if index + 1 < len(pieces) else ""
        if not raw.strip():
            continue
        if len(raw) > _MAX_SENTENCE_CHARS:
            previous = _HEATING_WORD.search(raw) is not None
            yield _Sentence(raw, "", previous, None), separator
            continue
        plain = _plain(raw, heating)
        named = _HEATING_WORD.search(_HEAT_PUMP.sub(" ", plain)) is not None or (
            _HEAT_SOURCE.search(plain) is not None and _MONEY.search(plain) is None
        )
        item = in_list and _LIST_ITEM.match(raw) is not None
        follows = previous and (
            _BACK_REFERENCE.search(plain) is not None
            or (
                _OTHER_TOPIC.search(plain) is None
                and any(p.search(plain) for p in (_HOURS, _MINUTES, _PAIR))
            )
        )
        about = named or item or follows
        ids = set(_TOKEN.findall(plain))
        yield _Sentence(raw, plain, about, None if ids else carried), separator
        if ids or not about:
            carried = ids.pop() if len(ids) == 1 else None
        in_list = (named and raw.rstrip().endswith(":")) or item
        previous = about


def _wrong_figure(text: str, heating: list[FindingView], scope: HeatingScope) -> str | None:
    for sentence, _separator in _sentences(text, heating):
        problem = _sentence_problem(sentence, heating, scope)
        if problem:
            return problem
    return None


def _sentence_problem(
    sentence: _Sentence, heating: list[FindingView], scope: HeatingScope
) -> str | None:
    about = sentence.about_heating
    if not about and scope == "other_question":
        return None
    if len(sentence.raw) > _MAX_SENTENCE_CHARS:
        return "one sentence is too long"
    scan = _Scan(sentence, heating, advice_allowed=scope != "summary")
    problem = scan.duration_problem() or scan.temperature_problem()
    if problem is None and (about or scope == "heating_question" or scan.may_be_running()):
        problem = scan.count_problem() or scan.mixed_problem()
    if problem is None and scope != "other_question":
        gas = _GAS.search(sentence.plain)
        if gas is not None:
            return f"{gas.group(0)!r} is a gas figure, and there is none"
    if problem is None and about:
        problem = scan.money_problem(whole_sentence=scope != "other_question")
    return problem


def _number(raw: object) -> Decimal:
    return Decimal(str(raw).replace(",", "."))


def _unit(raw: str) -> str:
    return "night" if raw.lower().startswith("n") else "day"


def _counts(findings: Iterable[FindingView], unit: str) -> set[tuple[int, int]]:
    return {
        (int(item.evidence[count]), int(item.evidence[known]))
        for item in findings
        for _hours, count, known, counted in [_KEYS[item.code]]
        if counted == unit
    }


def _is_night_setpoint(key: str) -> bool:
    return "night" in key or "23_07" in key


class _Scan:
    """The figures of one normalized sentence, checked against the findings."""

    def __init__(
        self, sentence: _Sentence, heating: list[FindingView], *, advice_allowed: bool
    ) -> None:
        self.text = sentence.plain
        self.heating = heating
        self.carried = sentence.carried
        self.advice_allowed = advice_allowed
        self.clauses: list[tuple[int, int]] = []
        start = 0
        for match in _CLAUSE_BREAK.finditer(self.text):
            self.clauses.append((start, match.start()))
            start = match.end()
        self.clauses.append((start, len(self.text)))
        self.by_token = {
            _token(n).split("@")[1]: entity_id
            for n, entity_id in enumerate(_entity_ids(heating))
        }

    def may_be_running(self) -> bool:
        """Whether a sentence that does not name heating may still describe it."""
        return any(p.search(self.text) for p in (_RUNNING, _HOURS, _PAIR, _REVERSED_PAIR))

    def _clause_index(self, position: int) -> int:
        for index, (_start, end) in enumerate(self.clauses):
            if position < end or index == len(self.clauses) - 1:
                return index
        return 0

    def _clause(self, position: int) -> str:
        start, end = self.clauses[self._clause_index(position)]
        return self.text[start:end]

    def _advises(self, clause: str) -> bool:
        return (
            self.advice_allowed
            and _ADVICE.search(clause) is not None
            and _REPORTED.search(clause) is None
        )

    def _exempt(self, position: int) -> bool:
        """Whether the figure at ``position`` is about something else, or is advice.

        A clause that is only a quantity takes its topic from the clause before it.
        """
        index = self._clause_index(position)
        clause = self._clause(position)
        while _BARE_CLAUSE.fullmatch(clause) and index > 0:
            index -= 1
            start, end = self.clauses[index]
            clause = self.text[start:end] if self.text[start:end].strip() else clause
        if self._advises(clause):
            return True
        heats = _HEATING_WORD.search(clause) or _HEAT_SOURCE.search(clause)
        return heats is None and _OTHER_TOPIC.search(clause) is not None

    def _findings_at(self, position: int) -> list[FindingView]:
        """The findings of the thermostat the figure at ``position`` belongs to.

        That is the one its clause names, else the last one named before it. All of them
        when none is named.
        """
        named = _TOKEN.findall(self._clause(position))
        if not named:
            named = _TOKEN.findall(self.text[:position])[-1:]
        if not named:
            named = _TOKEN.findall(self.text)
        if not named and self.carried is not None:
            named = [self.carried]
        if not named:
            return self.heating
        ids = {self.by_token.get(token) for token in named}
        return [item for item in self.heating if str(item.evidence["entity_id"]).lower() in ids]

    def _period(self, position: int) -> str | None:
        """``"night"`` or ``"day"`` for the figure at ``position``, when the text says so."""
        # Only a day count the engine has makes this the day figure. A wrong one is
        # reported as a wrong count, not blamed on the hours beside it.
        day_counts = {count for count, _known in _counts(self._findings_at(position), "day")}
        for part in (self._clause(position), self.text):
            part = _WINDOW.sub(" ", part)
            night = _NIGHT.search(part) is not None
            day = (
                _DAYTIME.search(part) is not None
                or (not night and bool(_SETPOINT_NOUN.search(part) and _HIGH.search(part)))
                or any(
                    _unit(match["unit"]) == "day" and int(match["count"]) in day_counts
                    for pattern in (_PAIR, _COUNT)
                    for match in pattern.finditer(part)
                )
            )
            if night != day:
                return "night" if night else "day"
        return None

    def duration_problem(self) -> str | None:
        for match in _RANGE.finditer(self.text):
            if not self._exempt(match.start()):
                return f"{match.group(0)!r} is a range, and the engine has exact hours"
        for pattern, per_hour in ((_HOURS, 1), (_MINUTES, 60)):
            for match in pattern.finditer(self.text):
                if self._exempt(match.start()):
                    continue
                value = _number(match["value"])
                findings = self._findings_at(match.start())
                average = _AVERAGE.match(self.text, match.end())
                if average is not None:
                    unit = "day" if average["daily"] else _unit(average["unit"] or "night")
                    # The engine has daily hours of a high setpoint, not of heating.
                    named = unit == "night" or _SETPOINT.search(self.text) is not None
                    if not named or not _is_average(value / per_hour, unit, findings):
                        return f"{match.group(0)!r} per {unit} is wrong"
                    continue
                period = self._period(match.start())
                allowed = {
                    _number(item.evidence[hours]) * per_hour
                    for item in findings
                    for hours, _count, _known, counted in [_KEYS[item.code]]
                    if period in (None, counted)
                    and (counted == "night" or _SETPOINT.search(self.text) is not None)
                }
                if value not in allowed:
                    return f"{match.group(0)!r} is not a heating figure of the engine"
        return None

    def temperature_problem(self) -> str | None:
        for match in _TEMPERATURE.finditer(self.text):
            if self.advice_allowed and self._exempt(match.start()):
                continue
            period = self._period(match.start())
            allowed = {
                _number(value)
                for item in self._findings_at(match.start())
                for key, value in item.evidence.items()
                if key.endswith("_c")
                and (period is None or _is_night_setpoint(key) == (period == "night"))
            }
            if _number(match["value"]) not in allowed:
                return f"{match.group(0)!r} is not a setpoint of the engine"
        return None

    def count_problem(self) -> str | None:
        """The first night or day count, digits or "every", that the engine does not have."""
        # Every step blanks what it has read and keeps the positions of the rest.
        text = _HOURS.sub(_blank, self.text)
        for match in _EVERY.finditer(text):
            before = self.text[: match.start()].rstrip()
            if re.search(r"\d[\s-]*(?:h|hrs?|hours?|horas?|min\w*)$", before, re.IGNORECASE):
                continue  # an average, checked with the hours
            start = self.clauses[self._clause_index(match.start())][0]
            if _NEGATED.search(self.text[start : match.start()]):
                continue  # "did not run every night"
            unit = _unit(match["unit"])
            full = {count for count, known in self._counts_at(match, unit) if count == known}
            if self._wrong_count(match, bool(full), unit):
                return _not_a_count(match)
        text = _WINDOW.sub(_blank, _EVERY.sub(_blank, text))
        for pattern in (_PAIR, _REVERSED_PAIR):
            for match in pattern.finditer(text):
                unit = _unit(match["unit"])
                stated = (int(match["count"]), int(match["known"]))
                if self._wrong_count(match, stated in self._counts_at(match, unit), unit):
                    return _not_a_count(match)
            text = pattern.sub(_blank, text)
        for match in _KNOWN_COUNT.finditer(text):
            unit = _unit(match["unit"] or match["es_unit"])
            number = int(match["of"] or match["known"] or match["es"])
            ok = number in {known for _count, known in self._counts_at(match, unit)}
            if self._wrong_count(match, ok, unit):
                return _not_a_count(match)
        text = _KNOWN_COUNT.sub(_blank, text)
        for match in _COUNT.finditer(text):
            unit = _unit(match["unit"])
            ok = int(match["count"]) in {count for count, _ in self._counts_at(match, unit)}
            if self._wrong_count(match, ok, unit):
                return _not_a_count(match)
        return None

    def _counts_at(self, match: re.Match[str], unit: str) -> set[tuple[int, int]]:
        return _counts(self._findings_at(match.start()), unit)

    def _wrong_count(self, match: re.Match[str], ok: bool, unit: str) -> bool:
        # The engine counts days of a high setpoint, never days of heating.
        if unit == "day" and _SETPOINT.search(self.text) is None:
            ok = False
        return not ok and not self._exempt(match.start())

    def mixed_problem(self) -> str | None:
        """Hours of one thermostat beside the count of another, each right on its own."""
        for start, end in self.clauses:
            clause = self.text[start:end]
            pairs = {
                (int(m["count"]), int(m["known"]))
                for m in _PAIR.finditer(clause)
                if _unit(m["unit"]) == "night"
            }
            hours = {
                _number(m["value"])
                for m in _HOURS.finditer(clause)
                if _AVERAGE.match(clause, m.end()) is None
            }
            if not pairs or not hours or self._exempt(start):
                continue
            if not any(
                pairs <= _counts([item], "night") and hours <= {_number(item.evidence[key])}
                for item in self._findings_at(start)
                for key, _count, _known, unit in [_KEYS[item.code]]
                if unit == "night"
            ):
                return f"{clause.strip()!r} mixes figures"
        return None

    def money_problem(self, *, whole_sentence: bool) -> str | None:
        """A cost, energy or savings figure given to heating, which has none.

        Without ``whole_sentence`` only the clause with the amount counts, and a saving
        needs an amount: "lower the heating to save money" is fair advice.
        """
        if whole_sentence:
            if _MONEY.search(self.text):
                return "heating has no cost or energy figure"
            for match in _SAVING.finditer(self.text):
                # "Lowering it could save energy" is advice. It has no amount: checked above.
                if _NEGATED.search(self.text[: match.start()]) is None and not self._advises(
                    self._clause(match.start())
                ):
                    return "heating has no savings figure"
            return None
        after_heating = False
        for start, end in self.clauses:
            clause = self.text[start:end]
            heats = _HEATING_WORD.search(_HEAT_PUMP.sub(" ", clause)) is not None
            attached = after_heating and (
                _ATTACHED.search(clause) is not None or bool(_BARE_AMOUNT.fullmatch(clause))
            )
            denied = _NOT_FROM.search(clause) is not None
            if _MONEY.search(clause) and (heats or attached) and not denied:
                return "heating has no cost or energy figure"
            after_heating = heats or attached
        return None


def _blank(match: re.Match[str]) -> str:
    return " " * len(match.group(0))


def _not_a_count(match: re.Match[str]) -> str:
    return f"{match.group(0).strip()!r} is not a heating count of the engine"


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


def _other_clauses(
    sentence: str, heating: list[FindingView], scope: HeatingScope
) -> tuple[str, str]:
    """What ``sentence`` says about something else, before and after its heating clauses.

    Only clauses that can stand as a sentence of their own. "" when there are none. A
    summary loses their amounts, which nothing here can check: its caller puts the engine's
    net cost back.
    """
    if len(sentence) > _MAX_SENTENCE_CHARS:
        return "", ""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _CLAUSE_BREAK.finditer(sentence):
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(sentence)))

    def kind(span: tuple[int, int]) -> str:
        clause = _plain(sentence[span[0] : span[1]], heating)
        if _HEATING_WORD.search(clause) or _HEAT_SOURCE.search(clause):
            return "heating"
        if _OTHER_TOPIC.search(clause) or _BILL.search(clause) or _MONEY.search(clause):
            return "other"
        figures = (_HOURS, _MINUTES, _TEMPERATURE, _PAIR, _GAS)
        return "heating" if any(p.search(clause) for p in figures) else "neutral"

    def lists_more(index: int) -> bool:
        """Whether a heating clause only ends a list: "the EV charger and the heating"."""
        clause = _plain(sentence[slice(*spans[index])], heating)
        return _VERB.search(clause) is None and re.search(r"\d", clause) is None

    kinds = [kind(span) for span in spans]
    if "heating" not in kinds:
        return "", ""
    first = kinds.index("heating")
    last = len(kinds) - 1 - kinds[::-1].index("heating")
    before = [n for n in range(first) if kinds[n] == "other" and not lists_more(first)]
    after = [n for n in range(last + 1, len(kinds)) if kinds[n] == "other"]

    def standing(text: str) -> str:
        text = _LEADING_AND.sub("", _LIST_ITEM.sub("", text).strip(" ,;:"))
        main = re.split(r"[,;:]\s", text, maxsplit=1)[0]
        if len(text.split()) < 3 or _VERB.search(main) is None:
            return ""
        if _DEPENDENT.search(text) or _ATTACHED.search(text):
            return ""
        if scope == "summary" and _MONEY.search(text):
            return ""
        if text.count("(") != text.count(")") or text.count("*") % 2:
            return ""
        text = text[0].upper() + text[1:] + ("" if text[-1] in ".!?" else ".")
        # The rest must pass on its own.
        return text if _wrong_figure(text, heating, scope) is None else ""

    return (
        standing(sentence[: spans[before[-1]][1]]) if before else "",
        standing(sentence[spans[after[0]][0] :]) if after else "",
    )


def _without_denials(text: str, heating: list[FindingView]) -> str:
    """``text`` without sentences that say the heating figure is not available."""
    return "".join(
        sentence.raw + separator
        for sentence, separator in _sentences(text, heating)
        if not (
            sentence.about_heating
            and _NEGATED.search(sentence.raw)
            and not re.search(r"\d", _WINDOW.sub(" ", sentence.plain))
        )
    )


def _missing_figure(text: str, heating: list[FindingView], question: str) -> str | None:
    """What a question about a heating quantity asked for and ``text`` does not state."""
    asked = _plain(question, heating)
    if (
        _HEATING_WORD.search(_HEAT_PUMP.sub(" ", asked)) is None
        or _QUANTITY_QUESTION.search(asked) is None
        or _NOT_THE_WEEK.search(question) is not None
    ):
        return None
    code = "high_daytime_setpoint" if _SETPOINT_NOUN.search(asked) else "overnight_heating"
    said_hours: set[Decimal] = set()
    said_counts: set[tuple[int, str]] = set()
    for sentence, _separator in _sentences(text, heating):
        scan = _Scan(sentence, heating, advice_allowed=True)
        for match in _HOURS.finditer(sentence.plain):
            if not scan._exempt(match.start()):
                said_hours.add(_number(match["value"]))
        for pattern in (_PAIR, _COUNT):
            said_counts |= {
                (int(match["count"]), _unit(match["unit"]))
                for match in pattern.finditer(sentence.plain)
            }
    # An id without a finding asks for nothing the engine has.
    asked_scan = _Scan(_Sentence(question, asked, True, None), heating, advice_allowed=True)
    for item in asked_scan._findings_at(0):
        if item.code != code:
            continue
        hours, count, _known, unit = _KEYS[code]
        if _number(item.evidence[hours]) not in said_hours:
            return f"it does not state the {item.evidence[hours]:g} h"
        if (int(item.evidence[count]), unit) not in said_counts:
            return f"it does not state the {item.evidence[count]} {unit}s"
    return None
