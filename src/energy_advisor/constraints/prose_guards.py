"""Pure guards for model prose: reasoning, structured output, and savings polarity."""

from __future__ import annotations

import json
import re
from decimal import ROUND_HALF_UP, Decimal
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # A runtime import is circular: agent/__init__ -> advisor -> harness -> this module.
    from energy_advisor.agent.models import EnergyReport

_EUR_PLACES = Decimal("0.01")
_SAVINGS_WORD = re.compile(
    r"\b(saved|saving|savings|save|ahorr(?:o|os|ado|ada|aron|ar|aste|asteis)?)\b",
    re.IGNORECASE,
)
_FORWARD_LOOKING_SAVINGS = re.compile(
    r"(?:"
    r"\bto save\b|"
    r"\b(?:can|could|would|will|might|may)\s+save\b|"
    r"\bhelp(?:s|ed)?\s+(?:you\s+|the home\s+)?save\b|"
    r"\bpotential savings\b|"
    r"\bpara ahorrar\b|"
    r"\bpodr[ií]as ahorrar\b|"
    r"\bpuedes ahorrar\b|"
    r"\bpodr[ií]a ahorrar\b|"
    r"\bahorro potencial\b|"
    r"\bif\b.{0,60}\b(?:shift|move|desplaz)"
    r")",
    re.IGNORECASE,
)
_REALIZED_SAVINGS = re.compile(
    r"(?:"
    r"\b(?:already\s+)?saved\b|"
    r"(?<!potential )\bsavings of\b|"
    r"\b(?:a|the)\s+savings\b|"
    r"\bin savings\b|"
    r"\bas savings\b|"
    r"\bresult(?:ed|ing) in (?:a )?savings\b|"
    r"\b(?:is|are|was|were|represents?)\s+(?:a\s+)?savings?\b|"
    r"\bahorraste\b|"
    r"\bahorró\b|"
    r"\bahorraron\b|"
    r"\bahorrad[oa]s?\b|"
    r"\b(?:un |el )?ahorro de\b|"
    r"\bahorros de\b|"
    r"\bresult[oó] en un ahorro\b|"
    r"\bes un ahorro\b(?!\s+potencial)|"
    r"\bson ahorros\b(?!\s+potencial)"
    r")",
    re.IGNORECASE,
)
_NEGATED_SAVINGS = re.compile(
    r"\b(not|never|no|nor|ni|nunca)\b.{0,24}"
    r"\b(saved|saving|savings|save|ahorr(?:o|os|ado|ada|aron|ar|aste|asteis)?)\b",
    re.IGNORECASE,
)
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_THINK_UNCLOSED = re.compile(r"<think>.*\Z", re.IGNORECASE | re.DOTALL)
_THINK_CLOSE = re.compile(r"</think>", re.IGNORECASE)
_FENCE = re.compile(r"```([A-Za-z0-9_-]*)\s*([\s\S]*?)```")
_TOOL_CALL_JSON = re.compile(
    r'\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:',
    re.DOTALL,
)
_TOOL_CALL_JSON_REVERSED = re.compile(
    r'\{\s*"arguments"\s*:\s*.*?,\s*"name"\s*:\s*"[^"]+"',
    re.DOTALL,
)
_JSON_DECODER = json.JSONDecoder()


def strip_reasoning(text: str) -> str:
    """Remove ``<think>`` blocks, including a missing opening tag."""
    cleaned = _THINK_BLOCK.sub("", text)
    cleaned = _THINK_UNCLOSED.sub("", cleaned)
    close = None
    for match in _THINK_CLOSE.finditer(cleaned):
        close = match
    if close is not None:
        cleaned = cleaned[close.end() :]
    return cleaned.strip()


def looks_like_structured_output(text: str) -> bool:
    """Return whether ``text`` is JSON, fenced JSON, or a tool-call blob."""
    stripped = text.strip()
    if not stripped:
        return False
    if _has_json_fence(stripped):
        return True
    parsed = _parse_json(stripped)
    if isinstance(parsed, (dict, list)):
        return True
    if _contains_embedded_json(stripped):
        return True
    if _TOOL_CALL_JSON.search(stripped) or _TOOL_CALL_JSON_REVERSED.search(stripped):
        return True
    return False


def sanitize_plain_prose(text: str) -> str | None:
    """Return user-safe prose, or ``None`` when the model output is unusable."""
    cleaned = strip_reasoning(text)
    if not cleaned:
        return None
    if looks_like_structured_output(cleaned):
        return None
    return cleaned


def _parse_json(text: str) -> object | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _has_json_fence(text: str) -> bool:
    for language, body in _FENCE.findall(text):
        if language.lower() == "json":
            return True
        parsed = _parse_json(body.strip())
        if isinstance(parsed, (dict, list)):
            return True
    return False


def _contains_embedded_json(text: str) -> bool:
    """Return whether ``text`` contains a JSON object or a list of objects."""
    for index, char in enumerate(text):
        if char not in "{[":
            continue
        try:
            value, _end = _JSON_DECODER.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return True
        if isinstance(value, list) and any(isinstance(item, (dict, list)) for item in value):
            return True
    return False


def format_eur_2(value: Decimal | float | int | str | None) -> str:
    """Round a euro amount half-up to two decimal places."""
    if value is None:
        return "none"
    amount = value if isinstance(value, Decimal) else Decimal(str(value))
    return str(amount.quantize(_EUR_PLACES, rounding=ROUND_HALF_UP))


def round_euro_figures_in_prose(text: str) -> str:
    """Rewrite euro amounts that leaked more than two decimal places."""

    def _replace(match: re.Match[str]) -> str:
        raw = match.group(1).replace(",", ".")
        suffix = match.group(2)
        return f"{format_eur_2(raw)} {suffix}"

    return re.sub(
        r"(\d+[.,]\d{3,})\s*(euros?|EUR|€)",
        _replace,
        text,
        flags=re.IGNORECASE,
    )


def cost_claimed_as_savings(summary: str, report: EnergyReport) -> bool:
    """Return whether prose treats a cost figure as already-realized savings."""
    if _SAVINGS_WORD.search(summary) is None and _REALIZED_SAVINGS.search(summary) is None:
        return False
    sentences = re.split(r"(?<=[.!?])\s+", summary)
    for sentence in sentences:
        if sentence_claims_realized_savings(sentence, report):
            return True
    return False


def sentence_claims_realized_savings(
    sentence: str,
    report: EnergyReport | None = None,
) -> bool:
    """Return whether one sentence claims money was already saved."""
    if _FORWARD_LOOKING_SAVINGS.search(sentence) and not _unnegated_realized_savings(sentence):
        return False
    if _unnegated_realized_savings(sentence):
        return True
    if report is None:
        return False
    if not _mentions_report_cost_figure(sentence, report):
        return False
    stripped = _NEGATED_SAVINGS.sub(" ", sentence)
    if _FORWARD_LOOKING_SAVINGS.search(stripped):
        return False
    return _SAVINGS_WORD.search(stripped) is not None


def _unnegated_realized_savings(sentence: str) -> bool:
    if _REALIZED_SAVINGS.search(sentence) is None:
        return False
    stripped = _NEGATED_SAVINGS.sub(" ", sentence)
    return _REALIZED_SAVINGS.search(stripped) is not None


def _mentions_report_cost_figure(sentence: str, report: EnergyReport) -> bool:
    figures = [format_eur_2(report.total_cost_eur)]
    for item in report.recommendations:
        if item.estimated_savings_eur is None:
            continue
        figures.append(format_eur_2(item.estimated_savings_eur))
    for pretty in figures:
        variants = {pretty, pretty.replace(".", ",")}
        for variant in variants:
            if re.search(rf"(?<![\d.,]){re.escape(variant)}(?!\d)", sentence):
                return True
    return False
