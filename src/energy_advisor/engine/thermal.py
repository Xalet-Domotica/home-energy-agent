"""Deterministic heating runtime and the two climate detectors. No I/O, no model calls.

The window is the last ``WINDOW_DAYS`` complete local days before ``now``: local
midnight to local midnight, in the zone of ``now``. Day is 07:00–23:00, so there
are seven days. Night is 23:00–07:00 and belongs to **the date on which it
starts**. A night counts only when both ends are inside the window, so seven
days hold six nights.

All durations are elapsed time. Aware values compare in UTC, so a daylight-saving
night lasts 7 or 9 hours. Naive values are taken as a plain wall clock. ``now``
and the history must both be naive or both be aware.

A transition holds until the next one, the last one until the window end. Time
before the first transition, or before ``ClimateHistory.truncated_before``, is
unknown, as is any time in an ``unknown`` or ``unavailable`` state. A day or
night counts only when at least 80% of it is known, separately for:

* runtime: needs ``hvac_action``. ``heating`` and ``preheating`` are runtime
  (preheating is the system already burning energy ahead of a schedule). The
  mode is never used to guess runtime.
* setpoint: needs the mode, and in ``heat`` a plausible Celsius setpoint.
  Values outside ``MIN_PLAUSIBLE_SETPOINT_C``–``MAX_PLAUSIBLE_SETPOINT_C``
  (which covers Fahrenheit devices) are unknown, never converted.

Median setpoints are time-weighted over ``heat`` mode and rounded to 0.5 °C.
Runtime hours carry no kWh or euro figure.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import ROUND_HALF_UP, Decimal

from pydantic import BaseModel, ConfigDict

from energy_advisor.engine.detectors import Finding
from energy_advisor.ha_client import ClimateHistory, ClimateTransition, hour_key

THERMAL_FINDING_CODES = frozenset({"overnight_heating", "high_daytime_setpoint"})
WINDOW_DAYS = 7
DAY_START = time(7)
NIGHT_START = time(23)
MIN_KNOWN_PERCENT = 80
OVERNIGHT_MIN_HEATING = timedelta(minutes=90)
OVERNIGHT_MIN_NIGHTS = 3
HIGH_SETPOINT_C = Decimal("21.5")
HIGH_SETPOINT_MIN_DURATION = timedelta(hours=2)
HIGH_SETPOINT_MIN_DAYS = 3
MIN_PLAUSIBLE_SETPOINT_C = Decimal("5")
MAX_PLAUSIBLE_SETPOINT_C = Decimal("35")

_HEATING_ACTIONS = frozenset({"heating", "preheating"})
_NO_READING = frozenset({"unavailable", "unknown"})
_ZERO = timedelta()


class ClimateFeatures(BaseModel):
    """Compact summary of one climate entity over the window.

    Heating hours and ``*_covered`` counts use only periods with enough
    ``hvac_action`` history. Medians use only periods with enough setpoint
    history and are ``None`` when there is no ``heat`` time in them.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    entity_id: str
    days_covered: int
    nights_covered: int
    day_heating_hours: float
    night_heating_hours: float
    median_day_setpoint_c: float | None = None
    median_night_setpoint_c: float | None = None


@dataclass(frozen=True, slots=True)
class _Period:
    """What one day or night of one entity holds."""

    action_covered: bool
    setpoint_covered: bool
    heating: timedelta
    heat_setpoints: tuple[tuple[Decimal, timedelta], ...]  # setpoint and time in ``heat``

    @property
    def high_setpoint(self) -> timedelta:
        return sum(
            (length for value, length in self.heat_setpoints if value >= HIGH_SETPOINT_C), _ZERO
        )


def climate_window(now: datetime) -> tuple[datetime, datetime]:
    """Return ``[start, end)`` of the last complete local days, to read history for."""
    today = now.date()
    return (
        datetime.combine(today - timedelta(days=WINDOW_DAYS), time(), now.tzinfo),
        datetime.combine(today, time(), now.tzinfo),
    )


def detect_thermal_findings(
    histories: Mapping[str, ClimateHistory], now: datetime
) -> list[Finding]:
    """Return ``overnight_heating`` then ``high_daytime_setpoint``, each by entity id."""
    periods = {entity_id: _periods(histories[entity_id], now) for entity_id in sorted(histories)}
    findings = [_overnight_heating(entity_id, *found) for entity_id, found in periods.items()]
    findings += [_high_daytime_setpoint(entity_id, *found) for entity_id, found in periods.items()]
    return [finding for finding in findings if finding is not None]


def summarize_climate(
    histories: Mapping[str, ClimateHistory], now: datetime
) -> list[ClimateFeatures]:
    """Return one summary per entity in ``histories``, ordered by entity id."""
    summaries: list[ClimateFeatures] = []
    for entity_id in sorted(histories):
        days, nights = _periods(histories[entity_id], now)
        covered_days = [day for day in days if day.action_covered]
        covered_nights = [night for night in nights if night.action_covered]
        summaries.append(
            ClimateFeatures(
                entity_id=entity_id,
                days_covered=len(covered_days),
                nights_covered=len(covered_nights),
                day_heating_hours=_hours(day.heating for day in covered_days),
                night_heating_hours=_hours(night.heating for night in covered_nights),
                median_day_setpoint_c=_median_setpoint(d for d in days if d.setpoint_covered),
                median_night_setpoint_c=_median_setpoint(n for n in nights if n.setpoint_covered),
            )
        )
    return summaries


def _overnight_heating(
    entity_id: str, days: list[_Period], nights: list[_Period]
) -> Finding | None:
    covered = [night for night in nights if night.action_covered]
    heated = [night for night in covered if night.heating >= OVERNIGHT_MIN_HEATING]
    if len(heated) < OVERNIGHT_MIN_NIGHTS:
        return None
    evidence: dict[str, float | int | str] = {
        "entity_id": entity_id,
        "heating_nights": len(heated),
        "known_nights": len(covered),
        "heating_hours": _hours(night.heating for night in heated),
    }
    day_setpoint = _median_setpoint(day for day in days if day.setpoint_covered)
    if day_setpoint is not None:
        evidence["median_day_setpoint_c"] = day_setpoint
    night_setpoint = _median_setpoint(night for night in heated if night.setpoint_covered)
    if night_setpoint is not None:
        evidence["median_night_setpoint_c"] = night_setpoint
    return Finding(
        code="overnight_heating",
        severity="info",
        title=f"{entity_id} heated on {len(heated)} of {len(covered)} nights",
        evidence=evidence,
    )


def _high_daytime_setpoint(
    entity_id: str, days: list[_Period], nights: list[_Period]
) -> Finding | None:
    covered = [day for day in days if day.setpoint_covered]
    high = [day for day in covered if day.high_setpoint >= HIGH_SETPOINT_MIN_DURATION]
    if len(high) < HIGH_SETPOINT_MIN_DAYS:
        return None
    median = _weighted_median(
        (value, length)
        for day in high
        for value, length in day.heat_setpoints
        if value >= HIGH_SETPOINT_C
    )
    assert median is not None  # a high day has high setpoint time
    return Finding(
        code="high_daytime_setpoint",
        severity="info",
        title=f"{entity_id} was set to {median:g} °C by day on {len(high)} days",
        evidence={
            "entity_id": entity_id,
            "high_days": len(high),
            "known_days": len(covered),
            "high_hours": _hours(day.high_setpoint for day in high),
            "median_setpoint_c": median,
            # Zero means no usable ``hvac_action`` history, so nothing to automate on.
            "action_known_days": sum(day.action_covered for day in days),
        },
    )


def _periods(history: ClimateHistory, now: datetime) -> tuple[list[_Period], list[_Period]]:
    """Split the window into its seven days and six nights."""
    start, end = climate_window(now)
    ordered = sorted(history.transitions, key=lambda item: hour_key(item.at))
    ends = [hour_key(item.at) for item in ordered[1:]] + [hour_key(end)]
    segments: list[tuple[datetime, datetime, ClimateTransition]] = []
    for item, until in zip(ordered, ends, strict=False):
        since = hour_key(item.at)
        if history.truncated_before is not None:
            since = max(since, hour_key(history.truncated_before))
        segments.append((since, until, item))

    def at(day: date, clock: time) -> datetime:
        return hour_key(datetime.combine(day, clock, now.tzinfo))

    dates = [start.date() + timedelta(days=index) for index in range(WINDOW_DAYS)]
    days = [_period(segments, at(day, DAY_START), at(day, NIGHT_START)) for day in dates]
    nights = [
        _period(segments, at(day, NIGHT_START), at(day + timedelta(days=1), DAY_START))
        for day in dates[:-1]
    ]
    return days, nights


def _period(
    segments: list[tuple[datetime, datetime, ClimateTransition]],
    start: datetime,
    end: datetime,
) -> _Period:
    action_known = setpoint_known = heating = _ZERO
    heat_setpoints: list[tuple[Decimal, timedelta]] = []
    for since, until, item in segments:
        length = min(until, end) - max(since, start)
        if length <= _ZERO or item.state in _NO_READING:
            continue
        if item.hvac_action is not None:
            action_known += length
            if item.hvac_action in _HEATING_ACTIONS:
                heating += length
        if item.state != "heat":
            setpoint_known += length
            continue
        setpoint = _setpoint(item.setpoint)
        if setpoint is not None:
            setpoint_known += length
            heat_setpoints.append((setpoint, length))
    needed = (end - start) * MIN_KNOWN_PERCENT
    return _Period(
        action_covered=action_known * 100 >= needed,
        setpoint_covered=setpoint_known * 100 >= needed,
        heating=heating,
        heat_setpoints=tuple(heat_setpoints),
    )


def _setpoint(raw: float | None) -> Decimal | None:
    if raw is None:
        return None
    value = Decimal(str(raw))
    if not value.is_finite():
        return None
    return value if MIN_PLAUSIBLE_SETPOINT_C <= value <= MAX_PLAUSIBLE_SETPOINT_C else None


def _median_setpoint(periods: Iterable[_Period]) -> float | None:
    return _weighted_median(pair for period in periods for pair in period.heat_setpoints)


def _weighted_median(pairs: Iterable[tuple[Decimal, timedelta]]) -> float | None:
    """Time-weighted median rounded half-up to 0.5. An even split takes the midpoint."""
    ordered = sorted(pairs)
    total = sum((length for _, length in ordered), _ZERO)
    elapsed = _ZERO
    for index, (value, length) in enumerate(ordered):
        elapsed += length
        if elapsed * 2 >= total:
            if elapsed * 2 == total:
                value = (value + ordered[index + 1][0]) / 2
            return float((value * 2).quantize(Decimal("1"), rounding=ROUND_HALF_UP) / 2)
    return None


def _hours(lengths: Iterable[timedelta]) -> float:
    seconds = Decimal(str(sum(lengths, _ZERO).total_seconds()))
    return float((seconds / 3600).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
