"""Deterministic anomaly and opportunity checks.

No I/O and no model calls. The same points, tariff, and statuses always
produce the same findings, in this order:

1. ``sensor_unavailable`` — one warning per status with ``available`` false.
2. ``import_data_gaps`` — one high finding when any hour has no grid import,
   so later totals are known to be partial.
3. ``high_overnight_baseload`` — one warning per night whose 01:00–05:00
   average (hours 1, 2, 3, and 4) is at least 40% above the median night and
   at least 0.3 kWh/h above it. A night counts only when all four hours have
   an import reading, and only when at least three such nights exist. A
   daylight-saving fall-back keeps both repeated local hours in that average
   and in the extra-cost total. A missing repeated hour leaves the night
   incomplete. When hourly ``ev_charge_kwh`` readings exist, overnight
   import is reduced by EV charging before the spike test, so intentional
   overnight charging is not treated as unexplained baseload. The euro
   impact is extra overnight electricity cost, never savings.
3b. ``overnight_ev_charging`` — info. A night whose raw overnight import
    would have looked like a baseload spike, but the residual after
    subtracting EV charging does not. The overnight load is attributed to
    the EV charger.
4. ``ev_charging_expensive_hours`` — info, time-of-use and sensor tariffs.
   Grid-backed EV energy in hours priced above the cheapest rate, when that
   energy totals at least 1 kWh. Savings are the gap versus the cheapest rate.
   A sensor tariff uses the cheapest observed hourly import price.
5. ``ev_charging_vs_surplus`` — info. Grid-backed EV energy that could have
   been covered by exported solar, when export compensation is below the
   import rate paid and the matched energy totals at least 1 kWh.

Grid-backed EV energy in an hour is ``min(ev_charge_kwh, grid_import_kwh)``.
Charging that did not coincide with grid import is not counted. The two EV
findings are different shifts of that energy: one prices a move to the
cheapest tariff hour, the other a move onto solar that was exported. Both
can be true.

Euro impacts use ``Decimal`` and are rounded half-up to 0.0001 EUR, matching
``calculate_energy_summary``. Baseload impact is extra cost. EV impact is
potential savings. Hours and dates come from ``timestamp`` as stored; this
module does not convert time zones. ``None`` readings stay missing and are
never treated as zero.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, tzinfo
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict

from energy_advisor.config import TariffConfig
from energy_advisor.engine.metrics import HourlyEnergyPoint
from energy_advisor.ha_client import EntityStatus, hour_key

# 01:00 inclusive, 05:00 exclusive, read from timestamp.hour.
OVERNIGHT_HOURS: tuple[int, ...] = (1, 2, 3, 4)
_MIN_BASELINE_NIGHTS = 3
# Both gates are required. The ratio catches a small meter that jumps; the
# absolute gate ignores a large percentage on a tiny baseline.
_SPIKE_RATIO = Decimal("1.4")
_SPIKE_ABSOLUTE_KWH = Decimal("0.3")
# Below this, EV movement is a trickle and not worth a finding.
_SIGNIFICANT_EV_KWH = Decimal("1")

_ENERGY = Decimal("0.000001")
_MONEY = Decimal("0.0001")


class Finding(BaseModel):
    """One deterministic check result.

    ``estimated_impact_eur`` is extra cost for baseload and potential savings
    for an EV opportunity. It is ``None`` when the finding is about missing
    data rather than euros.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    severity: Literal["info", "warning", "high"]
    title: str
    evidence: dict[str, float | int | str]
    estimated_impact_eur: float | None = None


def detect_findings(
    points: Sequence[HourlyEnergyPoint],
    tariff: TariffConfig,
    statuses: Mapping[str, EntityStatus] | None = None,
) -> list[Finding]:
    """Run every check and return findings in the module's fixed order."""
    findings: list[Finding] = []
    findings.extend(_unavailable_sensors(statuses))
    gap = _import_gaps(points)
    if gap is not None:
        findings.append(gap)
    price_gap = _price_gaps(points, tariff)
    if price_gap is not None:
        findings.append(price_gap)
    findings.extend(_overnight_baseload(points, tariff))
    findings.extend(_overnight_ev_charging(points, tariff))
    expensive = _ev_expensive_hours(points, tariff)
    if expensive is not None:
        findings.append(expensive)
    surplus = _ev_versus_surplus(points, tariff)
    if surplus is not None:
        findings.append(surplus)
    return findings


def _unavailable_sensors(statuses: Mapping[str, EntityStatus] | None) -> list[Finding]:
    if not statuses:
        return []
    findings: list[Finding] = []
    for status in sorted(statuses.values(), key=lambda item: item.entity_id):
        if status.available:
            continue
        findings.append(
            Finding(
                code="sensor_unavailable",
                severity="warning",
                title=f"{status.entity_id} is unavailable",
                evidence={"entity_id": status.entity_id, "state": status.state},
            )
        )
    return findings


def _import_gaps(points: Sequence[HourlyEnergyPoint]) -> Finding | None:
    missing = sum(point.grid_import_kwh is None for point in points)
    if missing == 0:
        return None
    noun = "hour" if missing == 1 else "hours"
    return Finding(
        code="import_data_gaps",
        severity="high",
        title=f"Grid import is missing for {missing} {noun}",
        evidence={"missing_hours": missing, "points_count": len(points)},
    )


def _price_gaps(points: Sequence[HourlyEnergyPoint], tariff: TariffConfig) -> Finding | None:
    """Flag hours whose sensor price is missing. A missing price is not zero."""
    if tariff.kind != "sensor":
        return None
    missing_import = 0
    missing_export = 0
    stamps: set[datetime] = set()
    for point in points:
        if point.import_price_per_kwh is None:
            missing_import += 1
            stamps.add(hour_key(point.timestamp))
        if tariff.export_price_entity and point.export_price_per_kwh is None:
            missing_export += 1
            stamps.add(hour_key(point.timestamp))
    if not stamps:
        return None
    missing = len(stamps)
    noun = "hour" if missing == 1 else "hours"
    if missing_export and not missing_import and tariff.export_price_entity:
        entity = tariff.export_price_entity
    else:
        entity = tariff.import_price_entity or "price sensor"
    return Finding(
        code="price_data_gaps",
        severity="high",
        title=f"Price sensor is missing for {missing} {noun}",
        evidence={
            "entity_id": entity,
            "missing_hours": missing,
            "missing_import_price_hours": missing_import,
            "missing_export_price_hours": missing_export,
            "points_count": len(points),
        },
    )


def _overnight_baseload(
    points: Sequence[HourlyEnergyPoint],
    tariff: TariffConfig,
) -> list[Finding]:
    """Flag nights that sit well above the median overnight import.

    Extra cost is the sum of ``(hourly import - median) * that hour's rate``
    for overnight hours above the median. Hours at or below the median add
    nothing, so a mixed night is not credited for its quiet hours.

    When EV hourly readings exist, the spike test uses import minus EV
    charging so intentional overnight charging is not flagged.
    """
    ev_present = _ev_readings_present(points)
    nights = _complete_nights(points, residual=ev_present)
    spiked = _spiking_nights(nights)
    findings: list[Finding] = []
    if ev_present:
        note = (
            "Extra overnight electricity cost, not savings. "
            "The EV charger does not explain the remaining overnight cost. "
            "A water heater or heat pump may explain it."
        )
    else:
        note = (
            "Extra overnight electricity cost, not savings. "
            "An intentional overnight load such as an EV charger, "
            "water heater, or heat pump may explain it."
        )
    for day, average, baseline in spiked:
        excess_kwh, cost = _excess_cost(nights[day], baseline, tariff, points)
        findings.append(
            Finding(
                code="high_overnight_baseload",
                severity="warning",
                title=f"Extra overnight electricity cost on {day.isoformat()}",
                evidence={
                    "date": day.isoformat(),
                    "overnight_avg_kwh": _as_energy(average),
                    "baseline_median_kwh": _as_energy(baseline),
                    "excess_kwh": _as_energy(excess_kwh),
                    "hours_observed": len(nights[day]),
                    "impact_kind": "extra_cost",
                    "note": note,
                },
                estimated_impact_eur=_as_money(cost),
            )
        )
    return findings


def _overnight_ev_charging(
    points: Sequence[HourlyEnergyPoint],
    tariff: TariffConfig,
) -> list[Finding]:
    """Attribute a raw overnight spike to EV charging when residual is quiet."""
    del tariff
    if not _ev_readings_present(points):
        return []
    raw_nights = _complete_nights(points, residual=False)
    residual_nights = _complete_nights(points, residual=True)
    raw_spikes = {day for day, _average, _baseline in _spiking_nights(raw_nights)}
    residual_spikes = {day for day, _average, _baseline in _spiking_nights(residual_nights)}
    findings: list[Finding] = []
    by_stamp = {hour_key(point.timestamp): point for point in points}
    for day in sorted(raw_spikes - residual_spikes):
        ev_kwh = Decimal("0")
        import_kwh = Decimal("0")
        for stamp, _hour, raw_import in raw_nights[day]:
            import_kwh += _decimal(raw_import)
            point = by_stamp.get(hour_key(stamp))
            if point is not None and point.ev_charge_kwh is not None:
                ev_kwh += _decimal(point.ev_charge_kwh)
        if ev_kwh <= 0:
            continue
        findings.append(
            Finding(
                code="overnight_ev_charging",
                severity="info",
                title=f"Overnight EV charging on {day.isoformat()}",
                evidence={
                    "date": day.isoformat(),
                    "overnight_import_kwh": _as_energy(import_kwh),
                    "overnight_ev_kwh": _as_energy(ev_kwh),
                    "hours_observed": len(raw_nights[day]),
                    "impact_kind": "ev_charging_cost",
                    "note": (
                        "Overnight grid import rose because the EV charger was "
                        "running. This is charging cost, not an unexplained "
                        "baseload spike and not savings."
                    ),
                },
            )
        )
    return findings


def _spiking_nights(
    nights: dict[date, list[tuple[datetime, int, float]]],
) -> list[tuple[date, Decimal, Decimal]]:
    if len(nights) < _MIN_BASELINE_NIGHTS:
        return []
    averages = {
        day: _mean([_decimal(kwh) for _stamp, _hour, kwh in readings])
        for day, readings in nights.items()
    }
    baseline = _median(list(averages.values()))
    spiked: list[tuple[date, Decimal, Decimal]] = []
    for day in sorted(averages):
        average = averages[day]
        if average < baseline * _SPIKE_RATIO or average - baseline < _SPIKE_ABSOLUTE_KWH:
            continue
        spiked.append((day, average, baseline))
    return spiked


def _ev_readings_present(points: Sequence[HourlyEnergyPoint]) -> bool:
    return any(point.ev_charge_kwh is not None for point in points)


def _complete_nights(
    points: Sequence[HourlyEnergyPoint],
    *,
    residual: bool = False,
) -> dict[date, list[tuple[datetime, int, float]]]:
    """Per-night overnight readings, including both hours of a fall-back fold.

    A night is complete when every overnight point has an import reading and
    every local hour in ``OVERNIGHT_HOURS`` is present. Repeated 02:00
    readings stay separate so the extra elapsed hour is averaged and priced.
    A fall-back night missing one of those repeated hours is incomplete, and
    a spring-forward night that never reaches hour 2 is incomplete.

    When ``residual`` is true, each hour uses grid import minus EV charging
    when that hour has an EV reading. A missing EV reading leaves the raw
    import in place so a gap cannot hide a spike.
    """
    by_night: dict[date, list[tuple[datetime, int, float]]] = {}
    incomplete: set[date] = set()
    hours_seen: dict[date, set[int]] = {}
    zones: dict[date, tzinfo] = {}
    for point in points:
        hour = point.timestamp.hour
        if hour not in OVERNIGHT_HOURS:
            continue
        day = point.timestamp.date()
        if point.timestamp.tzinfo is not None:
            zones.setdefault(day, point.timestamp.tzinfo)
        imported = _overnight_kwh(point, residual=residual)
        if imported is None:
            incomplete.add(day)
            continue
        by_night.setdefault(day, []).append((point.timestamp, hour, imported))
        hours_seen.setdefault(day, set()).add(hour)
    required = set(OVERNIGHT_HOURS)
    complete: dict[date, list[tuple[datetime, int, float]]] = {}
    for day, readings in by_night.items():
        if day in incomplete or hours_seen.get(day) != required:
            continue
        if len(readings) != _expected_overnight_readings(day, zones.get(day)):
            continue
        complete[day] = readings
    return complete


def _expected_overnight_readings(day: date, zone: tzinfo | None) -> int:
    """Overnight slots on ``day``. A repeated local hour counts twice."""
    if zone is None:
        return len(OVERNIGHT_HOURS)
    expected = 0
    for hour in OVERNIGHT_HOURS:
        expected += 2 if _local_hour_repeats(day, hour, zone) else 1
    return expected


def _local_hour_repeats(day: date, hour: int, zone: tzinfo) -> bool:
    """Return whether ``hour`` occurs twice on ``day`` in ``zone``."""
    first = datetime(day.year, day.month, day.day, hour, tzinfo=zone, fold=0)
    second = datetime(day.year, day.month, day.day, hour, tzinfo=zone, fold=1)
    if first.astimezone(UTC) == second.astimezone(UTC):
        return False
    return (
        first.astimezone(UTC).astimezone(zone).hour == hour
        and second.astimezone(UTC).astimezone(zone).hour == hour
    )


def _excess_cost(
    readings: Sequence[tuple[datetime, int, float]],
    baseline: Decimal,
    tariff: TariffConfig,
    points: Sequence[HourlyEnergyPoint],
) -> tuple[Decimal, Decimal]:
    by_stamp = {hour_key(point.timestamp): point for point in points}
    excess_kwh = Decimal("0")
    cost = Decimal("0")
    for stamp, hour, kwh in readings:
        excess = _decimal(kwh) - baseline
        if excess <= 0:
            continue
        rate = _import_rate(by_stamp.get(hour_key(stamp)), hour, tariff)
        if rate is None:
            continue
        excess_kwh += excess
        cost += excess * rate
    return excess_kwh, cost


def _ev_expensive_hours(
    points: Sequence[HourlyEnergyPoint],
    tariff: TariffConfig,
) -> Finding | None:
    """Savings from moving grid-backed EV charging to the cheapest TOU hour."""
    if tariff.kind == "flat":
        return None
    if tariff.kind == "tou":
        if not tariff.periods:
            return None
        min_rate = _decimal(min(period.import_rate_eur_per_kwh for period in tariff.periods))
    else:
        observed = [
            rate
            for point in points
            if (rate := _import_rate(point, point.timestamp.hour, tariff)) is not None
        ]
        if not observed:
            return None
        min_rate = min(observed)
    total = Decimal("0")
    savings = Decimal("0")
    hours = 0
    for point in points:
        grid_ev = _grid_backed_ev(point)
        if grid_ev is None or grid_ev <= 0:
            continue
        rate = _import_rate(point, point.timestamp.hour, tariff)
        if rate is None or rate <= min_rate:
            continue
        total += grid_ev
        savings += grid_ev * (rate - min_rate)
        hours += 1
    if total < _SIGNIFICANT_EV_KWH:
        return None
    return Finding(
        code="ev_charging_expensive_hours",
        severity="info",
        title="EV charged from the grid during expensive hours",
        evidence={
            "grid_ev_kwh": _as_energy(total),
            "min_import_rate_eur_per_kwh": _as_energy(min_rate),
            "hours": hours,
        },
        estimated_impact_eur=_as_money(savings),
    )


def _ev_versus_surplus(
    points: Sequence[HourlyEnergyPoint],
    tariff: TariffConfig,
) -> Finding | None:
    """Savings from covering grid-backed EV charging with exported solar.

    Export across the whole window is the surplus pool. Grid-backed EV slices
    whose import rate is above the export compensation are matched to that
    pool, highest rate first. Matched energy saves ``rate - compensation``
    per kWh. Unmatched export or charging is left out of the impact.
    """
    fallback_compensation = _decimal(tariff.export_compensation_eur_per_kwh)
    export_total = Decimal("0")
    saw_export = False
    for point in points:
        if point.grid_export_kwh is not None:
            saw_export = True
            export_total += _decimal(point.grid_export_kwh)
    compensation = _window_export_rate(points, tariff, fallback_compensation)
    if compensation is None:
        return None
    slices: list[tuple[Decimal, Decimal]] = []
    for point in points:
        grid_ev = _grid_backed_ev(point)
        if grid_ev is None or grid_ev <= 0:
            continue
        rate = _import_rate(point, point.timestamp.hour, tariff)
        if rate is None:
            continue
        if rate > compensation:
            slices.append((grid_ev, rate))
    if not saw_export or export_total <= 0 or not slices:
        return None

    slices.sort(key=lambda item: item[1] - compensation, reverse=True)
    remaining = export_total
    matched = Decimal("0")
    savings = Decimal("0")
    highest = Decimal("0")
    for kwh, rate in slices:
        take = min(kwh, remaining)
        if take <= 0:
            break
        matched += take
        savings += take * (rate - compensation)
        if rate > highest:
            highest = rate
        remaining -= take
    if matched < _SIGNIFICANT_EV_KWH:
        return None
    return Finding(
        code="ev_charging_vs_surplus",
        severity="info",
        title="EV charging could have used exported solar",
        evidence={
            "matched_kwh": _as_energy(matched),
            "export_kwh": _as_energy(export_total),
            "export_compensation_eur_per_kwh": _as_energy(compensation),
            "highest_import_rate_eur_per_kwh": _as_energy(highest),
        },
        estimated_impact_eur=_as_money(savings),
    )


def _import_rate(
    point: HourlyEnergyPoint | None,
    hour: int,
    tariff: TariffConfig,
) -> Decimal | None:
    if tariff.kind == "sensor":
        if point is None:
            return None
        return point.import_price_per_kwh
    return _decimal(tariff.import_rate_for_hour(hour))


def _window_export_rate(
    points: Sequence[HourlyEnergyPoint],
    tariff: TariffConfig,
    fallback: Decimal,
) -> Decimal | None:
    """Export compensation for surplus matching.

    Flat and time-of-use tariffs use the static rate. A sensor export price is
    the export-weighted average of hours that actually exported, because the
    foregone credit is earned then, not during overnight EV charging.
    """
    if tariff.kind != "sensor" or not tariff.export_price_entity:
        return fallback
    weighted = Decimal("0")
    exported = Decimal("0")
    for point in points:
        if point.grid_export_kwh is None or point.grid_export_kwh <= 0:
            continue
        if point.export_price_per_kwh is None:
            continue
        kwh = _decimal(point.grid_export_kwh)
        weighted += kwh * point.export_price_per_kwh
        exported += kwh
    if exported <= 0:
        return None
    return weighted / exported


def _overnight_kwh(point: HourlyEnergyPoint, *, residual: bool) -> float | None:
    imported = point.grid_import_kwh
    if imported is None:
        return None
    if not residual or point.ev_charge_kwh is None:
        return imported
    leftover = imported - point.ev_charge_kwh
    return leftover if leftover > 0 else 0.0


def _grid_backed_ev(point: HourlyEnergyPoint) -> Decimal | None:
    if point.ev_charge_kwh is None or point.grid_import_kwh is None:
        return None
    return min(_decimal(point.ev_charge_kwh), _decimal(point.grid_import_kwh))


def _mean(values: Sequence[Decimal]) -> Decimal:
    return sum(values, Decimal("0")) / Decimal(len(values))


def _median(values: Sequence[Decimal]) -> Decimal:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / Decimal(2)


def _decimal(value: float) -> Decimal:
    """Match the engine: ``Decimal(str(value))`` avoids binary float residue."""
    return Decimal(str(value))


def _as_energy(value: Decimal) -> float:
    return float(value.quantize(_ENERGY, rounding=ROUND_HALF_UP))


def _as_money(value: Decimal) -> float:
    return float(value.quantize(_MONEY, rounding=ROUND_HALF_UP))
