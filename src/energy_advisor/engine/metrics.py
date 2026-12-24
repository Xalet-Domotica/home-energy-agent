"""Pure hourly energy and cost calculations.

Currency math uses ``Decimal`` so hourly products do not drift. Outputs are
rounded half-up: kilowatt-hours and the self-consumption ratio to 6 decimal
places, euros to 4 decimal places (0.0001 EUR). The export-credit cap is
applied after that rounding.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal

from pydantic import BaseModel, ConfigDict, Field

from energy_advisor.config import TariffConfig

_ENERGY = Decimal("0.000001")
_MONEY = Decimal("0.0001")
_ZERO = Decimal("0")


def _decimal(value: float) -> Decimal:
    """Convert a float without taking in its binary expansion.

    ``str(0.1)`` is ``"0.1"``, so ``Decimal(str(0.1))`` is one tenth.
    """
    return Decimal(str(value))


def _round(value: Decimal, quantum: Decimal) -> Decimal:
    return value.quantize(quantum, rounding=ROUND_HALF_UP)


class HourlyEnergyPoint(BaseModel):
    """One hour of meter readings.

    ``None`` means that sensor had no sample for the hour. It is not zero.
    ``timestamp.hour`` selects the time-of-use rate; convert to local time
    before building the point. ``battery_soc_pct`` is carried for later
    advice and is not part of the cost summary.

    ``import_price_per_kwh`` and ``export_price_per_kwh`` are filled for a
    ``kind="sensor"`` tariff. ``None`` means that hour had no usable price.
    It is not zero. Flat and time-of-use runs leave both fields unset.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp: datetime
    grid_import_kwh: float | None = Field(ge=0)
    grid_export_kwh: float | None = Field(default=None, ge=0)
    solar_production_kwh: float | None = Field(default=None, ge=0)
    battery_soc_pct: float | None = Field(default=None, ge=0, le=100)
    ev_charge_kwh: float | None = Field(default=None, ge=0)
    import_price_per_kwh: Decimal | None = None
    export_price_per_kwh: Decimal | None = None


class EnergySummary(BaseModel):
    """Totals for one sequence of hourly points.

    ``export_kwh``, ``solar_kwh``, and ``ev_charge_kwh`` are ``None`` when
    every point omitted that sensor. A present sensor that reports ``0``
    stays ``0``. ``self_consumption_ratio`` is ``(solar - export) / solar``
    over the hours where both solar and export samples are present, and
    only when that paired solar total is above zero. Hours missing either
    sample are left out of the ratio so a gap on one sensor cannot mix
    with a reading from the other. Headline ``solar_kwh`` and
    ``export_kwh`` still sum every present sample independently. The
    ratio is ``None`` when no paired hour exists. The ratio is clamped to
    ``[0, 1]`` so export above solar, for example a battery discharging to
    the grid, does not produce a negative self-consumption figure.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    import_kwh: float = Field(ge=0)
    export_kwh: float | None = Field(ge=0)
    solar_kwh: float | None = Field(ge=0)
    ev_charge_kwh: float | None = Field(ge=0)
    self_consumption_ratio: float | None
    import_cost_eur: float
    export_credit_eur: float
    net_energy_cost_eur: float
    points_count: int = Field(ge=0)
    missing_import_hours: int = Field(ge=0)
    missing_price_hours: int = Field(default=0, ge=0)


def calculate_energy_summary(
    points: Sequence[HourlyEnergyPoint],
    tariff: TariffConfig,
) -> EnergySummary:
    """Sum energy and euros for ``points`` under ``tariff``.

    Hours with ``grid_import_kwh is None`` add nothing to import energy or
    cost and increment ``missing_import_hours``. Export credit is export
    energy times ``export_compensation_eur_per_kwh``. When
    ``cap_export_credit_at_import_cost`` is set, that credit is limited to
    the import cost. Net cost is import cost minus export credit.

    A ``kind="sensor"`` tariff prices each hour from the point's
    ``import_price_per_kwh`` (and ``export_price_per_kwh`` when an export
    price sensor is configured). A missing price is not treated as zero:
    that hour's energy still counts, its euros do not, and
    ``missing_price_hours`` increases.
    """
    import_kwh = _ZERO
    import_cost = _ZERO
    missing_import_hours = 0
    missing_price_stamps: set[datetime] = set()
    sensor = tariff.kind == "sensor"

    for point in points:
        if point.grid_import_kwh is None:
            missing_import_hours += 1
            if sensor and point.import_price_per_kwh is None:
                missing_price_stamps.add(_instant(point.timestamp))
            continue
        kwh = _decimal(point.grid_import_kwh)
        rate = _import_rate(point, tariff)
        import_kwh += kwh
        if rate is None:
            missing_price_stamps.add(_instant(point.timestamp))
            continue
        import_cost += kwh * rate

    export_kwh = _sum_present(points, lambda point: point.grid_export_kwh)
    solar_kwh = _sum_present(points, lambda point: point.solar_production_kwh)
    ev_kwh = _sum_present(points, lambda point: point.ev_charge_kwh)

    import_cost_eur = _round(import_cost, _MONEY)
    export_credit = _export_credit(points, tariff, export_kwh, missing_price_stamps)
    if tariff.cap_export_credit_at_import_cost:
        # A negative import cost must not turn a zero export credit into a charge.
        cap_limit = import_cost_eur if import_cost_eur > _ZERO else _ZERO
        if export_credit > cap_limit:
            export_credit = cap_limit

    return EnergySummary(
        import_kwh=_as_float(_round(import_kwh, _ENERGY)),
        export_kwh=_as_optional_energy(export_kwh),
        solar_kwh=_as_optional_energy(solar_kwh),
        ev_charge_kwh=_as_optional_energy(ev_kwh),
        self_consumption_ratio=_self_consumption_ratio(points),
        import_cost_eur=_as_float(import_cost_eur),
        export_credit_eur=_as_float(export_credit),
        net_energy_cost_eur=_as_float(_round(import_cost_eur - export_credit, _MONEY)),
        points_count=len(points),
        missing_import_hours=missing_import_hours,
        missing_price_hours=len(missing_price_stamps),
    )


def _import_rate(point: HourlyEnergyPoint, tariff: TariffConfig) -> Decimal | None:
    if tariff.kind == "sensor":
        return point.import_price_per_kwh
    return _decimal(tariff.import_rate_for_hour(point.timestamp.hour))


def _export_credit(
    points: Sequence[HourlyEnergyPoint],
    tariff: TariffConfig,
    export_kwh: Decimal | None,
    missing_price_stamps: set[datetime],
) -> Decimal:
    if export_kwh is None:
        return _ZERO
    if tariff.kind != "sensor" or tariff.export_price_entity is None:
        compensation = _decimal(tariff.export_compensation_eur_per_kwh)
        return _round(export_kwh * compensation, _MONEY)

    credit = _ZERO
    for point in points:
        exported = point.grid_export_kwh
        if exported is None:
            continue
        rate = point.export_price_per_kwh
        if rate is None:
            missing_price_stamps.add(_instant(point.timestamp))
            continue
        credit += _decimal(exported) * rate
    return _round(credit, _MONEY)


def _sum_present(
    points: Sequence[HourlyEnergyPoint],
    select: Callable[[HourlyEnergyPoint], float | None],
) -> Decimal | None:
    total = _ZERO
    seen = False
    for point in points:
        value = select(point)
        if value is None:
            continue
        total += _decimal(value)
        seen = True
    if not seen:
        return None
    return total


def _self_consumption_ratio(points: Sequence[HourlyEnergyPoint]) -> float | None:
    solar_kwh = _ZERO
    export_kwh = _ZERO
    paired = False
    for point in points:
        if point.solar_production_kwh is None or point.grid_export_kwh is None:
            continue
        solar_kwh += _decimal(point.solar_production_kwh)
        export_kwh += _decimal(point.grid_export_kwh)
        paired = True
    if not paired or solar_kwh == 0:
        return None
    ratio = (solar_kwh - export_kwh) / solar_kwh
    clamped = max(_ZERO, min(Decimal("1"), ratio))
    return _as_float(_round(clamped, _ENERGY))


def _as_optional_energy(value: Decimal | None) -> float | None:
    if value is None:
        return None
    return _as_float(_round(value, _ENERGY))


def _instant(moment: datetime) -> datetime:
    """Stable key for one hourly instant. Aware values compare in UTC."""
    if moment.tzinfo is None:
        return moment
    return moment.astimezone(UTC)


def _as_float(value: Decimal) -> float:
    return float(value)
