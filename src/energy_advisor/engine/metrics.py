"""Pure hourly energy and cost calculations.

Currency math uses ``Decimal`` so hourly products do not drift. Outputs are
rounded half-up: kilowatt-hours and the self-consumption ratio to 6 decimal
places, euros to 4 decimal places (0.0001 EUR). The export-credit cap is
applied after that rounding.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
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
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp: datetime
    grid_import_kwh: float | None = Field(ge=0)
    grid_export_kwh: float | None = Field(default=None, ge=0)
    solar_production_kwh: float | None = Field(default=None, ge=0)
    battery_soc_pct: float | None = Field(default=None, ge=0, le=100)
    ev_charge_kwh: float | None = Field(default=None, ge=0)


class EnergySummary(BaseModel):
    """Totals for one sequence of hourly points.

    ``export_kwh``, ``solar_kwh``, and ``ev_charge_kwh`` are ``None`` when
    every point omitted that sensor. A present sensor that reports ``0``
    stays ``0``. ``self_consumption_ratio`` is ``(solar - export) / solar``
    when solar and export are present on every point and solar is above
    zero. Otherwise it is ``None``. The ratio is not clamped.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    import_kwh: float = Field(ge=0)
    export_kwh: float | None = Field(ge=0)
    solar_kwh: float | None = Field(ge=0)
    ev_charge_kwh: float | None = Field(ge=0)
    self_consumption_ratio: float | None
    import_cost_eur: float = Field(ge=0)
    export_credit_eur: float = Field(ge=0)
    net_energy_cost_eur: float
    points_count: int = Field(ge=0)
    missing_import_hours: int = Field(ge=0)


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
    """
    import_kwh = _ZERO
    import_cost = _ZERO
    missing_import_hours = 0

    for point in points:
        if point.grid_import_kwh is None:
            missing_import_hours += 1
            continue
        kwh = _decimal(point.grid_import_kwh)
        rate = _decimal(tariff.import_rate_for_hour(point.timestamp.hour))
        import_kwh += kwh
        import_cost += kwh * rate

    export_kwh = _sum_present(points, lambda point: point.grid_export_kwh)
    solar_kwh = _sum_present(points, lambda point: point.solar_production_kwh)
    ev_kwh = _sum_present(points, lambda point: point.ev_charge_kwh)

    import_cost_eur = _round(import_cost, _MONEY)
    if export_kwh is None:
        export_credit = _ZERO
    else:
        compensation = _decimal(tariff.export_compensation_eur_per_kwh)
        export_credit = _round(export_kwh * compensation, _MONEY)
    if tariff.cap_export_credit_at_import_cost and export_credit > import_cost_eur:
        export_credit = import_cost_eur

    return EnergySummary(
        import_kwh=_as_float(_round(import_kwh, _ENERGY)),
        export_kwh=_as_optional_energy(export_kwh),
        solar_kwh=_as_optional_energy(solar_kwh),
        ev_charge_kwh=_as_optional_energy(ev_kwh),
        self_consumption_ratio=_self_consumption_ratio(points, solar_kwh, export_kwh),
        import_cost_eur=_as_float(import_cost_eur),
        export_credit_eur=_as_float(export_credit),
        net_energy_cost_eur=_as_float(_round(import_cost_eur - export_credit, _MONEY)),
        points_count=len(points),
        missing_import_hours=missing_import_hours,
    )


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


def _self_consumption_ratio(
    points: Sequence[HourlyEnergyPoint],
    solar_kwh: Decimal | None,
    export_kwh: Decimal | None,
) -> float | None:
    if not points or solar_kwh is None or export_kwh is None or solar_kwh == 0:
        return None
    solar_complete = all(point.solar_production_kwh is not None for point in points)
    export_complete = all(point.grid_export_kwh is not None for point in points)
    if not solar_complete or not export_complete:
        return None
    ratio = _round((solar_kwh - export_kwh) / solar_kwh, _ENERGY)
    return _as_float(ratio)


def _as_optional_energy(value: Decimal | None) -> float | None:
    if value is None:
        return None
    return _as_float(_round(value, _ENERGY))


def _as_float(value: Decimal) -> float:
    return float(value)
