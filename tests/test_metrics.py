"""Deterministic hourly energy and cost totals."""

from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal

import pytest
from pydantic import ValidationError

from energy_advisor.config import TariffConfig, TariffPeriod
from energy_advisor.engine.metrics import HourlyEnergyPoint, calculate_energy_summary


def _flat(import_rate: float, export_rate: float = 0.0, *, cap: bool = True) -> TariffConfig:
    return TariffConfig(
        kind="flat",
        import_rate_eur_per_kwh=import_rate,
        export_compensation_eur_per_kwh=export_rate,
        cap_export_credit_at_import_cost=cap,
    )


def _spain_20td() -> TariffConfig:
    """Weekday 2.0TD windows: valle 0-7, llano shoulders, punta 10-13 and 18-21."""

    def period(start: int, end: int, rate: float) -> TariffPeriod:
        return TariffPeriod(start_hour=start, end_hour=end, import_rate_eur_per_kwh=rate)

    return TariffConfig(
        kind="tou",
        periods=[
            period(0, 7, 0.08),
            period(8, 9, 0.12),
            period(10, 13, 0.18),
            period(14, 17, 0.12),
            period(18, 21, 0.18),
            period(22, 23, 0.12),
        ],
        export_compensation_eur_per_kwh=0.05,
    )


def _point(hour: int, **fields: float | None) -> HourlyEnergyPoint:
    return HourlyEnergyPoint(timestamp=datetime(2026, 6, 15, hour), **fields)


def test_flat_tariff_sums_import_export_and_self_consumption() -> None:
    summary = calculate_energy_summary(
        [
            _point(
                10,
                grid_import_kwh=10,
                grid_export_kwh=4,
                solar_production_kwh=8,
                ev_charge_kwh=1.5,
                battery_soc_pct=70,
            )
        ],
        _flat(import_rate=0.25, export_rate=0.10),
    )

    assert summary.import_kwh == 10
    assert summary.export_kwh == 4
    assert summary.solar_kwh == 8
    assert summary.ev_charge_kwh == 1.5
    assert summary.self_consumption_ratio == 0.5  # (8 - 4) / 8
    assert summary.import_cost_eur == 2.5
    assert summary.export_credit_eur == 0.4
    assert summary.net_energy_cost_eur == 2.1
    assert summary.points_count == 1
    assert summary.missing_import_hours == 0


def test_export_credit_is_capped_at_import_cost() -> None:
    points = [_point(11, grid_import_kwh=1, grid_export_kwh=10, solar_production_kwh=12)]

    capped = calculate_energy_summary(points, _flat(0.20, export_rate=0.10, cap=True))
    # Raw credit would be 10 kWh * 0.10 = 1 EUR, above the 0.20 EUR import cost.
    assert capped.import_cost_eur == 0.2
    assert capped.export_credit_eur == 0.2
    assert capped.net_energy_cost_eur == 0

    uncapped = calculate_energy_summary(points, _flat(0.20, export_rate=0.10, cap=False))
    assert uncapped.import_cost_eur == 0.2
    assert uncapped.export_credit_eur == 1
    assert uncapped.net_energy_cost_eur == -0.8


def test_tou_tariff_uses_the_rate_for_each_hour() -> None:
    summary = calculate_energy_summary(
        [
            _point(7, grid_import_kwh=2),  # valle 0.08 -> 0.16
            _point(11, grid_import_kwh=3),  # punta 0.18 -> 0.54
            _point(15, grid_import_kwh=1),  # llano 0.12 -> 0.12
            _point(20, grid_import_kwh=4),  # punta 0.18 -> 0.72
        ],
        _spain_20td(),
    )

    assert summary.import_kwh == 10
    assert summary.import_cost_eur == 1.54
    assert summary.export_kwh is None
    assert summary.solar_kwh is None
    assert summary.ev_charge_kwh is None
    assert summary.self_consumption_ratio is None
    assert summary.export_credit_eur == 0
    assert summary.missing_import_hours == 0
    assert summary.points_count == 4


def test_missing_optional_sensors_stay_none_and_import_gaps_are_counted() -> None:
    summary = calculate_energy_summary(
        [
            _point(0, grid_import_kwh=1.5),
            _point(1, grid_import_kwh=None),
            _point(2, grid_import_kwh=0.5),
        ],
        _flat(0.20),
    )

    assert summary.import_kwh == 2
    assert summary.import_cost_eur == 0.4
    assert summary.net_energy_cost_eur == 0.4
    assert summary.missing_import_hours == 1
    assert summary.points_count == 3
    assert summary.export_kwh is None
    assert summary.solar_kwh is None
    assert summary.ev_charge_kwh is None
    assert summary.self_consumption_ratio is None
    assert summary.export_credit_eur == 0


def test_present_zero_is_not_treated_as_a_missing_sensor() -> None:
    summary = calculate_energy_summary(
        [_point(0, grid_import_kwh=1, solar_production_kwh=0, grid_export_kwh=0)],
        _flat(0.10),
    )

    assert summary.solar_kwh == 0
    assert summary.export_kwh == 0
    assert summary.self_consumption_ratio is None


def test_incomplete_solar_or_export_uses_paired_hours_only() -> None:
    missing_solar = calculate_energy_summary(
        [
            _point(0, grid_import_kwh=1, solar_production_kwh=4, grid_export_kwh=1),
            _point(1, grid_import_kwh=1, solar_production_kwh=None, grid_export_kwh=1),
        ],
        _flat(0.10, export_rate=0.05),
    )

    assert missing_solar.solar_kwh == 4
    assert missing_solar.export_kwh == 2
    assert missing_solar.self_consumption_ratio == 0.75  # (4 - 1) / 4
    assert missing_solar.export_credit_eur == 0.1

    missing_export = calculate_energy_summary(
        [
            _point(0, grid_import_kwh=1, solar_production_kwh=4, grid_export_kwh=1),
            _point(1, grid_import_kwh=1, solar_production_kwh=4, grid_export_kwh=None),
        ],
        _flat(0.10, export_rate=0.05),
    )

    assert missing_export.solar_kwh == 8
    assert missing_export.export_kwh == 1
    assert missing_export.self_consumption_ratio == 0.75  # (4 - 1) / 4


def test_self_consumption_is_none_without_a_paired_hour() -> None:
    summary = calculate_energy_summary(
        [
            _point(0, grid_import_kwh=1, solar_production_kwh=4, grid_export_kwh=None),
            _point(1, grid_import_kwh=1, solar_production_kwh=None, grid_export_kwh=1),
        ],
        _flat(0.10, export_rate=0.05),
    )

    assert summary.solar_kwh == 4
    assert summary.export_kwh == 1
    assert summary.self_consumption_ratio is None


def test_export_above_solar_clamps_self_consumption_to_zero() -> None:
    summary = calculate_energy_summary(
        [_point(0, grid_import_kwh=1, solar_production_kwh=4, grid_export_kwh=6)],
        _flat(0.10, export_rate=0.05, cap=False),
    )

    assert summary.self_consumption_ratio == 0  # clamp (4 - 6) / 4


def test_live_like_totals_compute_self_consumption_when_hours_are_gappy() -> None:
    summary = calculate_energy_summary(
        [
            _point(
                10,
                grid_import_kwh=161.69,
                grid_export_kwh=9.14,
                solar_production_kwh=76.21,
            ),
            _point(11, grid_import_kwh=0.4, solar_production_kwh=None, grid_export_kwh=None),
        ],
        _flat(0.18, export_rate=0.06),
    )

    expected = float(
        ((Decimal("76.21") - Decimal("9.14")) / Decimal("76.21")).quantize(
            Decimal("0.000001"),
            rounding=ROUND_HALF_UP,
        )
    )
    assert summary.import_kwh == 162.09
    assert summary.export_kwh == 9.14
    assert summary.solar_kwh == 76.21
    assert summary.self_consumption_ratio == expected


def test_empty_input_is_a_zero_import_window() -> None:
    summary = calculate_energy_summary([], _flat(0.20, export_rate=0.10))

    assert summary.points_count == 0
    assert summary.missing_import_hours == 0
    assert summary.import_kwh == 0
    assert summary.import_cost_eur == 0
    assert summary.export_credit_eur == 0
    assert summary.net_energy_cost_eur == 0
    assert summary.export_kwh is None
    assert summary.solar_kwh is None
    assert summary.ev_charge_kwh is None
    assert summary.self_consumption_ratio is None


def test_negative_energy_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _point(0, grid_import_kwh=-1)


def _sensor(*, export_entity: str | None = None, export_rate: float = 0.05, cap: bool = True):
    return TariffConfig(
        kind="sensor",
        import_price_entity="sensor.electricity_price",
        export_price_entity=export_entity,
        export_compensation_eur_per_kwh=export_rate,
        cap_export_credit_at_import_cost=cap,
    )


def test_sensor_tariff_prices_each_hour_from_the_point() -> None:
    summary = calculate_energy_summary(
        [
            HourlyEnergyPoint(
                timestamp=datetime(2026, 6, 15, 10),
                grid_import_kwh=2,
                grid_export_kwh=1,
                import_price_per_kwh=Decimal("0.20"),
            ),
            HourlyEnergyPoint(
                timestamp=datetime(2026, 6, 15, 11),
                grid_import_kwh=3,
                grid_export_kwh=4,
                import_price_per_kwh=Decimal("0.10"),
            ),
        ],
        _sensor(export_rate=0.05),
    )

    assert summary.import_kwh == 5
    assert summary.import_cost_eur == 0.7  # 2*0.20 + 3*0.10
    assert summary.export_kwh == 5
    assert summary.export_credit_eur == 0.25
    assert summary.net_energy_cost_eur == 0.45
    assert summary.missing_price_hours == 0


def test_sensor_export_price_entity_uses_hourly_export_prices() -> None:
    summary = calculate_energy_summary(
        [
            HourlyEnergyPoint(
                timestamp=datetime(2026, 6, 15, 10),
                grid_import_kwh=1,
                grid_export_kwh=2,
                import_price_per_kwh=Decimal("0.30"),
                export_price_per_kwh=Decimal("0.08"),
            ),
            HourlyEnergyPoint(
                timestamp=datetime(2026, 6, 15, 11),
                grid_import_kwh=1,
                grid_export_kwh=2,
                import_price_per_kwh=Decimal("0.30"),
                export_price_per_kwh=Decimal("0.12"),
            ),
        ],
        _sensor(export_entity="sensor.export_price", export_rate=0.01, cap=False),
    )

    assert summary.export_credit_eur == 0.4  # 2*0.08 + 2*0.12, not the 0.01 fallback
    assert summary.import_cost_eur == 0.6


def test_sensor_missing_price_is_a_gap_not_zero() -> None:
    summary = calculate_energy_summary(
        [
            HourlyEnergyPoint(
                timestamp=datetime(2026, 6, 15, 10),
                grid_import_kwh=2,
                grid_export_kwh=1,
                import_price_per_kwh=Decimal("0.20"),
                export_price_per_kwh=Decimal("0.05"),
            ),
            HourlyEnergyPoint(
                timestamp=datetime(2026, 6, 15, 11),
                grid_import_kwh=4,
                grid_export_kwh=3,
                import_price_per_kwh=None,
                export_price_per_kwh=None,
            ),
        ],
        _sensor(export_entity="sensor.export_price", cap=False),
    )

    assert summary.import_kwh == 6
    assert summary.import_cost_eur == 0.4  # hour 11 is omitted, not priced at 0
    assert summary.export_kwh == 4
    assert summary.export_credit_eur == 0.05
    assert summary.missing_price_hours == 1
    assert summary.missing_import_hours == 0


def test_sensor_export_credit_cap_still_applies() -> None:
    points = [
        HourlyEnergyPoint(
            timestamp=datetime(2026, 6, 15, 11),
            grid_import_kwh=1,
            grid_export_kwh=10,
            import_price_per_kwh=Decimal("0.20"),
        )
    ]

    capped = calculate_energy_summary(points, _sensor(export_rate=0.10, cap=True))
    assert capped.import_cost_eur == 0.2
    assert capped.export_credit_eur == 0.2
    assert capped.net_energy_cost_eur == 0

    uncapped = calculate_energy_summary(points, _sensor(export_rate=0.10, cap=False))
    assert uncapped.export_credit_eur == 1
    assert uncapped.net_energy_cost_eur == -0.8


def test_negative_sensor_prices_do_not_crash_the_summary() -> None:
    summary = calculate_energy_summary(
        [
            HourlyEnergyPoint(
                timestamp=datetime(2026, 6, 15, 3),
                grid_import_kwh=2,
                grid_export_kwh=0,
                import_price_per_kwh=Decimal("-0.05"),
            )
        ],
        _sensor(cap=True),
    )

    assert summary.import_cost_eur == -0.1
    assert summary.export_credit_eur == 0
    assert summary.net_energy_cost_eur == -0.1


def test_negative_export_price_is_kept_as_a_negative_credit() -> None:
    summary = calculate_energy_summary(
        [
            HourlyEnergyPoint(
                timestamp=datetime(2026, 6, 15, 12),
                grid_import_kwh=1,
                grid_export_kwh=2,
                import_price_per_kwh=Decimal("0.20"),
                export_price_per_kwh=Decimal("-0.04"),
            )
        ],
        _sensor(export_entity="sensor.export_price", cap=True),
    )

    assert summary.import_cost_eur == 0.2
    assert summary.export_credit_eur == -0.08
    assert summary.net_energy_cost_eur == 0.28
