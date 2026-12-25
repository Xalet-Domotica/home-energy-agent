"""Deterministic gap, baseload, and EV findings."""

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from energy_advisor.config import TariffConfig, TariffPeriod
from energy_advisor.demo_data import DEMO_END, DEMO_ENTITIES, DEMO_START, DemoDataSource
from energy_advisor.engine.detectors import Finding, detect_findings
from energy_advisor.engine.metrics import HourlyEnergyPoint
from energy_advisor.ha_client import EntityStatus


def _flat(import_rate: float = 0.25, export_rate: float = 0.0) -> TariffConfig:
    return TariffConfig(
        kind="flat",
        import_rate_eur_per_kwh=import_rate,
        export_compensation_eur_per_kwh=export_rate,
    )


def _spain(export_rate: float = 0.05) -> TariffConfig:
    """Weekday 2.0TD windows: valle 0–7, llano shoulders, punta 10–13 and 18–21."""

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
        export_compensation_eur_per_kwh=export_rate,
    )


def _at(day: date, hour: int, **fields: float | None) -> HourlyEnergyPoint:
    return HourlyEnergyPoint(timestamp=datetime(day.year, day.month, day.day, hour), **fields)


def _overnight(
    import_by_day: dict[date, float],
    *,
    shoulders: float | None = None,
) -> list[HourlyEnergyPoint]:
    points: list[HourlyEnergyPoint] = []
    for day, value in import_by_day.items():
        for hour in (0, 1, 2, 3, 4, 5):
            reading = shoulders if shoulders is not None and hour in (0, 5) else value
            points.append(_at(day, hour, grid_import_kwh=reading))
    return points


def _status(entity_id: str, *, available: bool, state: str) -> EntityStatus:
    return EntityStatus(
        entity_id=entity_id,
        state=state,
        available=available,
        last_updated=datetime(2026, 6, 22),
        unit="kWh",
    )


def _by_code(findings: list[Finding]) -> dict[str, list[Finding]]:
    grouped: dict[str, list[Finding]] = {}
    for finding in findings:
        grouped.setdefault(finding.code, []).append(finding)
    return grouped


def test_clean_week_has_no_findings() -> None:
    start = datetime(2026, 6, 15)
    points: list[HourlyEnergyPoint] = []
    for offset in range(7 * 24):
        moment = start + timedelta(hours=offset)
        exporting = 10 <= moment.hour <= 16
        points.append(
            HourlyEnergyPoint(
                timestamp=moment,
                grid_import_kwh=0.2,
                grid_export_kwh=1.0 if exporting else 0.0,
                solar_production_kwh=2.0 if exporting else 0.0,
                battery_soc_pct=50,
                ev_charge_kwh=0.0,
            )
        )
    statuses = {
        entity_id: _status(entity_id, available=True, state="100.0")
        for entity_id in (
            "sensor.grid_import_kwh",
            "sensor.grid_export_kwh",
            "sensor.solar_production_kwh",
            "sensor.battery_soc",
            "sensor.ev_charger_kwh",
        )
    }

    assert detect_findings(points, _spain(), statuses) == []


def test_unavailable_sensors_are_flagged_and_available_ones_are_not() -> None:
    statuses = {
        "sensor.b": _status("sensor.b", available=False, state="unknown"),
        "sensor.a": _status("sensor.a", available=False, state="unavailable"),
        "sensor.ok": _status("sensor.ok", available=True, state="12"),
    }
    day = date(2026, 6, 15)

    findings = detect_findings([_at(day, 12, grid_import_kwh=1)], _flat(), statuses)

    assert [finding.code for finding in findings] == ["sensor_unavailable", "sensor_unavailable"]
    assert [finding.severity for finding in findings] == ["warning", "warning"]
    assert [finding.evidence for finding in findings] == [
        {"entity_id": "sensor.a", "state": "unavailable"},
        {"entity_id": "sensor.b", "state": "unknown"},
    ]
    assert [finding.estimated_impact_eur for finding in findings] == [None, None]
    assert findings[0].title == "sensor.a is unavailable"


def test_import_gaps_count_missing_hours_and_do_not_invent_zero() -> None:
    day = date(2026, 6, 15)
    points = [
        _at(day, 10, grid_import_kwh=1),
        _at(day, 11, grid_import_kwh=None),
        _at(day, 12, grid_import_kwh=None),
    ]

    findings = detect_findings(points, _flat())

    assert len(findings) == 1
    finding = findings[0]
    assert finding.code == "import_data_gaps"
    assert finding.severity == "high"
    assert finding.title == "Grid import is missing for 2 hours"
    assert finding.evidence == {"missing_hours": 2, "points_count": 3}
    assert finding.estimated_impact_eur is None


def test_overnight_baseline_needs_three_complete_nights() -> None:
    points = _overnight({date(2026, 6, 15): 0.2, date(2026, 6, 16): 2.0})

    assert detect_findings(points, _flat(0.10)) == []


def test_partial_overnight_does_not_move_the_baseline() -> None:
    points = _overnight(
        {date(2026, 6, 15): 0.2, date(2026, 6, 16): 0.2, date(2026, 6, 17): 0.2}
    )
    points.append(_at(date(2026, 6, 18), 1, grid_import_kwh=5))

    assert detect_findings(points, _flat(0.10)) == []


@pytest.mark.parametrize(
    ("quiet", "spiked"),
    [
        (1.0, 1.3),  # +0.3 kWh/h, but only +30%, below the 40% ratio
        (0.2, 0.4),  # double the baseline, but only +0.2 kWh/h, below the 0.3 gate
    ],
)
def test_overnight_spike_needs_both_thresholds(quiet: float, spiked: float) -> None:
    points = _overnight(
        {
            date(2026, 6, 15): quiet,
            date(2026, 6, 16): quiet,
            date(2026, 6, 17): quiet,
            date(2026, 6, 18): spiked,
        }
    )

    assert detect_findings(points, _flat(0.10)) == []


def test_overnight_baseload_spike_estimates_extra_cost() -> None:
    # Three quiet nights at 0.2 and one night at 0.5. Median is 0.2.
    # 0.5 is +150% and +0.3 kWh/h, so both gates trip.
    # Shoulders at hour 0 and hour 5 are 5 kWh and must not enter the average.
    # Excess is 0.3 kWh * 4 hours * 0.25 EUR = 0.30 EUR.
    points = _overnight(
        {
            date(2026, 6, 15): 0.2,
            date(2026, 6, 16): 0.2,
            date(2026, 6, 17): 0.2,
            date(2026, 6, 18): 0.5,
        },
        shoulders=5.0,
    )

    findings = detect_findings(points, _flat(0.25))

    assert len(findings) == 1
    finding = findings[0]
    assert finding.code == "high_overnight_baseload"
    assert finding.severity == "warning"
    assert finding.title == "Extra overnight electricity cost on 2026-06-18"
    assert finding.evidence["date"] == "2026-06-18"
    assert finding.evidence["overnight_avg_kwh"] == 0.5
    assert finding.evidence["baseline_median_kwh"] == 0.2
    assert finding.evidence["excess_kwh"] == 1.2
    assert finding.evidence["hours_observed"] == 4
    assert finding.evidence["impact_kind"] == "extra_cost"
    assert "not savings" in str(finding.evidence["note"])
    assert "EV charger" in str(finding.evidence["note"])
    assert finding.estimated_impact_eur == 0.3


def _madrid_hours(day: date) -> list[datetime]:
    madrid = ZoneInfo("Europe/Madrid")
    cursor = datetime(day.year, day.month, day.day, tzinfo=madrid)
    end = cursor + timedelta(days=1)
    hours: list[datetime] = []
    while cursor.astimezone(UTC) < end.astimezone(UTC):
        hours.append(cursor)
        cursor = (cursor.astimezone(UTC) + timedelta(hours=1)).astimezone(madrid)
    return hours


def test_fall_back_overnight_keeps_both_repeated_hours() -> None:
    # Madrid repeats 02:00 on 2026-10-25. Keeping only the second reading
    # would hide a 2.0 kWh first hour and miss the spike.
    tariff = TariffConfig(
        kind="tou",
        periods=[
            TariffPeriod(start_hour=0, end_hour=1, import_rate_eur_per_kwh=0.10),
            TariffPeriod(start_hour=2, end_hour=2, import_rate_eur_per_kwh=0.50),
            TariffPeriod(start_hour=3, end_hour=23, import_rate_eur_per_kwh=0.10),
        ],
        export_compensation_eur_per_kwh=0.0,
    )
    points: list[HourlyEnergyPoint] = []
    for day_number in (22, 23, 24, 25):
        for moment in _madrid_hours(date(2026, 10, day_number)):
            imported = 0.3
            if moment.hour in (1, 2, 3, 4):
                imported = 0.2
            if day_number == 25 and moment.hour == 2 and moment.fold == 0:
                imported = 2.0
            points.append(HourlyEnergyPoint(timestamp=moment, grid_import_kwh=imported))

    findings = detect_findings(points, tariff)

    assert len(findings) == 1
    finding = findings[0]
    assert finding.code == "high_overnight_baseload"
    assert finding.evidence["date"] == "2026-10-25"
    assert finding.evidence["overnight_avg_kwh"] == 0.56
    assert finding.evidence["baseline_median_kwh"] == 0.2
    assert finding.evidence["excess_kwh"] == 1.8
    assert finding.evidence["hours_observed"] == 5
    assert finding.evidence["impact_kind"] == "extra_cost"
    # Only the first 02:00 is above the 0.2 baseline: 1.8 kWh * 0.50 EUR.
    assert finding.estimated_impact_eur == 0.9


def test_fall_back_night_missing_one_repeated_hour_is_incomplete() -> None:
    points: list[HourlyEnergyPoint] = []
    for day_number in (22, 23, 24, 25):
        for moment in _madrid_hours(date(2026, 10, day_number)):
            if day_number == 25 and moment.hour == 2 and moment.fold == 0:
                points.append(HourlyEnergyPoint(timestamp=moment, grid_import_kwh=None))
                continue
            imported = 0.8 if day_number == 25 and moment.hour in (1, 2, 3, 4) else 0.2
            points.append(HourlyEnergyPoint(timestamp=moment, grid_import_kwh=imported))

    findings = detect_findings(points, _flat(0.25))
    assert [finding.code for finding in findings] == ["import_data_gaps"]

    absent: list[HourlyEnergyPoint] = []
    for day_number in (22, 23, 24, 25):
        for moment in _madrid_hours(date(2026, 10, day_number)):
            if day_number == 25 and moment.hour == 2 and moment.fold == 0:
                continue
            imported = 0.8 if day_number == 25 and moment.hour in (1, 2, 3, 4) else 0.2
            absent.append(HourlyEnergyPoint(timestamp=moment, grid_import_kwh=imported))
    assert detect_findings(absent, _flat(0.25)) == []


def test_spring_forward_night_missing_hour_two_is_incomplete() -> None:
    points = _overnight(
        {date(2026, 3, 26): 0.2, date(2026, 3, 27): 0.2, date(2026, 3, 28): 0.2}
    )
    madrid = ZoneInfo("Europe/Madrid")
    for hour in (0, 1, 3, 4, 5):
        points.append(
            HourlyEnergyPoint(
                timestamp=datetime(2026, 3, 29, hour, tzinfo=madrid),
                grid_import_kwh=5.0,
            )
        )

    assert detect_findings(points, _flat(0.10)) == []


def test_ev_expensive_hours_and_surplus_savings_are_exact() -> None:
    # Hour 3 is valle (0.08), the minimum, so it is not an expensive hour.
    # It still counts toward the surplus shift because 0.08 > 0.05 compensation.
    # Hour 19 charges 4 kWh but only 1 kWh is imported, so 1 kWh is grid-backed.
    day = date(2026, 6, 16)
    points = [
        _at(day, 3, grid_import_kwh=2, ev_charge_kwh=2, grid_export_kwh=0, solar_production_kwh=0),
        _at(
            day,
            12,
            grid_import_kwh=0.1,
            ev_charge_kwh=0,
            grid_export_kwh=10,
            solar_production_kwh=12,
        ),
        _at(day, 18, grid_import_kwh=4, ev_charge_kwh=4, grid_export_kwh=0, solar_production_kwh=0),
        _at(day, 19, grid_import_kwh=1, ev_charge_kwh=4, grid_export_kwh=0, solar_production_kwh=0),
    ]

    findings = detect_findings(points, _spain(0.05))

    assert [finding.code for finding in findings] == [
        "ev_charging_expensive_hours",
        "ev_charging_vs_surplus",
    ]
    expensive, surplus = findings
    assert expensive.severity == "info"
    assert expensive.evidence == {
        "grid_ev_kwh": 5.0,
        "min_import_rate_eur_per_kwh": 0.08,
        "hours": 2,
    }
    # 5 kWh * (0.18 - 0.08) = 0.50 EUR
    assert expensive.estimated_impact_eur == 0.5
    assert surplus.severity == "info"
    assert surplus.evidence == {
        "matched_kwh": 7.0,
        "export_kwh": 10.0,
        "export_compensation_eur_per_kwh": 0.05,
        "highest_import_rate_eur_per_kwh": 0.18,
    }
    # 4 kWh * 0.13 + 1 kWh * 0.13 + 2 kWh * 0.03 = 0.71 EUR
    assert surplus.estimated_impact_eur == 0.71


def test_flat_tariff_prices_ev_charging_against_export_only() -> None:
    day = date(2026, 6, 16)
    points = [
        _at(day, 18, grid_import_kwh=4, ev_charge_kwh=4, grid_export_kwh=0),
        _at(day, 12, grid_import_kwh=0, ev_charge_kwh=0, grid_export_kwh=4, solar_production_kwh=6),
    ]

    findings = detect_findings(points, _flat(0.20, export_rate=0.05))

    assert [finding.code for finding in findings] == ["ev_charging_vs_surplus"]
    assert findings[0].evidence["matched_kwh"] == 4
    assert findings[0].evidence["highest_import_rate_eur_per_kwh"] == 0.2
    # 4 kWh * (0.20 - 0.05) = 0.60 EUR
    assert findings[0].estimated_impact_eur == 0.6


def test_cheap_or_tiny_ev_charging_is_not_an_opportunity() -> None:
    day = date(2026, 6, 16)
    valle_only = [
        _at(day, 3, grid_import_kwh=5, ev_charge_kwh=5, grid_export_kwh=0),
    ]
    assert detect_findings(valle_only, _spain(0.08)) == []

    trickle = [
        _at(day, 18, grid_import_kwh=0.4, ev_charge_kwh=0.4, grid_export_kwh=0),
        _at(day, 12, grid_import_kwh=0, ev_charge_kwh=0, grid_export_kwh=2, solar_production_kwh=3),
    ]
    assert detect_findings(trickle, _spain(0.05)) == []


def test_demo_week_findings_match_the_scripted_issues() -> None:
    source = DemoDataSource()
    points = source.fetch_hourly_points(DEMO_START, DEMO_END, DEMO_ENTITIES)
    statuses = source.fetch_entity_statuses(DEMO_ENTITIES)

    findings = detect_findings(points, _spain(0.05), statuses)

    assert [finding.code for finding in findings] == [
        "sensor_unavailable",
        "import_data_gaps",
        "high_overnight_baseload",
        "ev_charging_expensive_hours",
        "ev_charging_vs_surplus",
    ]
    grouped = _by_code(findings)

    sensor = grouped["sensor_unavailable"][0]
    assert sensor.severity == "warning"
    assert sensor.evidence == {"entity_id": "sensor.battery_soc", "state": "unavailable"}
    assert sensor.estimated_impact_eur is None

    gap = grouped["import_data_gaps"][0]
    assert gap.severity == "high"
    assert gap.evidence == {"missing_hours": 4, "points_count": 168}
    assert gap.estimated_impact_eur is None

    # Median night is 0.2 kWh/h. The spike night is 0.8. Hours 1–4 are valle
    # at 0.08 EUR, so extra cost is 4 * 0.6 kWh * 0.08 = 0.192 EUR.
    spike = grouped["high_overnight_baseload"][0]
    assert spike.severity == "warning"
    assert spike.evidence["date"] == "2026-06-18"
    assert spike.evidence["overnight_avg_kwh"] == 0.8
    assert spike.evidence["baseline_median_kwh"] == 0.2
    assert spike.evidence["excess_kwh"] == 2.4
    assert spike.evidence["hours_observed"] == 4
    assert spike.evidence["impact_kind"] == "extra_cost"
    assert spike.estimated_impact_eur == 0.192

    # 9 kWh at punta 0.18 versus valle 0.08.
    expensive = grouped["ev_charging_expensive_hours"][0]
    assert expensive.evidence == {
        "grid_ev_kwh": 9.0,
        "min_import_rate_eur_per_kwh": 0.08,
        "hours": 3,
    }
    assert expensive.estimated_impact_eur == 0.9

    # 9 kWh matched against 63 kWh exported, compensation 0.05.
    # 9 * (0.18 - 0.05) = 1.17 EUR.
    surplus = grouped["ev_charging_vs_surplus"][0]
    assert surplus.evidence == {
        "matched_kwh": 9.0,
        "export_kwh": 63.0,
        "export_compensation_eur_per_kwh": 0.05,
        "highest_import_rate_eur_per_kwh": 0.18,
    }
    assert surplus.estimated_impact_eur == 1.17


def test_sensor_price_gaps_are_reported() -> None:
    from decimal import Decimal

    tariff = TariffConfig(kind="sensor", import_price_entity="sensor.electricity_price")
    points = [
        HourlyEnergyPoint(
            timestamp=datetime(2026, 6, 15, 0),
            grid_import_kwh=1,
            import_price_per_kwh=Decimal("0.18"),
        ),
        HourlyEnergyPoint(
            timestamp=datetime(2026, 6, 15, 1),
            grid_import_kwh=1,
            import_price_per_kwh=None,
        ),
    ]
    findings = detect_findings(points, tariff)
    gap = next(finding for finding in findings if finding.code == "price_data_gaps")
    assert gap.severity == "high"
    assert gap.evidence["entity_id"] == "sensor.electricity_price"
    assert gap.evidence["missing_hours"] == 1
    assert gap.estimated_impact_eur is None


def test_export_only_price_gap_names_the_export_sensor() -> None:
    from decimal import Decimal

    tariff = TariffConfig(
        kind="sensor",
        import_price_entity="sensor.electricity_price",
        export_price_entity="sensor.export_price",
    )
    points = [
        HourlyEnergyPoint(
            timestamp=datetime(2026, 6, 15, 12),
            grid_import_kwh=1,
            grid_export_kwh=2,
            import_price_per_kwh=Decimal("0.18"),
            export_price_per_kwh=None,
        )
    ]
    findings = detect_findings(points, tariff)
    gap = next(finding for finding in findings if finding.code == "price_data_gaps")
    assert gap.evidence["entity_id"] == "sensor.export_price"


def test_overnight_ev_charging_is_not_flagged_as_baseload() -> None:
    points: list[HourlyEnergyPoint] = []
    for day_number in (15, 16, 17, 18):
        day = date(2026, 6, day_number)
        for hour in (0, 1, 2, 3, 4, 5):
            imported = 0.2
            ev = 0.0
            if hour in (1, 2, 3, 4) and day_number == 18:
                imported = 1.8
                ev = 1.6
            points.append(_at(day, hour, grid_import_kwh=imported, ev_charge_kwh=ev))

    findings = detect_findings(points, _flat(0.10))
    codes = [finding.code for finding in findings]
    assert "high_overnight_baseload" not in codes
    assert "overnight_ev_charging" in codes
    ev_finding = next(finding for finding in findings if finding.code == "overnight_ev_charging")
    assert ev_finding.evidence["date"] == "2026-06-18"
    assert ev_finding.evidence["overnight_ev_kwh"] == 6.4
    assert "not savings" in str(ev_finding.evidence["note"])


def test_unexplained_overnight_spike_still_flags_when_ev_is_idle() -> None:
    points: list[HourlyEnergyPoint] = []
    for day_number in (15, 16, 17, 18):
        day = date(2026, 6, day_number)
        for hour in (0, 1, 2, 3, 4, 5):
            imported = 0.5 if day_number == 18 and hour in (1, 2, 3, 4) else 0.2
            points.append(_at(day, hour, grid_import_kwh=imported, ev_charge_kwh=0.0))

    findings = detect_findings(points, _flat(0.25))
    assert [finding.code for finding in findings] == ["high_overnight_baseload"]
    note = str(findings[0].evidence["note"])
    assert "does not explain" in note
    assert "water heater or heat pump" in note
    assert "EV charger, water heater" not in note
