"""``engine.thermal``: window, runtime math, the two heating detectors and the summary."""

from datetime import UTC, date, datetime, time, timedelta, tzinfo
from zoneinfo import ZoneInfo

import httpx
import pytest

from energy_advisor.demo_data import DEMO_END, DemoDataSource
from energy_advisor.engine.detectors import Finding
from energy_advisor.engine.thermal import (
    ClimateFeatures,
    climate_window,
    detect_thermal_findings,
    summarize_climate,
)
from energy_advisor.ha_client import ClimateHistory, ClimateTransition, HomeAssistantClient

NOW = datetime(2026, 1, 12, 10, 30)
FIRST = date(2026, 1, 5)
T0 = "climate.t0"
MADRID = ZoneInfo("Europe/Madrid")


def _at(day: int, hour: int, minute: int = 0, zone: tzinfo | None = None) -> datetime:
    return datetime.combine(FIRST + timedelta(days=day), time(hour, minute), zone)


def _step(
    at: datetime,
    action: str | None = "idle",
    setpoint: float | None = 20.0,
    state: str = "heat",
) -> ClimateTransition:
    return ClimateTransition(at, state, action, setpoint)


def _history(*steps: ClimateTransition) -> ClimateHistory:
    """Idle at 20 °C from the window start, then ``steps``."""
    return ClimateHistory(tuple(sorted((_step(_at(0, 0)), *steps), key=lambda item: item.at)))


def _nights(count: int, minutes: int, setpoint: float = 20.0) -> list[ClimateTransition]:
    """Heat for ``minutes`` from 01:00 on the mornings after nights 0..count-1."""
    steps: list[ClimateTransition] = []
    for day in range(1, count + 1):
        steps.append(_step(_at(day, 1), "heating", setpoint))
        steps.append(_step(_at(day, 1) + timedelta(minutes=minutes), setpoint=setpoint))
    return steps


def _days(count: int, minutes: int, setpoint: float) -> list[ClimateTransition]:
    steps: list[ClimateTransition] = []
    for day in range(count):
        steps.append(_step(_at(day, 9), setpoint=setpoint))
        steps.append(_step(_at(day, 9) + timedelta(minutes=minutes)))
    return steps


def _find(history: ClimateHistory, now: datetime = NOW) -> dict[str, Finding]:
    return {item.code: item for item in detect_thermal_findings({T0: history}, now)}


def _summary(history: ClimateHistory, now: datetime = NOW) -> ClimateFeatures:
    [summary] = summarize_climate({T0: history}, now)
    return summary


def test_window_is_the_last_seven_complete_local_days() -> None:
    assert climate_window(NOW) == (_at(0, 0), _at(7, 0))
    assert climate_window(NOW.replace(tzinfo=MADRID)) == (
        _at(0, 0, zone=MADRID),
        _at(7, 0, zone=MADRID),
    )


def test_seven_days_and_six_nights_are_covered() -> None:
    summary = _summary(_history())

    assert (summary.days_covered, summary.nights_covered) == (7, 6)


def test_a_night_belongs_to_its_start_date_and_must_fit_the_window() -> None:
    # Only the 23:00-07:00 halves that fall outside a complete night heat here.
    history = _history(
        _step(_at(0, 0), "heating"),
        _step(_at(0, 7)),
        _step(_at(6, 23), "heating"),
    )

    assert _summary(history).night_heating_hours == 0


def test_overnight_heating_at_both_limits() -> None:
    finding = _find(_history(*_nights(3, 90, setpoint=18.0)))["overnight_heating"]

    assert finding.evidence == {
        "entity_id": T0,
        "heating_nights": 3,
        "known_nights": 6,
        "heating_hours": 4.5,
        "median_day_setpoint_c": 18.0,
        "median_night_setpoint_c": 18.0,
        "median_evening_setpoint_c": 18.0,
        "min_setpoint_23_07_c": 18.0,
        "min_setpoint_07_c": 18.0,
    }
    assert finding.title == "climate.t0 heated on 3 of 6 nights"
    assert finding.estimated_impact_eur is None


@pytest.mark.parametrize(("count", "minutes"), [(3, 89), (2, 90), (2, 480)])
def test_overnight_heating_below_a_limit(count: int, minutes: int) -> None:
    assert "overnight_heating" not in _find(_history(*_nights(count, minutes)))


def test_preheating_is_runtime_and_the_mode_alone_is_not() -> None:
    preheating = [
        _step(item.at, "preheating" if item.hvac_action == "heating" else "idle")
        for item in _nights(3, 90)
    ]
    assert "overnight_heating" in _find(_history(*preheating))

    idle = _history(_step(_at(0, 0), "defrosting"))
    assert _summary(idle).night_heating_hours == 0
    assert _find(idle) == {}


@pytest.mark.parametrize(
    ("action", "state"), [(None, "heat"), ("heating", "unavailable"), ("heating", "unknown")]
)
def test_unknown_time_is_not_counted(action: str | None, state: str) -> None:
    history = ClimateHistory((_step(_at(0, 0), action, state=state),))
    summary = _summary(history)

    assert (summary.days_covered, summary.nights_covered) == (0, 0)
    assert (summary.day_heating_hours, summary.night_heating_hours) == (0, 0)
    assert "overnight_heating" not in _find(history)


@pytest.mark.parametrize(("gap_minutes", "nights"), [(96, 3), (97, 2)])
def test_a_night_needs_eighty_percent_known(gap_minutes: int, nights: int) -> None:
    gap = [
        _step(_at(1, 3), None),
        _step(_at(1, 3) + timedelta(minutes=gap_minutes)),
    ]
    history = _history(*_nights(3, 90), *gap)

    assert _summary(history).nights_covered == 3 + nights
    assert ("overnight_heating" in _find(history)) is (nights == 3)


def test_nothing_is_known_before_the_first_transition() -> None:
    history = ClimateHistory((_step(_at(3, 0), "heating"),))
    summary = _summary(history)

    # The last transition holds to the window end.
    assert (summary.days_covered, summary.nights_covered) == (4, 4)
    assert (summary.day_heating_hours, summary.night_heating_hours) == (64, 31)


def test_truncated_time_is_unknown() -> None:
    history = _history(_step(_at(0, 1), "heating"))
    truncated = ClimateHistory(history.transitions, truncated_before=_at(5, 0))

    assert _summary(history).days_covered == 7
    assert _summary(truncated).days_covered == 2
    assert _summary(truncated).nights_covered == 2
    assert "overnight_heating" not in _find(truncated)


def test_transitions_outside_the_window_are_clipped() -> None:
    history = ClimateHistory(
        (_step(_at(-3, 0), "heating"), _step(_at(0, 8)), _step(_at(9, 0), "heating"))
    )

    assert _summary(history).day_heating_hours == 1


def test_high_setpoint_at_both_limits() -> None:
    finding = _find(_history(*_days(3, 120, 21.5)))["high_daytime_setpoint"]

    assert finding.evidence == {
        "entity_id": T0,
        "high_days": 3,
        "known_days": 7,
        "high_hours": 6.0,
        "median_setpoint_c": 21.5,
        "action_known_days": 7,
        "median_evening_setpoint_c": 20.0,
        "min_setpoint_09_17_c": 20.0,
        "min_setpoint_17_23_c": 20.0,
    }
    assert finding.title == "climate.t0 was set to 21.5 °C by day on 3 days"
    assert finding.estimated_impact_eur is None


@pytest.mark.parametrize(
    ("count", "minutes", "setpoint"), [(3, 119, 21.5), (2, 120, 21.5), (3, 120, 21.4)]
)
def test_high_setpoint_below_a_limit(count: int, minutes: int, setpoint: float) -> None:
    assert _find(_history(*_days(count, minutes, setpoint))) == {}


def test_a_high_setpoint_counts_only_by_day_in_heat_mode() -> None:
    cooling = [_step(item.at, setpoint=item.setpoint, state="cool") for item in _days(3, 300, 24.0)]
    assert _find(_history(*cooling)) == {}

    night = _history(
        _step(_at(0, 0), setpoint=23.0),
        *[
            step
            for day in range(7)
            for step in (_step(_at(day, 7)), _step(_at(day, 23), setpoint=23.0))
        ],
    )
    assert _find(night) == {}


def test_setpoint_coverage_does_not_need_hvac_action() -> None:
    history = ClimateHistory((_step(_at(0, 0), None, 22.0),))

    assert _find(history)["high_daytime_setpoint"].evidence["action_known_days"] == 0


@pytest.mark.parametrize("setpoint", [68.0, 35.5, 4.5, 0.0, float("nan"), None])
def test_fahrenheit_and_implausible_setpoints_give_no_setpoint(setpoint: float | None) -> None:
    history = _history(_step(_at(0, 0), setpoint=setpoint), *_nights(3, 90, setpoint=setpoint))
    findings = _find(history)

    assert set(findings) == {"overnight_heating"}
    assert not any("setpoint" in key for key in findings["overnight_heating"].evidence)
    assert _summary(history).median_day_setpoint_c is None


def test_medians_are_time_weighted_and_rounded_to_half_degrees() -> None:
    steps = [
        step
        for day in range(7)
        for step in (
            _step(_at(day, 7), setpoint=19.0),
            _step(_at(day, 8), setpoint=21.7),  # 15 of the 16 day hours
            _step(_at(day, 23), setpoint=17.2),
        )
    ]
    summary = _summary(_history(*steps))

    assert summary.median_day_setpoint_c == 21.5
    assert summary.median_night_setpoint_c == 17.0


def test_an_even_split_takes_the_midpoint() -> None:
    steps = [
        step
        for day in range(7)
        for step in (_step(_at(day, 7), setpoint=19.0), _step(_at(day, 15), setpoint=21.0))
    ]

    assert _summary(_history(*steps)).median_day_setpoint_c == 20.0


@pytest.mark.parametrize(
    ("now", "hours"),
    [(datetime(2026, 3, 30, 12), 47.0), (datetime(2026, 10, 26, 12), 49.0)],
)
def test_daylight_saving_nights_use_elapsed_time(now: datetime, hours: float) -> None:
    now = now.replace(tzinfo=MADRID)
    start, _ = climate_window(now)
    # Heating throughout; the clocks change in the last of the six nights.
    history = ClimateHistory((_step(start, "heating"),))

    assert _summary(history, now).night_heating_hours == hours
    assert _find(history, now)["overnight_heating"].evidence["heating_hours"] == hours


def test_daylight_saving_runtime_compares_instants() -> None:
    now = datetime(2026, 10, 26, 12, tzinfo=MADRID)
    start, _ = climate_window(now)
    first = datetime(2026, 10, 25, 2, 30, tzinfo=MADRID)  # 00:30 UTC
    second = datetime(2026, 10, 25, 2, 0, fold=1, tzinfo=MADRID)  # 01:00 UTC
    history = ClimateHistory((_step(start), _step(first, "heating"), _step(second)))

    assert _summary(history, now).night_heating_hours == 0.5
    in_utc = ClimateHistory(
        tuple(_step(item.at.astimezone(UTC), item.hvac_action) for item in history.transitions)
    )
    assert _summary(in_utc, now) == _summary(history, now)


def test_output_is_ordered_by_code_then_entity() -> None:
    history = _history(*_nights(3, 90), *_days(3, 120, 22.0))
    histories = {"climate.b": history, "climate.a": history, "climate.empty": ClimateHistory()}

    findings = detect_thermal_findings(histories, NOW)

    assert [(item.code, item.evidence["entity_id"]) for item in findings] == [
        ("overnight_heating", "climate.a"),
        ("overnight_heating", "climate.b"),
        ("high_daytime_setpoint", "climate.a"),
        ("high_daytime_setpoint", "climate.b"),
    ]
    assert [item.entity_id for item in summarize_climate(histories, NOW)] == [
        "climate.a",
        "climate.b",
        "climate.empty",
    ]


def test_demo_week() -> None:
    start, end = climate_window(DEMO_END)
    histories = DemoDataSource().fetch_climate_history(start, end, ["climate.living_room"])

    [finding] = detect_thermal_findings(histories, DEMO_END)
    [summary] = summarize_climate(histories, DEMO_END)

    assert finding.code == "overnight_heating"
    assert finding.evidence["heating_hours"] == 18.0
    assert (summary.day_heating_hours, summary.night_heating_hours) == (49.0, 18.0)


def test_3600_rows_give_the_same_runtimes_collapsed_or_not() -> None:
    start = _at(0, 0, zone=UTC)
    now = NOW.replace(tzinfo=UTC)
    rows = [
        (
            start + timedelta(seconds=index * 168),
            "heating" if (index // 72) % 2 else "idle",
            22.0 if (index // 144) % 2 else 20.0,
        )
        for index in range(3600)
    ]
    payload = [
        {
            "entity_id": T0,
            "state": "heat",
            "last_updated": at.isoformat(),
            "attributes": {
                "hvac_action": action,
                "temperature": setpoint,
                "current_temperature": 18 + index % 30 / 10,
            },
        }
        for index, (at, action, setpoint) in enumerate(rows)
    ]
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=[payload]))
    with HomeAssistantClient("http://ha.local:8123", "test-token", transport) as client:
        collapsed = client.fetch_climate_history(*climate_window(now), [T0])[T0]
    raw = ClimateHistory(tuple(_step(at, action, setpoint) for at, action, setpoint in rows))

    assert len(collapsed.transitions) == 50
    assert collapsed.truncated_before is None
    assert _summary(collapsed, now) == _summary(raw, now)
    assert _summary(raw, now).day_heating_hours > 0
    findings = detect_thermal_findings({T0: collapsed}, now)
    assert findings == detect_thermal_findings({T0: raw}, now)
    assert {item.code for item in findings} == {"overnight_heating", "high_daytime_setpoint"}
