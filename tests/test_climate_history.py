"""``fetch_climate_history``: collapsing, raw cap, time budget and the demo week."""

import subprocess
import sys
import threading
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import pytest

from energy_advisor import ha_client
from energy_advisor.demo_data import (
    DEMO_END,
    DEMO_START,
    DemoDataSource,
    demo_home_inventory,
)
from energy_advisor.ha_client import (
    ClimateHistory,
    ClimateHistorySource,
    EnergyDataSource,
    HistoryTimeoutError,
    HomeAssistantClient,
    HomeAssistantError,
)

PLUS_2 = timezone(timedelta(hours=2))
START = datetime(2026, 6, 15, tzinfo=PLUS_2)
END = START + timedelta(days=7)
T0 = "climate.t0"


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> HomeAssistantClient:
    return HomeAssistantClient("http://ha.local:8123", "test-token", httpx.MockTransport(handler))


def _serving(*groups: list[dict[str, Any]]) -> HomeAssistantClient:
    return _client(lambda request: httpx.Response(200, json=list(groups)))


def _row(
    minute: float,
    state: str = "heat",
    action: str | None = "idle",
    setpoint: float | None = 20.0,
    entity_id: str = T0,
    **extra: object,
) -> dict[str, Any]:
    attributes: dict[str, object] = dict(extra)
    if action is not None:
        attributes["hvac_action"] = action
    if setpoint is not None:
        attributes["temperature"] = setpoint
    return {
        "entity_id": entity_id,
        "state": state,
        "last_updated": (START + timedelta(minutes=minute)).isoformat(),
        "attributes": attributes,
    }


def _minutes(history: ClimateHistory) -> list[float]:
    return [(item.at - START).total_seconds() / 60 for item in history.transitions]


def test_one_full_row_get_for_only_the_requested_ids() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=[[_row(0)], [_row(0, entity_id="climate.other")]])

    with _client(handler) as client:
        assert isinstance(client, ClimateHistorySource)
        result = client.fetch_climate_history(START, END, [T0, T0, "", "climate.t1"])

    assert [request.method for request in seen] == ["GET"]
    assert seen[0].url.path.startswith("/api/history/period/")
    assert dict(seen[0].url.params) == {
        "filter_entity_id": "climate.t0,climate.t1",
        "end_time": END.isoformat(),
    }
    assert set(result) == {T0, "climate.t1"}
    assert result["climate.t1"] == ClimateHistory()


def test_many_rows_collapse_to_the_transitions() -> None:
    rows = [
        _row(
            index * 2.5,
            action="heating" if (index // 72) % 2 else "idle",
            current_temperature=18 + index % 30 / 10,
        )
        for index in range(3600)
    ]

    history = _serving(rows).fetch_climate_history(START, END, [T0])[T0]

    assert history.truncated_before is None
    assert _minutes(history) == [index * 2.5 for index in range(0, 3600, 72)]
    assert [item.hvac_action for item in history.transitions] == ["idle", "heating"] * 25


def test_every_change_is_kept_including_missing_and_unavailable() -> None:
    rows = [
        _row(0),
        _row(1),
        _row(2, setpoint=21.0),
        _row(3, setpoint=None),
        _row(4, action=None, setpoint=None),
        _row(5, state="unavailable", action=None, setpoint=None),
        _row(6, state="unavailable", action=None, setpoint=None),
        _row(7, state="off", action=None, setpoint=None),
        _row(8),
    ]

    history = _serving(rows).fetch_climate_history(START, END, [T0])[T0]

    assert _minutes(history) == [0, 2, 3, 4, 5, 7, 8]
    assert [item.state for item in history.transitions][4:6] == ["unavailable", "off"]
    assert history.transitions[2].setpoint is None
    assert history.transitions[3].hvac_action is None


def test_unordered_rows_are_sorted_before_collapsing() -> None:
    rows = [_row(30), _row(0), _row(20, action="heating"), _row(10, action="heating")]

    history = _serving(rows).fetch_climate_history(START, END, [T0])[T0]

    assert _minutes(history) == [0, 10, 30]


def test_timestamps_follow_the_caller_zone() -> None:
    row = _row(0)
    row["last_updated"] = "2026-06-14T22:00:00Z"

    history = _serving([row]).fetch_climate_history(START, END, [T0])[T0]

    assert history.transitions[0].at.isoformat() == "2026-06-15T00:00:00+02:00"


def test_private_attributes_and_states_are_dropped() -> None:
    row = _row(0, state="Alex Exemplar", action="at Exemplar Lane", friendly_name="Alex")

    history = _serving([row]).fetch_climate_history(START, END, [T0])[T0]

    assert "Exemplar" not in repr(history)
    assert "Alex" not in repr(history)


def test_the_raw_cap_applies_per_entity_before_collapsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ha_client, "CLIMATE_HISTORY_ROW_CAP", 4)
    capped = [_row(minute) for minute in range(6)]
    exact = [_row(minute, entity_id="climate.t1") for minute in range(4)]

    result = _serving(capped[::-1], exact).fetch_climate_history(START, END, [T0, "climate.t1"])

    # The two oldest rows are gone, so nothing is claimed before minute 2.
    assert result[T0].truncated_before == START + timedelta(minutes=2)
    assert _minutes(result[T0]) == [2]
    assert result["climate.t1"].truncated_before is None
    assert _minutes(result["climate.t1"]) == [0]


def test_limits_are_ten_thousand_rows_and_ten_seconds() -> None:
    assert ha_client.CLIMATE_HISTORY_ROW_CAP == 10_000
    assert ha_client.CLIMATE_HISTORY_TIMEOUT_S == 10.0


def test_the_budget_covers_the_whole_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ha_client, "CLIMATE_HISTORY_TIMEOUT_S", 0.05)
    release = threading.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        # No socket operation times out here; only the total budget can end this.
        release.wait(5)
        return httpx.Response(200, json=[])

    try:
        with pytest.raises(HistoryTimeoutError, match="exceeded"):
            _client(handler).fetch_climate_history(START, END, [T0])
    finally:
        release.set()


@pytest.mark.parametrize(
    ("error", "expected"),
    [(httpx.ReadTimeout, HistoryTimeoutError), (httpx.ConnectError, HomeAssistantError)],
)
def test_transport_errors_are_catchable(
    error: type[httpx.TransportError], expected: type[HomeAssistantError]
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise error("boom", request=request)

    with pytest.raises(expected):
        _client(handler).fetch_climate_history(START, END, [T0])


def test_http_errors_are_raised() -> None:
    client = _client(lambda request: httpx.Response(500))

    with pytest.raises(HomeAssistantError, match="HTTP 500"):
        client.fetch_climate_history(START, END, [T0])


def test_nothing_to_read_sends_no_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    client = _client(handler)

    assert client.fetch_climate_history(START, END, []) == {}
    assert client.fetch_climate_history(END, START, [T0]) == {T0: ClimateHistory()}


def test_demo_history_matches_the_demo_thermostat() -> None:
    source = DemoDataSource()
    assert isinstance(source, ClimateHistorySource)
    [entity] = [e for e in demo_home_inventory().entities if e.entity_id.startswith("climate.")]

    result = source.fetch_climate_history(DEMO_START, DEMO_END, [entity.entity_id, "climate.x"])

    history = result[entity.entity_id]
    assert result["climate.x"] == ClimateHistory()
    assert history == source.fetch_climate_history(DEMO_START, DEMO_END, [entity.entity_id])[
        entity.entity_id
    ]
    assert history.truncated_before is None
    assert len(history.transitions) == 7 * 6
    last = history.transitions[-1]
    assert (last.state, last.hvac_action, last.setpoint) == ("heat", "heating", 21.0)


def test_demo_history_opens_with_the_state_at_start() -> None:
    start = DEMO_START + timedelta(days=1, hours=3)

    history = DemoDataSource().fetch_climate_history(
        start, start + timedelta(hours=2), ["climate.living_room"]
    )["climate.living_room"]

    assert [(item.at, item.hvac_action) for item in history.transitions] == [
        (start, "heating"),
        (start + timedelta(hours=1), "idle"),
    ]


def test_climate_history_is_optional_for_data_sources() -> None:
    assert not hasattr(EnergyDataSource, "fetch_climate_history")


@pytest.mark.parametrize(
    "module", ["energy_advisor.ha_client", "energy_advisor.inventory.privacy"]
)
def test_modules_import_first_without_a_cycle(module: str) -> None:
    subprocess.run([sys.executable, "-c", f"import {module}"], check=True)
