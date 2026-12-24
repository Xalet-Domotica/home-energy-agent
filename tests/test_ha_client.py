"""Read-only Home Assistant client and the deterministic demo week."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import httpx
import pytest

from energy_advisor.config import EntityMapping
from energy_advisor.demo_data import DEMO_END, DEMO_ENTITIES, DEMO_START, DemoDataSource
from energy_advisor.engine.metrics import HourlyEnergyPoint
from energy_advisor.ha_client import (
    EnergyDataSource,
    HomeAssistantClient,
    HomeAssistantError,
)

PLUS_2 = timezone(timedelta(hours=2))


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> HomeAssistantClient:
    return HomeAssistantClient("http://ha.local:8123", "test-token", httpx.MockTransport(handler))


def _state_payload(entity_id: str, state: str, unit: str | None) -> dict[str, object]:
    payload: dict[str, object] = {
        "entity_id": entity_id,
        "state": state,
        "last_updated": "2026-06-15T12:00:00+00:00",
    }
    if unit is not None:
        payload["attributes"] = {"unit_of_measurement": unit}
    return payload


def _history(entity_id: str, rows: list[tuple[str, str]]) -> list[list[dict[str, object]]]:
    return [
        [
            {
                "entity_id": entity_id,
                "state": state,
                "last_updated": timestamp,
                "attributes": {"unit_of_measurement": "kWh"},
            }
            for timestamp, state in rows
        ]
    ]


def _grid(entity_id: str = "sensor.grid_import_kwh") -> EntityMapping:
    return EntityMapping(grid_import=entity_id)


def test_requests_are_get_with_a_bearer_token() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.startswith("/api/states/"):
            return httpx.Response(200, json=_state_payload("sensor.grid_import_kwh", "10.5", "kWh"))
        if request.url.path.startswith("/api/history/period/"):
            body = _history(
                "sensor.grid_import_kwh",
                [("2026-06-15T00:00:00", "1"), ("2026-06-15T01:00:00", "1")],
            )
            return httpx.Response(200, json=body)
        raise AssertionError(f"unexpected path {request.url.path}")

    entities = _grid()
    with _client(handler) as client:
        assert isinstance(client, EnergyDataSource)
        statuses = client.fetch_entity_statuses(entities)
        points = client.fetch_hourly_points(
            datetime(2026, 6, 15),
            datetime(2026, 6, 15, 1),
            entities,
        )

    status = statuses["sensor.grid_import_kwh"]
    assert status.state == "10.5"
    assert status.available is True
    assert status.unit == "kWh"
    assert status.last_updated == datetime(2026, 6, 15, 12, tzinfo=UTC)
    assert len(points) == 1
    assert points[0].grid_import_kwh == 0.0

    assert [request.method for request in seen] == ["GET", "GET"]
    assert [request.headers["Authorization"] for request in seen] == [
        "Bearer test-token",
        "Bearer test-token",
    ]
    assert seen[0].url.path == "/api/states/sensor.grid_import_kwh"
    assert seen[1].url.path.startswith("/api/history/period/")
    assert seen[1].url.params["filter_entity_id"] == "sensor.grid_import_kwh"
    assert seen[1].url.params["end_time"] == "2026-06-15T01:00:00"
    assert all("/api/services" not in str(request.url) for request in seen)
    assert all("%252B" not in request.url.raw_path.decode() for request in seen)


def test_unknown_status_is_unavailable_and_a_blank_unit_is_omitted() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        entity_id = request.url.path.rsplit("/", 1)[-1]
        if entity_id == "sensor.battery_soc":
            return httpx.Response(200, json=_state_payload(entity_id, "unknown", "%"))
        return httpx.Response(200, json=_state_payload(entity_id, "unavailable", None))

    entities = EntityMapping(grid_import="sensor.grid_import_kwh", battery_soc="sensor.battery_soc")
    with _client(handler) as client:
        statuses = client.fetch_entity_statuses(entities)

    grid = statuses["sensor.grid_import_kwh"]
    battery = statuses["sensor.battery_soc"]
    assert grid.available is False
    assert grid.state == "unavailable"
    assert grid.unit is None
    assert battery.available is False
    assert battery.state == "unknown"
    assert battery.unit == "%"


def test_unavailable_unknown_empty_and_text_are_missing_not_zero() -> None:
    # Hours 0–3 have no numeric pair, so they stay None. Hour 4 is a flat
    # meter between two real readings and is a genuine 0.
    rows = [
        ("2026-06-15T00:00:00", "unavailable"),
        ("2026-06-15T01:00:00", "unknown"),
        ("2026-06-15T02:00:00", ""),
        ("2026-06-15T03:00:00", "n/a"),
        ("2026-06-15T04:00:00", "5"),
        ("2026-06-15T05:00:00", "5"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        return httpx.Response(200, json=_history("sensor.grid_import_kwh", rows))

    with _client(handler) as client:
        points = client.fetch_hourly_points(
            datetime(2026, 6, 15),
            datetime(2026, 6, 15, 5),
            _grid(),
        )

    assert [point.grid_import_kwh for point in points] == [None, None, None, None, 0.0]


def test_hourly_deltas_skip_meter_resets_and_keep_real_zeros() -> None:
    # 00:00 100
    # 01:00 101.5   hour 0: +1.5
    # 02:00 10      hour 1: reset, skipped -> None
    # 03:00 12      hour 2: +2
    # 04:00 12      hour 3: flat meter -> 0, not a gap
    # 05:00 12.5    hour 4: +0.5
    # 05:30 3       hour 5: reset, then +0.25 recovered by 06:00
    # 05:45 3.25
    # 06:00 3.25
    rows = [
        ("2026-06-15T00:00:00", "100"),
        ("2026-06-15T01:00:00", "101.5"),
        ("2026-06-15T02:00:00", "10"),
        ("2026-06-15T03:00:00", "12"),
        ("2026-06-15T04:00:00", "12"),
        ("2026-06-15T05:00:00", "12.5"),
        ("2026-06-15T05:30:00", "3"),
        ("2026-06-15T05:45:00", "3.25"),
        ("2026-06-15T06:00:00", "3.25"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.startswith("/api/history/period/")
        return httpx.Response(200, json=_history("sensor.grid_import_kwh", rows))

    with _client(handler) as client:
        points = client.fetch_hourly_points(
            datetime(2026, 6, 15),
            datetime(2026, 6, 15, 6),
            _grid(),
        )

    assert [point.grid_import_kwh for point in points] == [1.5, None, 2.0, 0.0, 0.5, 0.25]
    assert all(value is None or value >= 0 for value in (point.grid_import_kwh for point in points))


def test_battery_soc_is_the_hourly_level_in_range() -> None:
    # Last reading at or before the end of each hour. 100.1 and unavailable
    # are missing. A missing import history stays None rather than 0.
    rows = [
        ("2026-06-15T00:00:00+00:00", "0"),
        ("2026-06-15T01:30:00+00:00", "55.5"),
        ("2026-06-15T03:00:00+00:00", "100"),
        ("2026-06-15T03:30:00+00:00", "100.1"),
        ("2026-06-15T04:00:00Z", "unavailable"),
    ]
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.params["filter_entity_id"])
        return httpx.Response(200, json=_history("sensor.battery_soc", rows))

    entities = EntityMapping(grid_import="sensor.grid_import_kwh", battery_soc="sensor.battery_soc")
    with _client(handler) as client:
        points = client.fetch_hourly_points(
            datetime(2026, 6, 15, tzinfo=UTC),
            datetime(2026, 6, 15, 6, tzinfo=UTC),
            entities,
        )

    assert seen == ["sensor.grid_import_kwh,sensor.battery_soc"]
    assert [point.battery_soc_pct for point in points] == [0.0, 55.5, 100.0, None, None, None]
    assert all(point.grid_import_kwh is None for point in points)


def test_aware_window_buckets_in_the_caller_timezone() -> None:
    # 2026-06-14 22:00 UTC is 2026-06-15 00:00 at UTC+2. The point hour must be
    # the caller's local hour, not the UTC wall clock (both are the same instant).
    rows = [
        ("2026-06-14T22:00:00+00:00", "50"),
        ("2026-06-14T23:00:00+00:00", "50.75"),
        ("2026-06-15T00:00:00Z", "52"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_history("sensor.grid_import_kwh", rows))

    start = datetime(2026, 6, 15, 0, tzinfo=PLUS_2)
    with _client(handler) as client:
        points = client.fetch_hourly_points(start, start + timedelta(hours=2), _grid())

    assert [point.timestamp.hour for point in points] == [0, 1]
    assert all(point.timestamp.utcoffset() == timedelta(hours=2) for point in points)
    assert [point.grid_import_kwh for point in points] == [0.75, 1.25]


def test_dst_days_keep_every_real_hour_and_skip_the_missing_one() -> None:
    madrid = ZoneInfo("Europe/Madrid")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.startswith("/api/history/period/")
        return httpx.Response(200, json=[])

    fall_start = datetime(2026, 10, 25, tzinfo=madrid)
    fall_end = datetime(2026, 10, 26, tzinfo=madrid)
    spring_start = datetime(2026, 3, 29, tzinfo=madrid)
    spring_end = datetime(2026, 3, 30, tzinfo=madrid)
    with _client(handler) as client:
        fall = client.fetch_hourly_points(fall_start, fall_end, _grid())
        spring = client.fetch_hourly_points(spring_start, spring_end, _grid())

    assert len(fall) == 25
    assert len({point.timestamp.astimezone(UTC) for point in fall}) == 25
    assert [point.timestamp.hour for point in fall].count(2) == 2
    assert len(spring) == 23
    assert 2 not in [point.timestamp.hour for point in spring]


def test_fall_back_hours_are_ordered_by_utc_instant() -> None:
    # Madrid repeats 02:00 on 2026-10-25. Wall-clock comparison treats those
    # two instants as equal, which mis-assigns a steadily rising counter.
    madrid = ZoneInfo("Europe/Madrid")
    rows = [
        ("2026-10-25T01:00:00+02:00", "10"),
        ("2026-10-25T02:00:00+02:00", "11"),
        ("2026-10-25T02:00:00+01:00", "12"),
        ("2026-10-25T03:00:00+01:00", "13"),
        ("2026-10-25T01:30:00+02:00", "40"),
        ("2026-10-25T02:30:00+02:00", "55"),
        ("2026-10-25T02:30:00+01:00", "70"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        battery = [
            ("2026-10-25T01:30:00+02:00", "40"),
            ("2026-10-25T02:30:00+02:00", "55"),
            ("2026-10-25T02:30:00+01:00", "70"),
        ]
        return httpx.Response(
            200,
            json=_history("sensor.grid_import_kwh", rows[:4])
            + _history("sensor.battery_soc", battery),
        )

    entities = EntityMapping(
        grid_import="sensor.grid_import_kwh",
        battery_soc="sensor.battery_soc",
    )
    start = datetime(2026, 10, 25, 1, tzinfo=madrid)
    end = datetime(2026, 10, 25, 3, tzinfo=madrid)
    with _client(handler) as client:
        points = client.fetch_hourly_points(start, end, entities)

    assert [point.grid_import_kwh for point in points] == [1.0, 1.0, 1.0]
    assert [point.battery_soc_pct for point in points] == [40.0, 55.0, 70.0]


def test_window_ending_on_the_second_fall_back_hour_keeps_the_first() -> None:
    madrid = ZoneInfo("Europe/Madrid")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[])

    start = datetime(2026, 10, 25, 1, tzinfo=madrid)
    end = datetime(2026, 10, 25, 2, tzinfo=madrid, fold=1)
    with _client(handler) as client:
        points = client.fetch_hourly_points(start, end, _grid())

    assert [point.timestamp.astimezone(UTC).isoformat() for point in points] == [
        "2026-10-24T23:00:00+00:00",
        "2026-10-25T00:00:00+00:00",
    ]


def test_naive_window_keeps_the_timestamp_wall_clock() -> None:
    rows = [
        ("2026-06-15T00:00:00+02:00", "10"),
        ("2026-06-15T01:00:00+02:00", "11"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_history("sensor.grid_import_kwh", rows))

    with _client(handler) as client:
        points = client.fetch_hourly_points(
            datetime(2026, 6, 15),
            datetime(2026, 6, 15, 1),
            _grid(),
        )

    assert len(points) == 1
    assert points[0].timestamp == datetime(2026, 6, 15, 0)
    assert points[0].timestamp.tzinfo is None
    assert points[0].grid_import_kwh == 1


def test_empty_window_does_not_call_home_assistant() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(request.url)

    with _client(handler) as client:
        assert (
            client.fetch_hourly_points(datetime(2026, 6, 15, 2), datetime(2026, 6, 15, 2), _grid())
            == []
        )


def test_client_refuses_mutating_paths_without_a_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(request.url)

    with _client(handler) as client:
        with pytest.raises(HomeAssistantError, match="read-only"):
            client._get("/api/services/switch/turn_on")


def test_http_errors_raise_without_including_the_token() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"message": "unauthorized"})

    with _client(handler) as client:
        with pytest.raises(HomeAssistantError, match="401") as caught:
            client.fetch_entity_statuses(_grid())

    assert "test-token" not in str(caught.value)


def test_from_env_requires_url_and_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HA_URL", raising=False)
    monkeypatch.delenv("HA_TOKEN", raising=False)
    monkeypatch.delenv("SUPERVISOR_TOKEN", raising=False)
    with pytest.raises(ValueError, match="HA_URL"):
        HomeAssistantClient.from_env()

    monkeypatch.setenv("HA_URL", "   ")
    monkeypatch.setenv("HA_TOKEN", "tok")
    with pytest.raises(ValueError, match="HA_URL"):
        HomeAssistantClient.from_env()

    monkeypatch.setenv("HA_URL", "http://ha.local:8123")
    monkeypatch.setenv("HA_TOKEN", "  ")
    with pytest.raises(ValueError, match="HA_TOKEN"):
        HomeAssistantClient.from_env()


def test_from_env_sends_the_environment_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HA_URL", "http://ha.local:8123/")
    monkeypatch.setenv("HA_TOKEN", "env-token")
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["Authorization"])
        assert request.method == "GET"
        return httpx.Response(200, json=_state_payload("sensor.grid_import_kwh", "1", "kWh"))

    with HomeAssistantClient.from_env(httpx.MockTransport(handler)) as client:
        client.fetch_entity_statuses(_grid())

    assert seen == ["Bearer env-token"]


def test_demo_source_returns_168_valid_points() -> None:
    source = DemoDataSource()
    assert isinstance(source, EnergyDataSource)

    points = source.fetch_hourly_points(DEMO_START, DEMO_END, DEMO_ENTITIES)

    assert len(points) == 168
    assert points[0].timestamp == DEMO_START
    assert points[-1].timestamp == DEMO_END - timedelta(hours=1)
    assert [point.timestamp for point in points] == [
        DEMO_START + timedelta(hours=offset) for offset in range(168)
    ]
    for point in points:
        assert point.grid_export_kwh is not None and point.grid_export_kwh >= 0
        assert point.solar_production_kwh is not None and point.solar_production_kwh >= 0
        assert point.ev_charge_kwh is not None and point.ev_charge_kwh >= 0
        assert point.battery_soc_pct is not None
        assert 0 <= point.battery_soc_pct <= 100
        if point.grid_import_kwh is not None:
            assert point.grid_import_kwh >= 0

    gaps = [point for point in points if point.grid_import_kwh is None]
    assert [(point.timestamp.date().isoformat(), point.timestamp.hour) for point in gaps] == [
        ("2026-06-17", 10),
        ("2026-06-17", 11),
        ("2026-06-17", 12),
        ("2026-06-17", 13),
    ]
    def _on(day: str, hours: tuple[int, ...]) -> list[HourlyEnergyPoint]:
        return [
            point
            for point in points
            if point.timestamp.date().isoformat() == day and point.timestamp.hour in hours
        ]

    overnight = (1, 2, 3, 4)
    spike = [point.grid_import_kwh for point in _on("2026-06-18", overnight)]
    assert spike == [0.8, 0.8, 0.8, 0.8]
    quiet: list[float | None] = []
    for point in points:
        if point.timestamp.hour not in overnight:
            continue
        if point.timestamp.date().isoformat() == "2026-06-18":
            continue
        quiet.append(point.grid_import_kwh)
    assert quiet == [0.2] * 24
    ev = _on("2026-06-16", (18, 19, 20))
    assert [(point.ev_charge_kwh, point.grid_import_kwh) for point in ev] == [(3.0, 3.0)] * 3
    assert sum(point.grid_export_kwh or 0 for point in points) == 63

    one_hour = source.fetch_hourly_points(
        datetime(2026, 6, 16, 18),
        datetime(2026, 6, 16, 19),
        DEMO_ENTITIES,
    )
    assert len(one_hour) == 1
    assert one_hour[0].ev_charge_kwh == 3

    statuses = source.fetch_entity_statuses(DEMO_ENTITIES)
    assert set(statuses) == {
        "sensor.grid_import_kwh",
        "sensor.grid_export_kwh",
        "sensor.solar_production_kwh",
        "sensor.battery_soc",
        "sensor.ev_charger_kwh",
    }
    battery = statuses["sensor.battery_soc"]
    assert battery.available is False
    assert battery.state == "unavailable"
    others_available = [
        status.available
        for entity_id, status in statuses.items()
        if entity_id != "sensor.battery_soc"
    ]
    assert others_available == [True, True, True, True]

    with pytest.raises(ValueError, match="naive"):
        source.fetch_hourly_points(
            datetime(2026, 6, 15, tzinfo=UTC),
            datetime(2026, 6, 16, tzinfo=UTC),
            DEMO_ENTITIES,
        )


def _price_history(
    entity_id: str,
    rows: list[tuple[str, str, str | None]],
) -> list[list[dict[str, object]]]:
    payload: list[dict[str, object]] = []
    for timestamp, state, unit in rows:
        item: dict[str, object] = {
            "entity_id": entity_id,
            "state": state,
            "last_updated": timestamp,
        }
        if unit is not None:
            item["attributes"] = {"unit_of_measurement": unit}
        payload.append(item)
    return [payload]


def test_hourly_prices_align_and_normalize_units() -> None:
    rows = [
        ("2026-06-15T00:00:00", "18", "c€/kWh"),
        ("2026-06-15T01:00:00", "0.20", "EUR/kWh"),
        ("2026-06-15T02:00:00", "22", "cent/kWh"),
    ]
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        assert request.method == "GET"
        return httpx.Response(200, json=_price_history("sensor.electricity_price", rows))

    with _client(handler) as client:
        prices = client.fetch_hourly_prices(
            datetime(2026, 6, 15),
            datetime(2026, 6, 15, 3),
            ["sensor.electricity_price"],
        )

    assert prices["sensor.electricity_price"] == [
        Decimal("0.18"),
        Decimal("0.20"),
        Decimal("0.22"),
    ]
    assert seen[0].url.path.startswith("/api/history/period/")
    assert seen[0].url.params["filter_entity_id"] == "sensor.electricity_price"
    assert all("/api/services" not in str(request.url) for request in seen)


def test_unavailable_price_hours_are_none_not_zero() -> None:
    rows = [
        ("2026-06-15T00:00:00", "0.18", "EUR/kWh"),
        ("2026-06-15T01:00:00", "unavailable", "EUR/kWh"),
        ("2026-06-15T02:00:00", "unknown", "EUR/kWh"),
        ("2026-06-15T03:00:00", "0.11", "EUR/kWh"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_price_history("sensor.electricity_price", rows))

    with _client(handler) as client:
        prices = client.fetch_hourly_prices(
            datetime(2026, 6, 15),
            datetime(2026, 6, 15, 4),
            ["sensor.electricity_price"],
        )

    assert prices["sensor.electricity_price"] == [
        Decimal("0.18"),
        None,
        None,
        Decimal("0.11"),
    ]


def test_price_update_just_after_the_hour_still_prices_that_hour() -> None:
    rows = [
        ("2026-06-15T09:00:00", "0.10", "EUR/kWh"),
        ("2026-06-15T10:00:02", "0.20", "EUR/kWh"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_price_history("sensor.electricity_price", rows))

    with _client(handler) as client:
        prices = client.fetch_hourly_prices(
            datetime(2026, 6, 15, 10),
            datetime(2026, 6, 15, 11),
            ["sensor.electricity_price"],
        )

    rate = prices["sensor.electricity_price"][0]
    assert rate is not None
    assert rate > Decimal("0.19")


def test_subhourly_prices_are_time_weighted() -> None:
    rows = [
        ("2026-06-15T10:00:00", "0.10", "EUR/kWh"),
        ("2026-06-15T10:30:00", "0.30", "EUR/kWh"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_price_history("sensor.electricity_price", rows))

    with _client(handler) as client:
        prices = client.fetch_hourly_prices(
            datetime(2026, 6, 15, 10),
            datetime(2026, 6, 15, 11),
            ["sensor.electricity_price"],
        )

    assert prices["sensor.electricity_price"] == [Decimal("0.20")]


def test_unrecognized_price_unit_is_missing() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_price_history(
                "sensor.electricity_price",
                [("2026-06-15T00:00:00", "0.18", "kWh")],
            ),
        )

    with _client(handler) as client:
        prices = client.fetch_hourly_prices(
            datetime(2026, 6, 15),
            datetime(2026, 6, 15, 1),
            ["sensor.electricity_price"],
        )

    assert prices["sensor.electricity_price"] == [None]
