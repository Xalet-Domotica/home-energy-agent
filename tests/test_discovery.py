"""Energy Dashboard discovery over a mocked WebSocket. No live Home Assistant."""

from __future__ import annotations

import json
from collections.abc import Callable

import pytest

from energy_advisor.discovery import (
    DiscoveryError,
    discover_energy_dashboard,
    map_energy_prefs,
    websocket_url,
)


class FakeSocket:
    def __init__(self, incoming: list[dict[str, object]]) -> None:
        self.incoming = list(incoming)
        self.sent: list[dict[str, object]] = []
        self.closed = False

    def send(self, message: str) -> None:
        self.sent.append(json.loads(message))

    def recv(self, timeout: float | None = None) -> str:
        del timeout
        if not self.incoming:
            raise AssertionError("unexpected WebSocket recv")
        return json.dumps(self.incoming.pop(0))

    def close(self) -> None:
        self.closed = True


def _factory(socket: FakeSocket) -> Callable[[str], FakeSocket]:
    def connect(url: str) -> FakeSocket:
        assert url == "ws://ha.local:8123/api/websocket"
        return socket

    return connect


def _auth_ok_prefs(prefs: dict[str, object]) -> FakeSocket:
    return FakeSocket(
        [
            {"type": "auth_required", "ha_version": "2026.12.0"},
            {"type": "auth_ok", "ha_version": "2026.12.0"},
            {"id": 1, "type": "result", "success": True, "result": prefs},
        ]
    )


FULL_PREFS = {
    "energy_sources": [
        {
            "type": "grid",
            "flow_from": [
                {
                    "stat_energy_from": "sensor.grid_import_kwh",
                    "stat_cost": None,
                    "entity_energy_price": "sensor.electricity_price",
                    "number_energy_price": None,
                }
            ],
            "flow_to": [
                {
                    "stat_energy_to": "sensor.grid_export_kwh",
                    "stat_compensation": None,
                    "entity_energy_price": "sensor.export_price",
                    "number_energy_price": None,
                }
            ],
        },
        {"type": "solar", "stat_energy_from": "sensor.solar_production_kwh"},
        {
            "type": "battery",
            "stat_energy_from": "sensor.battery_discharge_kwh",
            "stat_energy_to": "sensor.battery_charge_kwh",
            "stat_soc": "sensor.battery_soc",
        },
    ],
    "device_consumption": [{"stat_consumption": "sensor.ev_charger_kwh"}],
}


def test_websocket_url_uses_ws_and_wss() -> None:
    assert websocket_url("http://ha.local:8123/") == "ws://ha.local:8123/api/websocket"
    assert websocket_url("https://ha.example:8123") == "wss://ha.example:8123/api/websocket"
    assert websocket_url("https://example.com/ha") == "wss://example.com/ha/api/websocket"
    assert websocket_url("http://supervisor/core") == "ws://supervisor/core/websocket"
    assert (
        websocket_url("http://ha.local:8123/api/websocket")
        == "ws://ha.local:8123/api/websocket"
    )


def test_full_solar_battery_grid_price_setup() -> None:
    socket = _auth_ok_prefs(FULL_PREFS)
    result = discover_energy_dashboard(
        "http://ha.local:8123",
        "secret-token",
        socket_factory=_factory(socket),
    )

    assert result.config is not None
    assert result.config.entities.grid_import == "sensor.grid_import_kwh"
    assert result.config.entities.grid_export == "sensor.grid_export_kwh"
    assert result.config.entities.solar_production == "sensor.solar_production_kwh"
    assert result.config.entities.battery_soc == "sensor.battery_soc"
    assert result.config.entities.ev_charger is None
    assert result.config.tariff.kind == "sensor"
    assert result.config.tariff.import_price_entity == "sensor.electricity_price"
    assert result.config.tariff.export_price_entity == "sensor.export_price"
    assert "kind: sensor" in result.yaml_text
    assert "secret-token" not in result.yaml_text
    assert socket.sent[0] == {"type": "auth", "access_token": "secret-token"}
    assert socket.sent[1] == {"id": 1, "type": "energy/get_prefs"}
    assert all(message.get("type") != "energy/save_prefs" for message in socket.sent)
    assert socket.closed is True
    assert any("EV charger" in note for note in result.notes)
    assert any("config_path" in note for note in result.notes)
    assert all("advisor settings" not in note for note in result.notes)


def test_minimal_grid_only_static_price() -> None:
    prefs = {
        "energy_sources": [
            {
                "type": "grid",
                "flow_from": [
                    {
                        "stat_energy_from": "sensor.grid_import_kwh",
                        "stat_cost": None,
                        "entity_energy_price": None,
                        "number_energy_price": 0.18,
                    }
                ],
                "flow_to": [],
            }
        ]
    }
    result = map_energy_prefs(prefs)

    assert result.config is not None
    assert result.config.entities.grid_import == "sensor.grid_import_kwh"
    assert result.config.entities.grid_export is None
    assert result.config.entities.solar_production is None
    assert result.config.tariff.kind == "flat"
    assert result.config.tariff.import_rate_eur_per_kwh == 0.18
    assert result.config.tariff.export_compensation_eur_per_kwh == 0


def test_flat_ha_2026_grid_schema_maps_export_price_entity() -> None:
    prefs = {
        "energy_sources": [
            {
                "type": "grid",
                "stat_energy_from": "sensor.grid_import_kwh",
                "stat_energy_to": "sensor.grid_export_kwh",
                "entity_energy_price": "sensor.electricity_price",
                "number_energy_price": None,
                "entity_energy_price_export": "sensor.export_price",
                "number_energy_price_export": None,
            }
        ]
    }
    result = map_energy_prefs(prefs)

    assert result.config is not None
    assert result.config.tariff.kind == "sensor"
    assert result.config.entities.grid_export == "sensor.grid_export_kwh"
    assert result.config.tariff.export_price_entity == "sensor.export_price"


def test_multiple_grid_flows_warn_and_use_the_first() -> None:
    prefs = {
        "energy_sources": [
            {
                "type": "grid",
                "flow_from": [
                    {
                        "stat_energy_from": "sensor.grid_import_a",
                        "entity_energy_price": None,
                        "number_energy_price": 0.2,
                    },
                    {
                        "stat_energy_from": "sensor.grid_import_b",
                        "entity_energy_price": None,
                        "number_energy_price": 0.1,
                    },
                ],
                "flow_to": [
                    {"stat_energy_to": "sensor.grid_export_a"},
                    {"stat_energy_to": "sensor.grid_export_b"},
                ],
            }
        ]
    }
    result = map_energy_prefs(prefs)

    assert result.config is not None
    assert result.config.entities.grid_import == "sensor.grid_import_a"
    assert result.config.entities.grid_export == "sensor.grid_export_a"
    assert any("multiple grid import flows" in warning for warning in result.warnings)
    assert any("multiple grid export flows" in warning for warning in result.warnings)


def test_ignored_gas_and_water_sources_are_friendly_notes() -> None:
    prefs = {
        "energy_sources": [
            {
                "type": "grid",
                "flow_from": [
                    {
                        "stat_energy_from": "sensor.grid_import_kwh",
                        "number_energy_price": 0.15,
                    }
                ],
                "flow_to": [],
            },
            {"type": "gas", "stat_energy_from": "sensor.gas"},
            {"type": "water", "stat_energy_from": "sensor.water"},
        ]
    }
    result = map_energy_prefs(prefs)

    assert result.config is not None
    ignored = next(note for note in result.notes if "gas" in note and "water" in note)
    assert "entities." not in ignored


def test_battery_kwh_only_is_noted_and_soc_left_unset() -> None:
    prefs = {
        "energy_sources": [
            {
                "type": "grid",
                "flow_from": [
                    {
                        "stat_energy_from": "sensor.grid_import_kwh",
                        "number_energy_price": 0.15,
                    }
                ],
                "flow_to": [],
            },
            {
                "type": "battery",
                "stat_energy_from": "sensor.battery_discharge_kwh",
                "stat_energy_to": "sensor.battery_charge_kwh",
            },
        ]
    }
    result = map_energy_prefs(prefs)

    assert result.config is not None
    assert result.config.entities.battery_soc is None
    assert any("kWh" in note for note in result.notes)
    assert any("sensor.battery_discharge_kwh" in note for note in result.notes)
    assert any("sensor.battery_charge_kwh" in note for note in result.notes)
    assert any("entities.battery_soc" in note and "config_path" in note for note in result.notes)


def test_auth_invalid_does_not_include_the_token() -> None:
    socket = FakeSocket(
        [
            {"type": "auth_required"},
            {"type": "auth_invalid", "message": "Invalid token secret-token"},
        ]
    )
    with pytest.raises(DiscoveryError, match="rejected") as caught:
        discover_energy_dashboard(
            "http://ha.local:8123",
            "secret-token",
            socket_factory=_factory(socket),
        )
    assert "secret-token" not in str(caught.value)


def test_websocket_prefs_error_is_reported() -> None:
    socket = FakeSocket(
        [
            {"type": "auth_required"},
            {"type": "auth_ok"},
            {
                "id": 1,
                "type": "result",
                "success": False,
                "error": {"code": "not_found", "message": "No prefs"},
            },
        ]
    )
    with pytest.raises(DiscoveryError, match="No prefs"):
        discover_energy_dashboard(
            "http://ha.local:8123",
            "secret-token",
            socket_factory=_factory(socket),
        )


def test_negative_or_nonfinite_static_price_does_not_crash() -> None:
    prefs = {
        "energy_sources": [
            {
                "type": "grid",
                "flow_from": [
                    {
                        "stat_energy_from": "sensor.grid_import_kwh",
                        "number_energy_price": float("nan"),
                    }
                ],
                "flow_to": [],
            }
        ]
    }
    result = map_energy_prefs(prefs)
    assert result.config is None
    assert any("import price" in warning for warning in result.warnings)

    prefs["energy_sources"][0]["flow_from"][0]["number_energy_price"] = -0.2
    result = map_energy_prefs(prefs)
    assert result.config is None


def test_second_battery_soc_is_used_when_the_first_is_kwh_only() -> None:
    prefs = {
        "energy_sources": [
            {
                "type": "grid",
                "flow_from": [
                    {
                        "stat_energy_from": "sensor.grid_import_kwh",
                        "number_energy_price": 0.15,
                    }
                ],
                "flow_to": [],
            },
            {
                "type": "battery",
                "stat_energy_from": "sensor.battery_discharge_kwh",
                "stat_energy_to": "sensor.battery_charge_kwh",
            },
            {"type": "battery", "stat_soc": "sensor.battery_soc"},
        ]
    }
    result = map_energy_prefs(prefs)
    assert result.config is not None
    assert result.config.entities.battery_soc == "sensor.battery_soc"


def test_external_statistic_ids_are_warned() -> None:
    prefs = {
        "energy_sources": [
            {
                "type": "grid",
                "flow_from": [
                    {
                        "stat_energy_from": "opower:utility_import",
                        "number_energy_price": 0.15,
                    }
                ],
                "flow_to": [],
            }
        ]
    }
    result = map_energy_prefs(prefs)
    assert result.config is not None
    assert any("opower:utility_import" in warning for warning in result.warnings)


def test_websocket_timeout_is_a_discovery_error() -> None:
    class TimeoutSocket(FakeSocket):
        def recv(self, timeout: float | None = None) -> str:
            del timeout
            raise TimeoutError("stalled")

    socket = TimeoutSocket([])
    with pytest.raises(DiscoveryError, match="timed out"):
        discover_energy_dashboard(
            "http://ha.local:8123",
            "secret-token",
            socket_factory=_factory(socket),
        )


def test_missing_grid_import_cannot_build_a_config() -> None:
    result = map_energy_prefs(
        {"energy_sources": [{"type": "solar", "stat_energy_from": "sensor.pv"}]}
    )
    assert result.config is None
    assert any("grid import" in warning for warning in result.warnings)
