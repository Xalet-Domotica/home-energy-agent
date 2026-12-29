"""Energy Dashboard discovery over a mocked WebSocket. No live Home Assistant."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable

import httpx
import pytest

from energy_advisor.config import apply_entity_overrides
from energy_advisor.demo_data import (
    demo_entity_registry,
    demo_inventory_states,
    demo_related_automations,
)
from energy_advisor.discovery import (
    DiscoveryError,
    _command,
    _connect,
    discover_energy_dashboard,
    map_energy_prefs,
    notes_after_entity_overrides,
    scan_climate_inventory_from_env,
    scan_home_inventory_from_env,
    websocket_url,
)
from energy_advisor.inventory.discovery import read_related_automations_from_env
from energy_advisor.inventory.models import HomeInventory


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


def _auth_ok_prefs(
    prefs: dict[str, object],
    *,
    entities: list[dict[str, object]] | None = None,
    devices: list[dict[str, object]] | None = None,
    entity_error: bool = False,
    device_error: bool = False,
) -> FakeSocket:
    incoming: list[dict[str, object]] = [
        {"type": "auth_required", "ha_version": "2026.12.0"},
        {"type": "auth_ok", "ha_version": "2026.12.0"},
        {"id": 1, "type": "result", "success": True, "result": prefs},
    ]
    if entity_error:
        incoming.append(
            {
                "id": 2,
                "type": "result",
                "success": False,
                "error": {"code": "unauthorized", "message": "registry blocked"},
            }
        )
    elif entities is not None:
        incoming.append({"id": 2, "type": "result", "success": True, "result": entities})
    if device_error:
        incoming.append(
            {
                "id": 3,
                "type": "result",
                "success": False,
                "error": {"code": "unauthorized", "message": "devices blocked"},
            }
        )
    elif devices is not None:
        incoming.append({"id": 3, "type": "result", "success": True, "result": devices})
    return FakeSocket(incoming)


def _offline_states() -> list[dict[str, object]]:
    return []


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
        states_fetcher=_offline_states,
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
    assert {"id": 2, "type": "config/entity_registry/list"} in socket.sent
    assert {"id": 3, "type": "config/device_registry/list"} in socket.sent
    assert all(message.get("type") != "energy/save_prefs" for message in socket.sent)
    assert socket.closed is True
    assert any("EV charger" in note for note in result.notes)
    assert any("ev_charger_entity" in note for note in result.notes)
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
    assert any("battery_soc_entity" in note for note in result.notes)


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


GRID_ONLY_PREFS = {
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
        }
    ]
}

HUAWEI_BATTERY_PREFS = {
    "energy_sources": [
        *GRID_ONLY_PREFS["energy_sources"],
        {
            "type": "battery",
            "stat_energy_from": "sensor.fsp_ne_188218898_module_1_total_discharge_energy",
            "stat_energy_to": "sensor.fsp_ne_188218898_module_1_total_charge_energy",
        },
    ]
}

HUAWEI_BATTERY_DEVICE = "luna-device"
HUAWEI_CHARGER_DEVICE = "scharger-device"
WALLBOX_DEVICE = "wallbox-device"
OCPP_DEVICE = "ocpp-device"


def _entity(
    entity_id: str,
    *,
    device_id: str,
    platform: str,
    unique_id: str,
    disabled_by: str | None = None,
    original_device_class: str | None = None,
    original_name: str | None = None,
    hidden_by: str | None = None,
    unit: str | None = None,
) -> dict[str, object]:
    return {
        "entity_id": entity_id,
        "device_id": device_id,
        "platform": platform,
        "unique_id": unique_id,
        "disabled_by": disabled_by,
        "hidden_by": hidden_by,
        "original_device_class": original_device_class,
        "original_name": original_name,
        "unit_of_measurement": unit,
    }


def _device(
    device_id: str,
    *,
    name: str,
    manufacturer: str,
    model: str,
    identifiers: list[list[str]] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": device_id,
        "name": name,
        "manufacturer": manufacturer,
        "model": model,
    }
    if identifiers is not None:
        payload["identifiers"] = identifiers
    return payload


def _state(
    entity_id: str,
    value: str,
    *,
    device_class: str | None = None,
    unit: str | None = None,
    state_class: str | None = None,
    friendly_name: str | None = None,
) -> dict[str, object]:
    attributes: dict[str, object] = {}
    if device_class:
        attributes["device_class"] = device_class
    if unit:
        attributes["unit_of_measurement"] = unit
    if state_class:
        attributes["state_class"] = state_class
    if friendly_name:
        attributes["friendly_name"] = friendly_name
    return {"entity_id": entity_id, "state": value, "attributes": attributes}


def _discover(
    prefs: dict[str, object],
    *,
    entities: list[dict[str, object]] | None = None,
    devices: list[dict[str, object]] | None = None,
    states: list[dict[str, object]] | None = None,
    entity_error: bool = False,
    device_error: bool = False,
    states_fetcher: object | None = None,
) -> tuple[object, FakeSocket]:
    socket = _auth_ok_prefs(
        prefs,
        entities=entities,
        devices=devices,
        entity_error=entity_error,
        device_error=device_error,
    )
    result = discover_energy_dashboard(
        "http://ha.local:8123",
        "secret-token",
        socket_factory=_factory(socket),
        states_fetcher=states_fetcher or (lambda: states or []),
    )
    return result, socket


def test_huawei_luna2000_prefers_primary_soc_and_skips_phantom_pack() -> None:
    entities = [
        _entity(
            "sensor.fsp_ne_188218898_module_1_total_charge_energy",
            device_id=HUAWEI_BATTERY_DEVICE,
            platform="huawei_solar",
            unique_id="module_1_total_charge_energy",
            original_device_class="energy",
            unit="kWh",
        ),
        _entity(
            "sensor.fsp_ne_188218898_module_1_total_discharge_energy",
            device_id=HUAWEI_BATTERY_DEVICE,
            platform="huawei_solar",
            unique_id="module_1_total_discharge_energy",
            original_device_class="energy",
            unit="kWh",
        ),
        _entity(
            "sensor.batteries_state_of_charge",
            device_id=HUAWEI_BATTERY_DEVICE,
            platform="huawei_solar",
            unique_id="state_of_charge",
            original_device_class="battery",
            unit="%",
        ),
        _entity(
            "sensor.batteries_module_1_state_of_charge",
            device_id=HUAWEI_BATTERY_DEVICE,
            platform="huawei_solar",
            unique_id="module_1_state_of_charge",
            original_device_class="battery",
            unit="%",
        ),
        _entity(
            "sensor.batteries_pack_1_soc",
            device_id=HUAWEI_BATTERY_DEVICE,
            platform="huawei_solar",
            unique_id="pack_1_soc",
            original_device_class="battery",
            unit="%",
        ),
        _entity(
            "sensor.batteries_pack_3_soc",
            device_id=HUAWEI_BATTERY_DEVICE,
            platform="huawei_solar",
            unique_id="pack_3_soc",
            original_device_class="battery",
            unit="%",
        ),
        _entity(
            "sensor.batteries_disabled_soc",
            device_id=HUAWEI_BATTERY_DEVICE,
            platform="huawei_solar",
            unique_id="disabled_soc",
            disabled_by="user",
            original_device_class="battery",
            unit="%",
        ),
    ]
    states = [
        _state(
            "sensor.batteries_state_of_charge",
            "72.5",
            device_class="battery",
            unit="%",
            friendly_name="Batteries State of charge",
        ),
        _state(
            "sensor.batteries_module_1_state_of_charge",
            "71.0",
            device_class="battery",
            unit="%",
        ),
        _state("sensor.batteries_pack_1_soc", "70.0", device_class="battery", unit="%"),
        _state("sensor.batteries_pack_3_soc", "unknown", device_class="battery", unit="%"),
        _state("sensor.batteries_disabled_soc", "69.0", device_class="battery", unit="%"),
    ]
    result, socket = _discover(
        HUAWEI_BATTERY_PREFS,
        entities=entities,
        devices=[
            _device(
                HUAWEI_BATTERY_DEVICE,
                name="LUNA2000",
                manufacturer="Huawei",
                model="LUNA2000-10KW-C1",
            )
        ],
        states=states,
    )

    assert result.config is not None
    assert result.config.entities.battery_soc == "sensor.batteries_state_of_charge"
    assert any(
        note == "Auto-detected battery charge percent sensor: sensor.batteries_state_of_charge."
        for note in result.notes
    )
    assert "sensor.batteries_state_of_charge" in result.yaml_text
    assert all(message.get("type") != "energy/save_prefs" for message in socket.sent)


def test_huawei_scharger_prefers_total_energy_over_session_counter() -> None:
    prefs = {
        **GRID_ONLY_PREFS,
        "device_consumption": [
            {"stat_consumption": "sensor.scharger_total_energy"},
            {"stat_consumption": "sensor.washing_machine_energy"},
        ],
    }
    entities = [
        _entity(
            "sensor.scharger_total_energy",
            device_id=HUAWEI_CHARGER_DEVICE,
            platform="huawei_solar",
            unique_id="total_energy",
            original_device_class="energy",
            unit="kWh",
        ),
        _entity(
            "sensor.scharger_energy_charged",
            device_id=HUAWEI_CHARGER_DEVICE,
            platform="huawei_solar",
            unique_id="energy_charged",
            original_device_class="energy",
            unit="kWh",
        ),
        _entity(
            "sensor.washing_machine_energy",
            device_id="washer-device",
            platform="mqtt",
            unique_id="washer_energy",
            original_device_class="energy",
            unit="kWh",
        ),
        _entity(
            "sensor.phone_charger_energy",
            device_id="plug-device",
            platform="shelly",
            unique_id="phone_charger_energy",
            original_device_class="energy",
            unit="kWh",
        ),
    ]
    devices = [
        _device(
            HUAWEI_CHARGER_DEVICE,
            name="SCharger",
            manufacturer="Huawei",
            model="SCharger-7KS-S0",
        ),
        _device("washer-device", name="Washer", manufacturer="Miele", model="W1"),
        _device("plug-device", name="Desk plug", manufacturer="Shelly", model="Plus Plug"),
    ]
    states = [
        _state(
            "sensor.scharger_total_energy",
            "1842.3",
            device_class="energy",
            unit="kWh",
            state_class="total_increasing",
            friendly_name="SCharger Total energy",
        ),
        _state(
            "sensor.scharger_energy_charged",
            "12.4",
            device_class="energy",
            unit="kWh",
            state_class="total_increasing",
            friendly_name="SCharger Energy charged",
        ),
        _state(
            "sensor.washing_machine_energy",
            "90.1",
            device_class="energy",
            unit="kWh",
            state_class="total_increasing",
        ),
        _state(
            "sensor.phone_charger_energy",
            "3.2",
            device_class="energy",
            unit="kWh",
            state_class="total_increasing",
            friendly_name="Phone charger energy",
        ),
    ]
    result, _socket = _discover(prefs, entities=entities, devices=devices, states=states)

    assert result.config is not None
    assert result.config.entities.ev_charger == "sensor.scharger_total_energy"
    assert any(
        note == "Auto-detected EV charger energy meter: sensor.scharger_total_energy."
        for note in result.notes
    )


def test_fusionsolarplus_charger_prefers_total_energy_over_session_counter() -> None:
    device_id = "80980bb8ac0effec1bf825406f1698f9"
    prefs = {
        **GRID_ONLY_PREFS,
        "device_consumption": [
            {"stat_consumption": "sensor.fsp_ne_188219516_total_energy"},
        ],
    }
    entities = [
        {
            "entity_id": "sensor.fsp_ne_188219516_total_energy",
            "platform": "fusionsolarplus",
            "device_id": device_id,
            "original_device_class": "energy",
            "original_name": "Total Energy",
            "disabled_by": None,
            "hidden_by": None,
            "unique_id": "total_energy",
            "unit_of_measurement": "kWh",
        },
        {
            "entity_id": "sensor.fsp_ne_188219516_energy_charged",
            "platform": "fusionsolarplus",
            "device_id": device_id,
            "original_device_class": "energy",
            "original_name": "Energy charged",
            "disabled_by": None,
            "hidden_by": None,
            "unique_id": "energy_charged",
            "unit_of_measurement": "kWh",
        },
    ]
    devices = [
        {
            "id": device_id,
            "manufacturer": "FusionSolar",
            "model": "Charger",
            "name": "Charger (ID: NE=188219516)",
            "identifiers": [["fusionsolarplus", "NE=188219516"]],
        }
    ]
    states = [
        {
            "entity_id": "sensor.fsp_ne_188219516_total_energy",
            "state": "4951.418",
            "attributes": {
                "device_class": "energy",
                "state_class": "total_increasing",
                "unit_of_measurement": "kWh",
                "friendly_name": "Charger (ID: NE=188219516) Total Energy",
            },
        },
        _state(
            "sensor.fsp_ne_188219516_energy_charged",
            "12.4",
            device_class="energy",
            unit="kWh",
            state_class="total_increasing",
            friendly_name="Charger (ID: NE=188219516) Energy charged",
        ),
    ]
    result, _ = _discover(prefs, entities=entities, devices=devices, states=states)

    assert result.config is not None
    assert result.config.entities.ev_charger == "sensor.fsp_ne_188219516_total_energy"
    assert any(
        note == "Auto-detected EV charger energy meter: sensor.fsp_ne_188219516_total_energy."
        for note in result.notes
    )


def test_dashboard_session_meter_still_prefers_sibling_lifetime_total() -> None:
    prefs = {
        **GRID_ONLY_PREFS,
        "device_consumption": [
            {"stat_consumption": "sensor.garage_energy_charged"},
        ],
    }
    result, _ = _discover(
        prefs,
        entities=[
            _entity(
                "sensor.garage_total_energy",
                device_id="garage-charger-device",
                platform="mqtt",
                unique_id="total_energy",
                original_device_class="energy",
                unit="kWh",
            ),
            _entity(
                "sensor.garage_energy_charged",
                device_id="garage-charger-device",
                platform="mqtt",
                unique_id="energy_charged",
                original_device_class="energy",
                unit="kWh",
            ),
        ],
        devices=[
            _device(
                "garage-charger-device",
                name="Garage charger",
                manufacturer="Generic",
                model="Charger",
            )
        ],
        states=[
            _state(
                "sensor.garage_total_energy",
                "1842.3",
                device_class="energy",
                unit="kWh",
                state_class="total_increasing",
                friendly_name="Garage charger Total energy",
            ),
            _state(
                "sensor.garage_energy_charged",
                "12.4",
                device_class="energy",
                unit="kWh",
                state_class="total_increasing",
                friendly_name="Garage charger Energy charged",
            ),
        ],
    )
    assert result.config is not None
    assert result.config.entities.ev_charger == "sensor.garage_total_energy"
    assert any(
        note == "Auto-detected EV charger energy meter: sensor.garage_total_energy."
        for note in result.notes
    )


def test_phone_battery_and_generic_plug_meters_are_not_ev_chargers() -> None:
    prefs = {
        **GRID_ONLY_PREFS,
        "device_consumption": [
            {"stat_consumption": "sensor.phone_charger_energy"},
            {"stat_consumption": "sensor.battery_charger_energy"},
            {"stat_consumption": "sensor.desk_plug_energy"},
            {"stat_consumption": "sensor.solar_charger_energy"},
            {"stat_consumption": "sensor.wireless_charger_energy"},
            {"stat_consumption": "sensor.victron_charger_energy"},
        ],
    }
    result, _ = _discover(
        prefs,
        entities=[
            _entity(
                "sensor.phone_charger_energy",
                device_id="phone-device",
                platform="shelly",
                unique_id="phone_charger_energy",
                original_device_class="energy",
                unit="kWh",
            ),
            _entity(
                "sensor.battery_charger_energy",
                device_id="battery-charger-device",
                platform="mqtt",
                unique_id="battery_charger_energy",
                original_device_class="energy",
                unit="kWh",
            ),
            _entity(
                "sensor.desk_plug_energy",
                device_id="plug-device",
                platform="shelly",
                unique_id="desk_plug_energy",
                original_device_class="energy",
                unit="kWh",
            ),
            _entity(
                "sensor.solar_charger_energy",
                device_id="solar-charger-device",
                platform="huawei_solar",
                unique_id="solar_charger_energy",
                original_device_class="energy",
                unit="kWh",
            ),
            _entity(
                "sensor.wireless_charger_energy",
                device_id="wireless-charger-device",
                platform="mqtt",
                unique_id="wireless_charger_energy",
                original_device_class="energy",
                unit="kWh",
            ),
            _entity(
                "sensor.victron_charger_energy",
                device_id="victron-charger-device",
                platform="mqtt",
                unique_id="victron_charger_energy",
                original_device_class="energy",
                unit="kWh",
            ),
        ],
        devices=[
            _device(
                "phone-device",
                name="Phone charger",
                manufacturer="Shelly",
                model="Plus Plug",
            ),
            _device(
                "battery-charger-device",
                name="Battery charger",
                manufacturer="Victron",
                model="Charger",
            ),
            _device(
                "plug-device",
                name="Desk plug",
                manufacturer="Shelly",
                model="Plus Plug",
            ),
            _device(
                "solar-charger-device",
                name="Solar charger",
                manufacturer="Huawei",
                model="Solar Charger",
            ),
            _device(
                "wireless-charger-device",
                name="Desk pad",
                manufacturer="Generic",
                model="Wireless Charger",
            ),
            _device(
                "victron-charger-device",
                name="Garage power supply",
                manufacturer="Victron",
                model="Blue Smart IP22 Charger",
            ),
        ],
        states=[
            _state(
                "sensor.phone_charger_energy",
                "3.2",
                device_class="energy",
                unit="kWh",
                state_class="total_increasing",
                friendly_name="Phone charger energy",
            ),
            _state(
                "sensor.battery_charger_energy",
                "18.0",
                device_class="energy",
                unit="kWh",
                state_class="total_increasing",
                friendly_name="Battery charger energy",
            ),
            _state(
                "sensor.desk_plug_energy",
                "44.1",
                device_class="energy",
                unit="kWh",
                state_class="total_increasing",
                friendly_name="Desk plug energy",
            ),
            _state(
                "sensor.solar_charger_energy",
                "210.0",
                device_class="energy",
                unit="kWh",
                state_class="total_increasing",
                friendly_name="Solar charger energy",
            ),
            _state(
                "sensor.wireless_charger_energy",
                "6.4",
                device_class="energy",
                unit="kWh",
                state_class="total_increasing",
                friendly_name="Desk pad energy",
            ),
            _state(
                "sensor.victron_charger_energy",
                "88.2",
                device_class="energy",
                unit="kWh",
                state_class="total_increasing",
                friendly_name="Garage power supply energy",
            ),
        ],
    )
    assert result.config is not None
    assert result.config.entities.ev_charger is None
    notes = " ".join(result.notes)
    assert "Auto-detected EV charger energy meter" not in notes
    assert "Multiple EV charger energy meters were found" not in notes


def test_wallbox_and_ocpp_chargers_are_auto_detected() -> None:
    wallbox_entities = [
        _entity(
            "sensor.wallbox_added_energy",
            device_id=WALLBOX_DEVICE,
            platform="wallbox",
            unique_id="added_energy",
            original_device_class="energy",
            unit="kWh",
        )
    ]
    wallbox_result, _ = _discover(
        GRID_ONLY_PREFS,
        entities=wallbox_entities,
        devices=[
            _device(
                WALLBOX_DEVICE,
                name="Wallbox Pulsar",
                manufacturer="Wallbox",
                model="Pulsar Plus",
            )
        ],
        states=[
            _state(
                "sensor.wallbox_added_energy",
                "640.0",
                device_class="energy",
                unit="kWh",
                state_class="total_increasing",
                friendly_name="Wallbox Added energy",
            )
        ],
    )
    assert wallbox_result.config is not None
    assert wallbox_result.config.entities.ev_charger == "sensor.wallbox_added_energy"

    ocpp_result, _ = _discover(
        GRID_ONLY_PREFS,
        entities=[
            _entity(
                "sensor.ocpp_total_energy",
                device_id=OCPP_DEVICE,
                platform="ocpp",
                unique_id="total_energy",
                original_device_class="energy",
                unit="kWh",
            )
        ],
        devices=[
            _device(OCPP_DEVICE, name="Garage EVSE", manufacturer="OCPP", model="Charge Point")
        ],
        states=[
            _state(
                "sensor.ocpp_total_energy",
                "221.8",
                device_class="energy",
                unit="kWh",
                state_class="total_increasing",
                friendly_name="OCPP Total energy",
            )
        ],
    )
    assert ocpp_result.config is not None
    assert ocpp_result.config.entities.ev_charger == "sensor.ocpp_total_energy"
    assert any("sensor.ocpp_total_energy" in note for note in ocpp_result.notes)


def test_ambiguous_ev_chargers_are_listed_without_guessing() -> None:
    entities = [
        _entity(
            "sensor.wallbox_added_energy",
            device_id=WALLBOX_DEVICE,
            platform="wallbox",
            unique_id="added_energy",
            original_device_class="energy",
            unit="kWh",
        ),
        _entity(
            "sensor.easee_lifetime_energy",
            device_id="easee-device",
            platform="easee",
            unique_id="lifetime_energy",
            original_device_class="energy",
            unit="kWh",
        ),
    ]
    result, _ = _discover(
        GRID_ONLY_PREFS,
        entities=entities,
        devices=[
            _device(WALLBOX_DEVICE, name="Wallbox", manufacturer="Wallbox", model="Pulsar"),
            _device("easee-device", name="Easee Home", manufacturer="Easee", model="Home"),
        ],
        states=[
            _state(
                "sensor.wallbox_added_energy",
                "10",
                device_class="energy",
                unit="kWh",
                state_class="total_increasing",
            ),
            _state(
                "sensor.easee_lifetime_energy",
                "20",
                device_class="energy",
                unit="kWh",
                state_class="total_increasing",
            ),
        ],
    )
    assert result.config is not None
    assert result.config.entities.ev_charger is None
    notes = " ".join(result.notes)
    assert "sensor.wallbox_added_energy" in notes
    assert "sensor.easee_lifetime_energy" in notes
    assert "ev_charger_entity" in notes
    assert "Auto-detected EV charger" not in notes


def test_registry_or_states_failure_keeps_basic_energy_discovery() -> None:
    result, socket = _discover(
        FULL_PREFS,
        entity_error=True,
        device_error=True,
        states_fetcher=lambda: (_ for _ in ()).throw(RuntimeError("states down")),
    )
    assert result.config is not None
    assert result.config.entities.grid_import == "sensor.grid_import_kwh"
    assert result.config.entities.battery_soc == "sensor.battery_soc"
    assert result.config.entities.ev_charger is None
    assert socket.sent[1]["type"] == "energy/get_prefs"
    notes = " ".join(result.notes)
    assert "Automatic EV/battery sensor lookup may be incomplete" in notes
    assert "entity registry could not be read" in notes
    assert "device registry could not be read" in notes
    assert "current states could not be read" in notes
    assert "Skipped automatic EV/battery sensor lookup" not in notes
    assert "secret-token" not in notes
    assert "secret-token" not in result.yaml_text

    kwh_only, _ = _discover(
        HUAWEI_BATTERY_PREFS,
        entity_error=True,
        states_fetcher=lambda: None,
    )
    assert kwh_only.config is not None
    assert kwh_only.config.entities.battery_soc is None
    assert any("battery_soc_entity" in note for note in kwh_only.notes)
    assert any(
        "Automatic EV/battery sensor lookup may be incomplete" in note
        and "entity registry could not be read" in note
        for note in kwh_only.notes
    )


def test_explicit_overrides_take_precedence_over_auto_detected_sensors() -> None:
    result, _ = _discover(
        HUAWEI_BATTERY_PREFS,
        entities=[
            _entity(
                "sensor.fsp_ne_188218898_module_1_total_charge_energy",
                device_id=HUAWEI_BATTERY_DEVICE,
                platform="huawei_solar",
                unique_id="module_1_total_charge_energy",
            ),
            _entity(
                "sensor.batteries_state_of_charge",
                device_id=HUAWEI_BATTERY_DEVICE,
                platform="huawei_solar",
                unique_id="state_of_charge",
                original_device_class="battery",
                unit="%",
            ),
            _entity(
                "sensor.scharger_total_energy",
                device_id=HUAWEI_CHARGER_DEVICE,
                platform="huawei_solar",
                unique_id="total_energy",
                original_device_class="energy",
                unit="kWh",
            ),
        ],
        devices=[
            _device(
                HUAWEI_BATTERY_DEVICE,
                name="LUNA2000",
                manufacturer="Huawei",
                model="LUNA2000",
            ),
            _device(
                HUAWEI_CHARGER_DEVICE,
                name="SCharger",
                manufacturer="Huawei",
                model="SCharger",
            ),
        ],
        states=[
            _state(
                "sensor.batteries_state_of_charge",
                "55",
                device_class="battery",
                unit="%",
            ),
            _state(
                "sensor.scharger_total_energy",
                "100",
                device_class="energy",
                unit="kWh",
                state_class="total_increasing",
            ),
        ],
    )
    assert result.config is not None
    assert result.config.entities.battery_soc == "sensor.batteries_state_of_charge"
    assert result.config.entities.ev_charger == "sensor.scharger_total_energy"

    overridden = apply_entity_overrides(
        result.config,
        ev_charger_entity="sensor.manual_ev_kwh",
        battery_soc_entity="sensor.manual_battery_soc",
    )
    assert overridden.entities.ev_charger == "sensor.manual_ev_kwh"
    assert overridden.entities.battery_soc == "sensor.manual_battery_soc"
    assert overridden.entities.grid_import == "sensor.grid_import_kwh"

    notes = notes_after_entity_overrides(
        result.notes,
        ev_charger_entity="sensor.manual_ev_kwh",
        battery_soc_entity="sensor.manual_battery_soc",
    )
    joined = " ".join(notes)
    assert "Battery charge percent is taken from sensor.manual_battery_soc." in notes
    assert "EV charger energy meter is taken from sensor.manual_ev_kwh." in notes
    assert "Auto-detected battery charge percent sensor" not in joined
    assert "Auto-detected EV charger energy meter" not in joined
    assert "sensor.batteries_state_of_charge" not in joined
    assert "sensor.scharger_total_energy" not in joined


def test_mutating_websocket_commands_are_refused() -> None:
    socket = FakeSocket([])
    with pytest.raises(DiscoveryError, match="refused energy/save_prefs"):
        _command(socket, 9, "energy/save_prefs", "secret-token", deadline=10**9)
    assert socket.sent == []


def test_http_states_enrichment_uses_read_only_get() -> None:
    import httpx

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        assert request.method == "GET"
        assert request.url.path == "/api/states"
        return httpx.Response(
            200,
            json=[
                _state(
                    "sensor.batteries_state_of_charge",
                    "61",
                    device_class="battery",
                    unit="%",
                )
            ],
        )

    socket = _auth_ok_prefs(
        HUAWEI_BATTERY_PREFS,
        entities=[
            _entity(
                "sensor.fsp_ne_188218898_module_1_total_charge_energy",
                device_id=HUAWEI_BATTERY_DEVICE,
                platform="huawei_solar",
                unique_id="module_1_total_charge_energy",
            ),
            _entity(
                "sensor.batteries_state_of_charge",
                device_id=HUAWEI_BATTERY_DEVICE,
                platform="huawei_solar",
                unique_id="state_of_charge",
                original_device_class="battery",
                unit="%",
            ),
        ],
        devices=[
            _device(
                HUAWEI_BATTERY_DEVICE,
                name="LUNA2000",
                manufacturer="Huawei",
                model="LUNA2000",
            )
        ],
    )
    result = discover_energy_dashboard(
        "http://ha.local:8123",
        "secret-token",
        socket_factory=_factory(socket),
        http_transport=httpx.MockTransport(handler),
    )
    assert result.config is not None
    assert result.config.entities.battery_soc == "sensor.batteries_state_of_charge"
    assert seen and all(request.method == "GET" for request in seen)
    assert "secret-token" not in result.yaml_text


def test_entity_registry_failure_skips_ev_detection_when_states_exist() -> None:
    result, _ = _discover(
        GRID_ONLY_PREFS,
        entity_error=True,
        device_error=True,
        states=[
            _state(
                "sensor.fsp_ne_188219516_total_energy",
                "1842.3",
                device_class="energy",
                unit="kWh",
                state_class="total_increasing",
                friendly_name="SCharger Total energy",
            ),
            _state(
                "sensor.fsp_ne_188219516_energy_charged",
                "12.4",
                device_class="energy",
                unit="kWh",
                state_class="total_increasing",
                friendly_name="SCharger Energy charged",
            ),
        ],
    )
    assert result.config is not None
    assert result.config.entities.grid_import == "sensor.grid_import_kwh"
    assert result.config.entities.ev_charger is None
    notes = " ".join(result.notes)
    assert "Multiple EV charger energy meters were found" not in notes
    assert "Auto-detected EV charger energy meter" not in notes
    assert "Automatic EV/battery sensor lookup may be incomplete" in notes
    assert "entity registry could not be read" in notes
    assert "secret-token" not in notes


def test_dashboard_session_meter_keeps_charger_when_another_charger_exists() -> None:
    prefs = {
        **GRID_ONLY_PREFS,
        "device_consumption": [
            {"stat_consumption": "sensor.scharger_energy_charged"},
            {"stat_consumption": "sensor.wallbox_added_energy"},
        ],
    }
    result, _ = _discover(
        prefs,
        entities=[
            _entity(
                "sensor.scharger_total_energy",
                device_id=HUAWEI_CHARGER_DEVICE,
                platform="huawei_solar",
                unique_id="total_energy",
                original_device_class="energy",
                unit="kWh",
            ),
            _entity(
                "sensor.scharger_energy_charged",
                device_id=HUAWEI_CHARGER_DEVICE,
                platform="huawei_solar",
                unique_id="energy_charged",
                original_device_class="energy",
                unit="kWh",
            ),
            _entity(
                "sensor.wallbox_added_energy",
                device_id=WALLBOX_DEVICE,
                platform="wallbox",
                unique_id="added_energy",
                original_device_class="energy",
                unit="kWh",
            ),
        ],
        devices=[
            _device(
                HUAWEI_CHARGER_DEVICE,
                name="SCharger",
                manufacturer="Huawei",
                model="SCharger-7KS-S0",
            ),
            _device(WALLBOX_DEVICE, name="Wallbox", manufacturer="Wallbox", model="Pulsar"),
        ],
        states=[
            _state(
                "sensor.scharger_total_energy",
                "1842.3",
                device_class="energy",
                unit="kWh",
                state_class="total_increasing",
                friendly_name="SCharger Total energy",
            ),
            _state(
                "sensor.scharger_energy_charged",
                "12.4",
                device_class="energy",
                unit="kWh",
                state_class="total_increasing",
                friendly_name="SCharger Energy charged",
            ),
            _state(
                "sensor.wallbox_added_energy",
                "640.0",
                device_class="energy",
                unit="kWh",
                state_class="total_increasing",
                friendly_name="Wallbox Added energy",
            ),
        ],
    )
    assert result.config is not None
    assert result.config.entities.ev_charger is None
    notes = " ".join(result.notes)
    assert "sensor.scharger_total_energy" in notes
    assert "sensor.wallbox_added_energy" in notes
    assert "ev_charger_entity" in notes
    assert "Auto-detected EV charger" not in notes


def test_two_batteries_use_the_first_battery_source_soc() -> None:
    prefs = {
        "energy_sources": [
            *GRID_ONLY_PREFS["energy_sources"],
            {
                "type": "battery",
                "stat_energy_from": "sensor.battery_a_discharge_kwh",
                "stat_energy_to": "sensor.battery_a_charge_kwh",
            },
            {
                "type": "battery",
                "stat_energy_from": "sensor.battery_b_discharge_kwh",
                "stat_energy_to": "sensor.battery_b_charge_kwh",
            },
        ]
    }
    result, _ = _discover(
        prefs,
        entities=[
            _entity(
                "sensor.battery_a_charge_kwh",
                device_id="battery-a",
                platform="huawei_solar",
                unique_id="a_charge",
            ),
            _entity(
                "sensor.battery_a_discharge_kwh",
                device_id="battery-a",
                platform="huawei_solar",
                unique_id="a_discharge",
            ),
            _entity(
                "sensor.zzz_state_of_charge",
                device_id="battery-a",
                platform="huawei_solar",
                unique_id="state_of_charge",
                original_device_class="battery",
                unit="%",
            ),
            _entity(
                "sensor.battery_b_charge_kwh",
                device_id="battery-b",
                platform="huawei_solar",
                unique_id="b_charge",
            ),
            _entity(
                "sensor.battery_b_discharge_kwh",
                device_id="battery-b",
                platform="huawei_solar",
                unique_id="b_discharge",
            ),
            _entity(
                "sensor.aaa_state_of_charge",
                device_id="battery-b",
                platform="huawei_solar",
                unique_id="state_of_charge",
                original_device_class="battery",
                unit="%",
            ),
        ],
        devices=[
            _device("battery-a", name="Battery A", manufacturer="Huawei", model="LUNA2000"),
            _device("battery-b", name="Battery B", manufacturer="Huawei", model="LUNA2000"),
        ],
        states=[
            _state("sensor.zzz_state_of_charge", "61", device_class="battery", unit="%"),
            _state("sensor.aaa_state_of_charge", "44", device_class="battery", unit="%"),
        ],
    )
    assert result.config is not None
    assert result.config.entities.battery_soc == "sensor.zzz_state_of_charge"
    assert any(
        note == "Auto-detected battery charge percent sensor: sensor.zzz_state_of_charge."
        for note in result.notes
    )


def test_connect_passes_websocket_max_size(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_connect(url: str, **kwargs: object) -> object:
        captured["url"] = url
        captured.update(kwargs)
        return object()

    monkeypatch.setattr("websockets.sync.client.connect", fake_connect)
    socket = _connect("ws://ha.local:8123/api/websocket", 5.0)

    assert socket is not None
    assert captured["url"] == "ws://ha.local:8123/api/websocket"
    assert captured["proxy"] is None
    max_size = captured["max_size"]
    assert isinstance(max_size, int)
    assert max_size >= 32 * 1024 * 1024


def test_failed_optional_lookups_record_redacted_notes() -> None:
    socket = FakeSocket(
        [
            {"type": "auth_required"},
            {"type": "auth_ok"},
            {"id": 1, "type": "result", "success": True, "result": GRID_ONLY_PREFS},
            {
                "id": 2,
                "type": "result",
                "success": False,
                "error": {
                    "code": "unauthorized",
                    "message": "registry blocked secret-token",
                },
            },
            {
                "id": 3,
                "type": "result",
                "success": False,
                "error": {
                    "code": "unauthorized",
                    "message": "devices blocked secret-token",
                },
            },
        ]
    )
    result = discover_energy_dashboard(
        "http://ha.local:8123",
        "secret-token",
        socket_factory=_factory(socket),
        states_fetcher=lambda: (_ for _ in ()).throw(
            RuntimeError("states down secret-token")
        ),
    )

    assert result.config is not None
    assert result.config.entities.grid_import == "sensor.grid_import_kwh"
    notes = " ".join(result.notes)
    assert "Automatic EV/battery sensor lookup may be incomplete" in notes
    assert "entity registry could not be read" in notes
    assert "device registry could not be read" in notes
    assert "current states could not be read" in notes
    assert "Skipped automatic EV/battery sensor lookup" not in notes
    assert "unauthorized" in notes or "registry blocked" in notes
    assert "secret-token" not in notes
    assert "secret-token" not in result.yaml_text
    assert "[REDACTED]" in notes


def test_http_states_failure_records_redacted_note() -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/api/states"
        return httpx.Response(401, json={"message": "unauthorized secret-token"})

    socket = _auth_ok_prefs(GRID_ONLY_PREFS, entities=[], devices=[])
    result = discover_energy_dashboard(
        "http://ha.local:8123",
        "secret-token",
        socket_factory=_factory(socket),
        http_transport=httpx.MockTransport(handler),
    )

    assert result.config is not None
    assert result.config.entities.grid_import == "sensor.grid_import_kwh"
    notes = " ".join(result.notes)
    assert "Automatic EV/battery sensor lookup may be incomplete" in notes
    assert "current states could not be read" in notes
    assert "401" in notes
    assert "secret-token" not in notes
    assert "secret-token" not in result.yaml_text


def test_payload_too_big_skips_duplicate_device_registry_error() -> None:
    from websockets.exceptions import PayloadTooBig

    class OversizedSocket(FakeSocket):
        def send(self, message: str) -> None:
            parsed = json.loads(message)
            if parsed.get("type") == "config/device_registry/list":
                raise AssertionError("device registry requested after closed socket")
            super().send(message)

        def recv(self, timeout: float | None = None) -> str:
            if not self.incoming:
                raise PayloadTooBig(2_000_000, 1_048_576)
            return super().recv(timeout)

    socket = OversizedSocket(
        [
            {"type": "auth_required"},
            {"type": "auth_ok"},
            {"id": 1, "type": "result", "success": True, "result": GRID_ONLY_PREFS},
        ]
    )
    result = discover_energy_dashboard(
        "http://ha.local:8123",
        "secret-token",
        socket_factory=_factory(socket),
        states_fetcher=_offline_states,
    )

    assert result.config is not None
    lookup_notes = [
        note
        for note in result.notes
        if "Automatic EV/battery sensor lookup may be incomplete" in note
    ]
    assert len(lookup_notes) == 1
    assert "entity registry could not be read" in lookup_notes[0]
    assert "PayloadTooBig" in lookup_notes[0]
    assert all("Skipped automatic EV/battery sensor lookup" not in note for note in result.notes)
    assert all("device registry" not in note for note in result.notes)
    assert {"id": 3, "type": "config/device_registry/list"} not in socket.sent
    assert "secret-token" not in " ".join(result.notes)


_SCAN_TOKEN = "scan-secret-token"
_SCAN_STATES = [_state("sensor.house_power", "640", device_class="power", unit="W")]
_SCAN_REGISTRY = [{"entity_id": "sensor.house_power", "platform": "demo"}]


def _states_transport(
    requests: list[httpx.Request], *, status: int = 200, payload: object = None
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, json=_SCAN_STATES if payload is None else payload)

    return httpx.MockTransport(handler)


def _scan_socket(registry: object = None, *, success: bool = True) -> FakeSocket:
    reply: dict[str, object] = {"id": 1, "type": "result", "success": success}
    if success:
        reply["result"] = _SCAN_REGISTRY if registry is None else registry
    else:
        reply["error"] = {"message": f"blocked for {_SCAN_TOKEN}"}
    return FakeSocket([{"type": "auth_required"}, {"type": "auth_ok"}, reply])


@pytest.fixture
def scan_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HA_URL", "http://ha.local:8123")
    monkeypatch.setenv("HA_TOKEN", _SCAN_TOKEN)
    monkeypatch.delenv("SUPERVISOR_TOKEN", raising=False)


def test_discovery_fills_inventory_from_one_read_only_states_get() -> None:
    requests: list[httpx.Request] = []
    socket = _auth_ok_prefs(FULL_PREFS, entities=_SCAN_REGISTRY, devices=[])
    result = discover_energy_dashboard(
        "http://ha.local:8123",
        "secret-token",
        socket_factory=_factory(socket),
        http_transport=_states_transport(requests),
    )

    assert result.inventory is not None
    assert [entity.entity_id for entity in result.inventory.entities] == ["sensor.house_power"]
    assert [(request.method, request.url.path) for request in requests] == [
        ("GET", "/api/states")
    ]
    assert [message["type"] for message in socket.sent] == [
        "auth",
        "energy/get_prefs",
        "config/entity_registry/list",
        "config/device_registry/list",
    ]


def test_discovery_with_nothing_relevant_has_an_empty_inventory() -> None:
    result, _socket = _discover(FULL_PREFS, entities=[], devices=[], states=[])

    assert result.inventory is not None
    assert result.inventory.entities == ()


def test_discovery_without_a_config_still_has_an_inventory() -> None:
    result, _socket = _discover(
        {"energy_sources": []}, entities=_SCAN_REGISTRY, devices=[], states=_SCAN_STATES
    )

    assert result.config is None
    assert result.inventory is not None
    assert result.inventory.counts() == {"power": 1}


@pytest.mark.parametrize(
    "fetcher",
    [
        lambda: (_ for _ in ()).throw(RuntimeError("states down")),
        lambda: None,
        lambda: "not a list",
    ],
)
def test_discovery_states_failure_leaves_inventory_unset(fetcher: object) -> None:
    result, _socket = _discover(
        FULL_PREFS, entities=_SCAN_REGISTRY, devices=[], states_fetcher=fetcher
    )

    assert result.config is not None
    assert result.inventory is None


def test_discovery_registry_failure_leaves_inventory_unset() -> None:
    result, _socket = _discover(
        FULL_PREFS, entity_error=True, devices=[], states=_SCAN_STATES
    )

    assert result.config is not None
    assert result.inventory is None
    assert any("entity registry" in note for note in result.notes)


def test_discovery_survives_a_scan_bug_without_logging_state_data(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(*_args: object) -> None:
        raise RuntimeError("raw-state-content")

    monkeypatch.setattr("energy_advisor.inventory.discovery.sanitize_states", boom)
    result, _socket = _discover(
        FULL_PREFS, entities=_SCAN_REGISTRY, devices=[], states=_SCAN_STATES
    )

    assert result.config is not None
    assert result.inventory is None
    assert "Home inventory scan failed: RuntimeError" in caplog.text
    assert "raw-state-content" not in caplog.text


@pytest.mark.usefixtures("scan_env")
def test_scan_reads_only_the_entity_registry_and_states() -> None:
    requests: list[httpx.Request] = []
    socket = _scan_socket()
    inventory = scan_home_inventory_from_env(
        socket_factory=_factory(socket), http_transport=_states_transport(requests)
    )

    assert inventory is not None
    assert inventory.counts() == {"power": 1}
    assert socket.sent == [
        {"type": "auth", "access_token": _SCAN_TOKEN},
        {"id": 1, "type": "config/entity_registry/list"},
    ]
    assert [(request.method, request.url.path) for request in requests] == [
        ("GET", "/api/states")
    ]
    assert socket.closed is True


@pytest.mark.usefixtures("scan_env")
def test_climate_scan_returns_only_filtered_climate_entities() -> None:
    registry = [
        {"entity_id": "climate.living"},
        {"entity_id": "climate.hidden", "hidden_by": "user"},
        {"entity_id": "climate.disabled", "disabled_by": "user"},
        {"entity_id": "climate.diagnostic", "entity_category": "diagnostic"},
        {"entity_id": "climate.phone", "platform": "mobile_app"},
    ]
    states = [
        {"entity_id": entry["entity_id"], "state": "off", "attributes": {}}
        for entry in registry
    ] + _SCAN_STATES
    requests: list[httpx.Request] = []
    socket = _scan_socket(registry)

    inventory = scan_climate_inventory_from_env(
        socket_factory=_factory(socket),
        http_transport=_states_transport(requests, payload=states),
    )

    assert inventory is not None
    assert [(item.entity_id, item.capability) for item in inventory.entities] == [
        ("climate.living", "climate")
    ]
    assert socket.sent == [
        {"type": "auth", "access_token": _SCAN_TOKEN},
        {"id": 1, "type": "config/entity_registry/list"},
    ]
    assert [(request.method, request.url.path) for request in requests] == [
        ("GET", "/api/states")
    ]


@pytest.mark.usefixtures("scan_env")
@pytest.mark.parametrize(
    ("registry", "states", "expected"),
    [
        ([{"entity_id": "sensor.a"}], _SCAN_STATES, HomeInventory()),
        ([], _SCAN_STATES, None),
        ([{"entity_id": "sensor.a"}], None, None),
    ],
    ids=["no-climate", "empty-registry", "no-states"],
)
def test_climate_scan_empty_versus_unread(
    registry: list[dict[str, str]], states: object, expected: HomeInventory | None
) -> None:
    inventory = scan_climate_inventory_from_env(
        socket_factory=_factory(_scan_socket(registry)), states_fetcher=lambda: states
    )

    assert inventory == expected


@pytest.mark.usefixtures("scan_env")
@pytest.mark.parametrize(
    "socket",
    [
        lambda: FakeSocket([{"type": "auth_required"}, {"type": "auth_invalid"}]),
        lambda: FakeSocket([{"type": "nonsense"}]),
        lambda: _scan_socket(success=False),
        lambda: _scan_socket("not a list"),
    ],
    ids=["auth", "protocol", "registry-error", "registry-payload"],
)
def test_scan_registry_side_failures_return_none(
    socket: Callable[[], FakeSocket], caplog: pytest.LogCaptureFixture
) -> None:
    fake = socket()
    requests: list[httpx.Request] = []
    with caplog.at_level(logging.DEBUG):
        inventory = scan_home_inventory_from_env(
            socket_factory=_factory(fake), http_transport=_states_transport(requests)
        )

    assert inventory is None
    assert requests == []
    assert fake.closed is True
    assert "Home inventory scan" in caplog.text
    assert _SCAN_TOKEN not in caplog.text


@pytest.mark.usefixtures("scan_env")
def test_scan_connection_failure_redacts_the_token(caplog: pytest.LogCaptureFixture) -> None:
    def refuse(url: str) -> FakeSocket:
        raise OSError(f"refused {url}?token={_SCAN_TOKEN}")

    with caplog.at_level(logging.DEBUG):
        assert scan_home_inventory_from_env(socket_factory=refuse) is None

    assert "[REDACTED]" in caplog.text
    assert _SCAN_TOKEN not in caplog.text


def test_scan_invalid_url_returns_none(
    scan_env: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("HA_URL", "ha.local")

    assert scan_home_inventory_from_env() is None
    assert "base_url" in caplog.text


@pytest.mark.usefixtures("scan_env")
@pytest.mark.parametrize(
    "options",
    [
        {"states_fetcher": lambda: (_ for _ in ()).throw(RuntimeError(_SCAN_TOKEN))},
        {"states_fetcher": lambda: None},
        {"states_fetcher": lambda: "not a list"},
        {"http_transport": _states_transport([], status=500)},
    ],
    ids=["raises", "none", "payload", "http-500"],
)
def test_scan_states_failures_return_none(
    options: dict[str, object], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG):
        inventory = scan_home_inventory_from_env(
            socket_factory=_factory(_scan_socket()), **options
        )

    assert inventory is None
    assert "current states could not be read" in caplog.text
    assert _SCAN_TOKEN not in caplog.text


def test_scan_without_credentials_returns_none_and_does_not_connect(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    for name in ("HA_URL", "HA_TOKEN", "SUPERVISOR_TOKEN"):
        monkeypatch.delenv(name, raising=False)

    def refuse(url: str) -> FakeSocket:
        raise AssertionError(f"unexpected connection to {url}")

    assert scan_home_inventory_from_env(socket_factory=refuse) is None
    assert "Home inventory scan skipped" in caplog.text


@pytest.mark.parametrize(
    ("role", "grid", "extra"),
    [
        ("grid_import", {"stat_energy_from": "person.alex", "number_energy_price": 0.2}, []),
        (
            "import_price_entity",
            {"stat_energy_from": "sensor.grid", "entity_energy_price": "person.alex"},
            [],
        ),
        (
            "solar_production",
            {"stat_energy_from": "sensor.grid", "number_energy_price": 0.2},
            [{"type": "solar", "stat_energy_from": "person.alex"}],
        ),
    ],
)
def test_private_entity_in_energy_prefs_is_a_warning_not_a_crash(
    role: str, grid: dict, extra: list
) -> None:
    result = map_energy_prefs({"energy_sources": [{"type": "grid", **grid}, *extra]})

    assert result.config is None
    assert any("private domain" in warning and role in warning for warning in result.warnings)


def _assert_demo_filtered(inventory: HomeInventory | None) -> None:
    assert inventory is not None
    ids = {entity.entity_id for entity in inventory.entities}
    assert [entity_id for entity_id in ids if "exemplar" in entity_id] == []
    assert {"climate.living_room", "switch.wallbox_charging", "switch.desk_plug"} <= ids


def test_discovery_passes_the_entity_registry_to_the_privacy_filter() -> None:
    result, _socket = _discover(
        FULL_PREFS,
        entities=demo_entity_registry(),
        devices=[],
        states=demo_inventory_states(),
    )

    _assert_demo_filtered(result.inventory)


@pytest.mark.usefixtures("scan_env")
def test_scan_passes_the_entity_registry_to_the_privacy_filter() -> None:
    inventory = scan_home_inventory_from_env(
        socket_factory=_factory(_scan_socket(demo_entity_registry())),
        states_fetcher=demo_inventory_states,
    )

    _assert_demo_filtered(inventory)


_JUNK_REGISTRIES = [[], ["junk"], [{"nope": 1}], [{"entity_id": 7}]]


@pytest.mark.parametrize("registry", _JUNK_REGISTRIES)
def test_discovery_with_an_unusable_registry_has_no_inventory(registry: list[object]) -> None:
    result, _socket = _discover(
        FULL_PREFS, entities=registry, devices=[], states=_SCAN_STATES
    )

    assert result.inventory is None


@pytest.mark.usefixtures("scan_env")
@pytest.mark.parametrize("registry", _JUNK_REGISTRIES)
def test_scan_with_an_unusable_registry_returns_none(registry: list[object]) -> None:
    inventory = scan_home_inventory_from_env(
        socket_factory=_factory(_scan_socket(registry)),
        states_fetcher=lambda: _SCAN_STATES,
    )

    assert inventory is None


_HEATING = "climate.living_room"
_WALLBOX = "switch.wallbox_charging"
_PLUG = "switch.desk_plug"


def _related_reply(message_id: int, result: object) -> dict[str, object]:
    return {"id": message_id, "type": "result", "success": True, "result": result}


def _related_error(message_id: int, code: str, message: str) -> dict[str, object]:
    return {
        "id": message_id,
        "type": "result",
        "success": False,
        "error": {"code": code, "message": message},
    }


def _related_socket(*replies: dict[str, object]) -> FakeSocket:
    return FakeSocket([{"type": "auth_required"}, {"type": "auth_ok"}, *replies])


def _read_related(socket: FakeSocket, *entity_ids: str) -> dict[str, tuple[str, ...]]:
    return read_related_automations_from_env(entity_ids, socket_factory=_factory(socket))


def _search(message_id: int, entity_id: str) -> dict[str, object]:
    return {
        "id": message_id,
        "type": "search/related",
        "item_type": "entity",
        "item_id": entity_id,
    }


@pytest.mark.usefixtures("scan_env")
def test_related_sends_only_auth_and_search_related() -> None:
    socket = _related_socket(_related_reply(1, {}), _related_reply(2, {}))

    _read_related(socket, _HEATING, _WALLBOX, _HEATING)

    assert socket.sent == [
        {"type": "auth", "access_token": _SCAN_TOKEN},
        _search(1, _HEATING),
        _search(2, _WALLBOX),
    ]
    assert socket.closed is True


@pytest.mark.usefixtures("scan_env")
def test_related_keeps_only_automation_ids() -> None:
    reply = {
        "automation": [
            "automation.night_setback",
            "automation.away_mode",
            "automation.Exemplar Name",
            "person.alex_exemplar",
            7,
        ],
        "person": ["person.alex_exemplar"],
        "area": ["exemplar_bedroom"],
        "device": ["exemplar-device-id"],
        "script": ["script.exemplar"],
        "label": ["exemplar_label"],
    }

    related = _read_related(_related_socket(_related_reply(1, reply)), _HEATING)

    assert related == {_HEATING: ("automation.away_mode", "automation.night_setback")}


@pytest.mark.usefixtures("scan_env")
@pytest.mark.parametrize("result", [{}, {"area": ["kitchen"]}, {"automation": []}])
def test_related_empty_result_is_checked(result: dict[str, object]) -> None:
    related = _read_related(_related_socket(_related_reply(1, result)), _HEATING)

    assert related == {_HEATING: ()}


@pytest.mark.usefixtures("scan_env")
@pytest.mark.parametrize(
    "listed",
    [[123, {"entity_id": "automation.night_setback"}], ["automation.Night"]],
)
def test_related_list_without_a_valid_id_is_unknown(listed: list[object]) -> None:
    socket = _related_socket(
        _related_reply(1, {"automation": listed}), _related_reply(2, {})
    )

    assert _read_related(socket, _HEATING, _WALLBOX) == {_WALLBOX: ()}


@pytest.mark.usefixtures("scan_env")
@pytest.mark.parametrize("code", ["unknown_command", "unknown_error"])
def test_related_error_leaves_entity_unknown(code: str) -> None:
    socket = _related_socket(
        _related_error(1, code, "Unknown command."), _related_reply(2, {})
    )

    assert _read_related(socket, _HEATING, _WALLBOX) == {_WALLBOX: ()}


@pytest.mark.usefixtures("scan_env")
def test_related_timeout_keeps_earlier_answers() -> None:
    class StallingSocket(FakeSocket):
        def recv(self, timeout: float | None = None) -> str:
            if not self.incoming:
                raise TimeoutError("stalled")
            return super().recv(timeout)

    socket = StallingSocket(
        [{"type": "auth_required"}, {"type": "auth_ok"}, _related_reply(1, {})]
    )

    assert _read_related(socket, _HEATING, _WALLBOX, _PLUG) == {_HEATING: ()}
    assert [message.get("item_id") for message in socket.sent[1:]] == [_HEATING, _WALLBOX]
    assert socket.closed is True


@pytest.mark.usefixtures("scan_env")
def test_related_lost_connection_keeps_earlier_answers() -> None:
    class DroppingSocket(FakeSocket):
        def send(self, message: str) -> None:
            if not self.incoming:
                raise ConnectionResetError("reset by peer")
            super().send(message)

    socket = DroppingSocket(
        [{"type": "auth_required"}, {"type": "auth_ok"}, _related_reply(1, {})]
    )

    assert _read_related(socket, _HEATING, _WALLBOX, _PLUG) == {_HEATING: ()}


@pytest.mark.usefixtures("scan_env")
@pytest.mark.parametrize(
    "result",
    [None, [], "automation.a", {"automation": "automation.a"}, {"automation": None}],
)
def test_related_malformed_payload_is_unknown(result: object) -> None:
    socket = _related_socket(_related_reply(1, result), _related_reply(2, {}))

    assert _read_related(socket, _HEATING, _WALLBOX) == {_WALLBOX: ()}


def test_related_without_credentials_does_not_connect(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    for name in ("HA_URL", "HA_TOKEN", "SUPERVISOR_TOKEN"):
        monkeypatch.delenv(name, raising=False)

    def refuse(url: str) -> FakeSocket:
        raise AssertionError(f"unexpected connection to {url}")

    assert read_related_automations_from_env([_HEATING], socket_factory=refuse) == {}
    assert "Related automation check skipped" in caplog.text


@pytest.mark.usefixtures("scan_env")
def test_related_without_entities_does_not_connect() -> None:
    def refuse(url: str) -> FakeSocket:
        raise AssertionError(f"unexpected connection to {url}")

    assert read_related_automations_from_env([], socket_factory=refuse) == {}


@pytest.mark.usefixtures("scan_env")
def test_related_failure_redacts_the_token(caplog: pytest.LogCaptureFixture) -> None:
    def refuse(url: str) -> FakeSocket:
        raise OSError(f"refused {url}?token={_SCAN_TOKEN}")

    socket = _related_socket(_related_error(1, "unknown_error", f"bad {_SCAN_TOKEN}"))

    with caplog.at_level(logging.DEBUG):
        assert read_related_automations_from_env([_HEATING], socket_factory=refuse) == {}
        assert _read_related(socket, _HEATING) == {}

    assert caplog.text.count("Related automations could not be read: DiscoveryError") == 2
    assert _SCAN_TOKEN not in caplog.text


@pytest.mark.usefixtures("scan_env")
def test_related_failure_never_logs_the_error_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    detail = "automation.alex_bedtime blocked for person.alex_exemplar"

    def refuse(url: str) -> FakeSocket:
        raise OSError(detail)

    socket = _related_socket(_related_error(1, "unknown_error", detail))

    with caplog.at_level(logging.DEBUG):
        assert read_related_automations_from_env([_HEATING], socket_factory=refuse) == {}
        assert _read_related(socket, _HEATING) == {}

    assert caplog.text.count("Related automations could not be read: DiscoveryError") == 2
    assert "alex_bedtime" not in caplog.text
    assert "alex_exemplar" not in caplog.text


@pytest.mark.usefixtures("scan_env")
def test_related_rejected_login_is_unknown() -> None:
    socket = FakeSocket([{"type": "auth_required"}, {"type": "auth_invalid"}])

    assert _read_related(socket, _HEATING) == {}
    assert socket.closed is True


def test_related_invalid_url_is_unknown(
    scan_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HA_URL", "ha.local")

    assert read_related_automations_from_env([_HEATING]) == {}


@pytest.mark.usefixtures("scan_env")
def test_related_timeout_bounds_the_whole_session(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, float] = {}
    waits: list[float] = []

    class TimedSocket(FakeSocket):
        def recv(self, timeout: float | None = None) -> str:
            assert timeout is not None
            waits.append(timeout)
            return super().recv(timeout)

    def fake_connect(url: str, **kwargs: float) -> FakeSocket:
        captured.update(kwargs)
        return TimedSocket(
            [{"type": "auth_required"}, {"type": "auth_ok"}, _related_reply(1, {})]
        )

    monkeypatch.setattr("websockets.sync.client.connect", fake_connect)

    assert read_related_automations_from_env([_HEATING], timeout=3.0) == {_HEATING: ()}
    assert captured["open_timeout"] + captured["close_timeout"] <= 3.0
    assert max(waits) <= captured["open_timeout"]


def test_command_params_cannot_replace_the_type() -> None:
    socket = FakeSocket([_related_reply(4, {})])

    _command(
        socket,
        4,
        "search/related",
        "secret-token",
        deadline=10**9,
        params={"type": "energy/save_prefs", "id": "99", "item_id": _HEATING},
    )

    assert socket.sent == [{"id": 4, "type": "search/related", "item_id": _HEATING}]


def test_demo_related_automations_reports_every_entity_as_checked() -> None:
    assert demo_related_automations([_HEATING, _WALLBOX]) == {_HEATING: (), _WALLBOX: ()}
