"""Capability classification of privacy-safe states. No network."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from energy_advisor.demo_data import (
    DEMO_ENTITIES,
    demo_entity_registry,
    demo_home_inventory,
    demo_inventory_states,
)
from energy_advisor.inventory.classifier import classify_states
from energy_advisor.inventory.privacy import SafeState, sanitize_states


def _state(
    entity_id: str,
    state: str = "on",
    *,
    device_class: str | None = None,
    unit: str | None = None,
    name: str | None = None,
    temperature: float | None = None,
) -> SafeState:
    return SafeState(
        entity_id=entity_id,
        domain=entity_id.partition(".")[0],
        state=state,
        device_class=device_class,
        unit_of_measurement=unit,
        friendly_name=name,
        temperature=temperature,
    )


def _capability(state: SafeState) -> str | None:
    entities = classify_states([state]).entities
    return entities[0].capability if entities else None


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        (_state("climate.living_room", "heat"), "climate"),
        (_state("water_heater.tank", "eco"), "water_heater"),
        (_state("automation.night_heat"), "automation"),
        (_state("binary_sensor.kitchen", device_class="window"), "opening"),
        (_state("binary_sensor.front", device_class="door"), "opening"),
        (_state("binary_sensor.skylight", "off", device_class="opening"), "opening"),
        (_state("switch.wallbox_charging"), "ev_control"),
        (_state("switch.desk", device_class="outlet"), "plug"),
        (_state("number.flow", "45", device_class="temperature", unit="°C"), "setpoint"),
        (_state("number.flow", "110", unit="°F"), "setpoint"),
        (_state("sensor.a", "1", device_class="energy", unit="kWh"), "energy"),
        (_state("sensor.a", "1", device_class="power", unit="W"), "power"),
        (_state("sensor.a", "1", device_class="gas", unit="kWh"), "gas"),
        (_state("sensor.a", "1", device_class="water", unit="L"), "water"),
        (_state("sensor.a", "1", device_class="temperature", unit="°F"), "temperature"),
        (_state("sensor.a", "1", device_class="battery", unit="%"), "battery"),
        (_state("sensor.a", "1", device_class="monetary", unit="EUR/kWh"), "price"),
    ],
)
def test_each_domain_and_device_class(state: SafeState, expected: str) -> None:
    assert _capability(state) == expected


@pytest.mark.parametrize(
    ("entity_id", "unit", "expected"),
    [
        ("sensor.a", "kWh", "energy"),
        ("sensor.a", "KWH", "energy"),
        ("sensor.a", "Wh", "energy"),
        ("sensor.a", "MWh", "energy"),
        ("sensor.a", "mWh", None),
        ("sensor.a", "mwh", None),
        ("sensor.a", "W", "power"),
        ("sensor.a", "kW", "power"),
        ("sensor.a", "mW", None),
        ("sensor.a", "MW", None),
        ("sensor.a", "°C", "temperature"),
        ("sensor.a", "℉", "temperature"),
        ("sensor.a", "C", None),
        ("sensor.a", "EUR/kWh", "price"),
        ("sensor.a", "€ / kWh", "price"),
        ("sensor.a", "EUR", None),
        ("sensor.gas_meter", "m³", "gas"),
        ("sensor.water_meter", "m3", "water"),
        ("sensor.meter", "m³", None),
        ("sensor.gas_water_heater", "m³", None),
        ("sensor.gasto", "m³", None),
        ("sensor.home_battery", "%", "battery"),
        ("sensor.pack_soc", "%", "battery"),
        ("sensor.humidity", "%", None),
    ],
)
def test_unit_fallback_without_device_class(
    entity_id: str, unit: str, expected: str | None
) -> None:
    assert _capability(_state(entity_id, "1", unit=unit)) == expected


@pytest.mark.parametrize(
    "state",
    [
        _state("sensor.a", "1", device_class="energy_storage", unit="kWh"),
        _state("sensor.a", "1", device_class="monetary", unit="EUR"),
        _state("sensor.a", "1"),
        _state("number.volume", "1", unit="%"),
        _state("binary_sensor.garage", device_class="garage_door"),
        _state("binary_sensor.front_door"),
    ],
)
def test_entities_without_an_energy_capability_are_dropped(state: SafeState) -> None:
    assert _capability(state) is None


@pytest.mark.parametrize(
    ("entity_id", "name", "expected"),
    [
        ("switch.garage", "Easee charging", "ev_control"),
        ("switch.ev_charger", None, "ev_control"),
        ("switch.ev_charger", "[REDACTED]", "ev_other"),
        ("switch.car_charger_outlet", None, "ev_other"),
        ("switch.phone_charger", "Phone charger", None),
        ("switch.wallbox", "Phone charger", None),
        ("switch.phone_charger_plug", None, "plug"),
        ("switch.solar_charger", "Wallbox solar charger", None),
        ("switch.kebab_grill", None, None),
        ("switch.oscar_charger", None, None),
        ("switch.prevsearch", None, None),
        ("switch.wallbox_cable_lock", None, "ev_other"),
        ("switch.wallbox_status_led", None, "ev_other"),
        ("switch.zaptec_plug_and_charge", None, "ev_other"),
        ("switch.wallbox_pulsar", None, "ev_other"),
        ("switch.wallbox", "Wallbox [REDACTED]", "ev_other"),
        ("switch.wallbox", "Wallbox \u51b7\u8535\u5eab", "ev_other"),
        ("switch.wallbox", "Wallbox nevera", "ev_other"),
        ("switch.wallbox_nevera", "Wallbox", "ev_other"),
        ("switch.wallbox_2", "Cargador del veh\u00edculo", "ev_control"),
        ("switch.cargar_coche", "Wallbox garaje", "ev_control"),
        ("switch.easee_charger_enabled", "Easee charger enabled", "ev_control"),
        ("switch.wallbox", "Wallbox \U0001f512", "ev_other"),
        ("switch.wallbox", "Wallbox \u2744", "ev_other"),
        ("switch.wallbox", "Wallbox \u2298", "ev_other"),
        ("switch.wallbox", "Wallbox \u20ac", "ev_other"),
        ("switch.go_e_charger", "Garage", "ev_control"),
        # Generic Spanish names only count towards ambiguity.
        ("switch.cargador_coche", "Cargador coche", "ev_other"),
        ("switch.relay", "Cargador de coche", "ev_other"),
        ("switch.relay", "Cargador del veh\u00edculo", "ev_other"),
        ("switch.cargador_coche", "Cargador coche phone", None),
        ("switch.cargador_movil", "Cargador movil", None),
    ],
)
def test_ev_control_switches(entity_id: str, name: str | None, expected: str | None) -> None:
    assert _capability(_state(entity_id, name=name)) == expected


@pytest.mark.parametrize(
    ("entity_id", "name", "device_class", "expected"),
    [
        ("switch.fridge", "Fridge", "switch", None),
        ("switch.router", None, "switch", None),
        ("switch.unplugged_alert", None, None, None),
        ("switch.desk", "Desk socket", "switch", "plug"),
        ("switch.tv_plug", None, None, "plug"),
    ],
)
def test_plug_needs_outlet_class_or_wording(
    entity_id: str, name: str | None, device_class: str | None, expected: str | None
) -> None:
    assert _capability(_state(entity_id, name=name, device_class=device_class)) == expected


@pytest.mark.parametrize("reading", ["unavailable", "unknown"])
def test_devices_that_are_not_reporting_are_kept_as_unavailable(reading: str) -> None:
    states = [
        _state("climate.living_room", reading),
        _state("number.flow", reading, device_class="temperature"),
        _state("switch.ev_charger", reading),
        _state("switch.fridge", reading),
    ]
    entities = classify_states(states).entities
    assert [(item.capability, item.state, item.available) for item in entities] == [
        ("climate", reading, False),
        ("setpoint", reading, False),
        ("ev_control", reading, False),
    ]


def test_reporting_device_is_available() -> None:
    assert classify_states([_state("switch.ev_charger", "off")]).entities[0].available


def test_unavailable_charger_still_counts_towards_ambiguity() -> None:
    inventory = classify_states(
        [_state("switch.wallbox", "unavailable"), _state("switch.ev_charger")]
    )
    assert [item.available for item in inventory.by_capability("ev_control")] == [True, False]
    assert inventory.counts() == {"ev_control": 2}


def test_order_does_not_change_the_inventory_or_counts() -> None:
    states = [
        _state("switch.ev_charger"),
        _state("climate.b", "heat", temperature=70.0),
        _state("climate.a", "off"),
    ]
    inventory = classify_states(states)
    assert inventory == classify_states(states[::-1])
    assert [item.entity_id for item in inventory.entities] == [
        "climate.a",
        "climate.b",
        "switch.ev_charger",
    ]
    assert list(inventory.counts().items()) == [("climate", 2), ("ev_control", 1)]
    assert [item.entity_id for item in inventory.by_capability("climate")] == [
        "climate.a",
        "climate.b",
    ]
    assert inventory.by_capability("climate")[1].temperature == 70.0
    assert inventory.by_capability("plug") == ()
    with pytest.raises(FrozenInstanceError):
        inventory.entities[0].state = "heat"  # type: ignore[misc]


def test_raw_mappings_are_rejected() -> None:
    raw = {"entity_id": "climate.a", "state": "heat", "attributes": {}}
    with pytest.raises(TypeError, match="SafeState"):
        classify_states([raw])  # type: ignore[list-item]


def test_sanitized_states_classify() -> None:
    raw = [
        {
            "entity_id": "sensor.gas_meter",
            "state": "12.5",
            "attributes": {"unit_of_measurement": "m³", "latitude": 41.1},
        }
    ]
    assert classify_states(sanitize_states(raw)).counts() == {"gas": 1}


def test_demo_inventory_has_the_expected_capabilities() -> None:
    inventory = demo_home_inventory()

    assert inventory.counts() == {
        "automation": 1,
        "climate": 1,
        "energy": 4,
        "ev_control": 1,
        "opening": 1,
        "plug": 1,
        "power": 1,
        "temperature": 1,
        "water_heater": 1,
    }
    [climate] = inventory.by_capability("climate")
    assert (climate.hvac_action, climate.temperature) == ("heating", 21.0)
    [window] = inventory.by_capability("opening")
    assert (window.device_class, window.state) == ("window", "on")
    energy_ids = {entity.entity_id for entity in inventory.by_capability("energy")}
    assert energy_ids == {
        DEMO_ENTITIES.grid_import,
        DEMO_ENTITIES.grid_export,
        DEMO_ENTITIES.solar_production,
        DEMO_ENTITIES.ev_charger,
    }


def test_demo_private_decoys_never_reach_the_inventory() -> None:
    markers = ("exemplar", "0.123456", "0.654321", "nowhereville", "camera", "token")
    raw = repr((demo_inventory_states(), demo_entity_registry())).lower()
    assert all(marker in raw for marker in markers)

    inventory = repr(demo_home_inventory()).lower()

    assert [marker for marker in markers if marker in inventory] == []


def test_outlet_class_is_never_ev_control() -> None:
    state = _state("switch.wallbox_charging", device_class="outlet")
    assert _capability(state) == "plug"
