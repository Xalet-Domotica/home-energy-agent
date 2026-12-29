"""Tests for the inventory privacy boundary."""

from __future__ import annotations

import ast
import dataclasses
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from energy_advisor.inventory.privacy import (
    PRIVATE_DOMAINS,
    SafeClimateSample,
    SafeState,
    _scrub,
    is_private_entity_id,
    sanitize_climate_sample,
    sanitize_states,
)

_SRC = Path(__file__).resolve().parents[1] / "src"


def _state(entity_id: str, state: Any = "1", **attributes: Any) -> dict[str, Any]:
    return {"entity_id": entity_id, "state": state, "attributes": attributes}


def _one(entity_id: str, state: Any = "1", **attributes: Any) -> SafeState:
    (safe,) = sanitize_states([_state(entity_id, state, **attributes)])
    return safe


def test_allowlisted_fields_are_kept() -> None:
    assert _one(
        "climate.living_room",
        "heat",
        friendly_name="Living room",
        temperature=21.5,
        hvac_action="heating",
    ) == SafeState(
        entity_id="climate.living_room",
        domain="climate",
        state="heat",
        friendly_name="Living room",
        temperature=21.5,
        hvac_action="heating",
    )
    sensor = _one(
        "sensor.grid_import",
        "1234.5",
        device_class="energy",
        unit_of_measurement="kWh",
        state_class="total_increasing",
    )
    assert (sensor.state, sensor.device_class) == ("1234.5", "energy")
    assert (sensor.unit_of_measurement, sensor.state_class) == ("kWh", "total_increasing")


def test_safe_state_is_frozen_and_has_no_raw_attributes() -> None:
    safe = _one("switch.plug", "on", latitude=41.1)
    assert {field.name for field in dataclasses.fields(safe)} == {
        "entity_id",
        "domain",
        "state",
        "device_class",
        "unit_of_measurement",
        "state_class",
        "friendly_name",
        "temperature",
        "hvac_action",
        "registry_names",
        "name_too_long",
        "name_unreadable",
        "name_hides_charger",
    }
    assert not hasattr(safe, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        safe.state = "off"  # type: ignore[misc]


@pytest.mark.parametrize("domain", sorted(PRIVATE_DOMAINS | {"light", "lock", "input_select"}))
def test_private_and_unlisted_domains_are_dropped(domain: str) -> None:
    assert sanitize_states([_state(f"{domain}.thing")]) == ()


def test_required_private_domains() -> None:
    assert {"person", "device_tracker", "zone", "camera", "calendar"} <= PRIVATE_DOMAINS


@pytest.mark.parametrize(
    ("entity_id", "private"),
    [
        ("person.alex", True),
        ("  Device_Tracker.Phone \n", True),
        ("ZONE.home", True),
        ("camera . door", True),
        ("sensor.power", False),
        ("tibber:energy", False),
        ("sensor:grid_import", False),
        ("person", False),
        ("", False),
    ],
)
def test_is_private_entity_id(entity_id: str, private: bool) -> None:
    assert is_private_entity_id(entity_id) is private


@pytest.mark.parametrize("device_class", ["occupancy", "presence", "motion", "moving"])
def test_presence_device_classes_are_dropped(device_class: str) -> None:
    states = [_state("binary_sensor.hall", "on", device_class=device_class)]
    assert sanitize_states(states) == ()
    plain = [_state("binary_sensor.hall", "on")]
    for key in ("device_class", "original_device_class"):
        registry = [{"entity_id": "binary_sensor.hall", key: device_class}]
        assert sanitize_states(plain, registry) == ()


def test_presence_sensors_without_device_class_are_dropped() -> None:
    states = [_state("sensor.porch_motion_count"), _state("binary_sensor.desk_presence", "on")]
    assert sanitize_states(states) == ()


@pytest.mark.parametrize(
    "entity_id",
    [
        "sensor.phone_geocoded_location",
        "sensor.phone_ssid",
        "sensor.phone_bssid",
        "sensor.phone_wi_fi_connection",
        "sensor.phone_wifi_name",
        "sensor.home_address",
        "sensor.car_latitude",
        "sensor.car_longitude",
        "number.home_lat",
    ],
)
def test_location_and_wifi_entities_are_dropped_even_when_numeric(entity_id: str) -> None:
    assert sanitize_states([_state(entity_id, "41.3851")]) == ()


def test_location_names_are_matched_in_friendly_and_registry_names() -> None:
    assert sanitize_states([_state("sensor.a", "2", friendly_name="Ubicación coche")]) == ()
    registry = [{"entity_id": "sensor.a", "original_name": "Wi-Fi name"}]
    assert sanitize_states([_state("sensor.a")], registry) == ()


def test_location_words_match_whole_words_only() -> None:
    assert _one("sensor.boiler_flow_longer_platform").state == "1"


def test_gps_entity_picture_and_tokens_never_survive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HA_TOKEN", "env-secret")
    states = [
        _state(
            "sensor.power",
            friendly_name="Power env-secret",
            latitude=41.385063,
            longitude=2.173404,
            gps_accuracy=12,
            entity_picture="/api/image/x?token=picture-secret",
            access_token="attribute-secret",
            device_class="env-secret",
            unit_of_measurement="env-secret",
            state_class="env-secret",
            hvac_action="env-secret",
        )
    ]
    text = repr(sanitize_states(states))
    assert "sensor.power" in text
    for leaked in ("secret", "41.385", "2.173", "entity_picture"):
        assert leaked not in text


@pytest.mark.parametrize(
    "secret",
    [
        "eyJhbGciOiJIUzI1NiJ9.eyJpc3MiOiJhYmMifQ.c2lnbmF0dXJl",
        "sk-proj-abcdefgh12345678",
        "a1b2c3d4e5f6a7b8c9d0e1f2",
        "Zx9Qm2Lp7Rt4Vw8Ky3Nb6Hd1",
        "Bearer abc123",
        "password: hunter2",
        "alex@example.com",
        "http://user:pw@cam.local/feed",
        "41.385063, 2.173404",
        "192.168.1.20",
        "AA:BB:CC:DD:EE:FF",
        "+34 600 123 456",
        "600.123.456",
        "(600) 123 456",
        "+34 (600) 123-456",
        "40.41 -3.70",
        "40.41, -3.70",
        "40,416775 -3,703790",
        "40,41 -3,70",
        "password hunter2",
    ],
)
def test_secrets_and_pii_in_friendly_names_are_redacted(secret: str) -> None:
    name = _one("sensor.power", friendly_name=f"Meter {secret}").friendly_name
    assert name is not None
    assert name.startswith("Meter") and "[REDACTED]" in name
    assert secret.split()[-1] not in name


@pytest.mark.parametrize(
    "name",
    [
        "Living room power",
        "Shelly Plug S 2 energy",
        "Water heater L1/L2 3.5 kW",
        "Bomba 2.5 kW",
        "Planta 1 - Sal\u00f3n 2",
        "Password-free charger",
        "Password reset button",
        "Relay pin 4",
        "Tariff 0.12/0.20 EUR",
        "Battery 10.24 kWh 51.2 V",
        "Meter 1,5 kW 2,5 kW",
    ],
)
def test_ordinary_friendly_names_are_untouched(name: str) -> None:
    assert _one("sensor.power", friendly_name=name).friendly_name == name


@pytest.mark.parametrize(
    "value",
    [
        "40.416 N 3.703 W",
        "40.41 N, 3.70 W",
        "N 40.416 W 3.703",
        "40.416\u00b0 N, 3.703\u00b0 W",
        "40.416\u00b0, -3.703\u00b0",
        "40\u00b025'01\"N 3\u00b042'13\"W",
        "lat 40.416 lon -3.703",
        "40.416|-3.703",
        "token abc123",
        "secret hunter2",
        "api key abc123",
        "contrase\u00f1a hunter2",
        "contrase\u00f1a: hunter",
        "clave: 1234",
        "ghp_abcdefghijklmnop",
        "gho_abc123",
        "2001:db8::1",
        "fe80::1ff:fe23:4567:890a",
        "IP:fe80::1",
        "::1",
        "2001:db8:0:0:0:0:2:1",
        "token ab12",
        "40\u00b025'N",
        "40\u00b0 5' N",
        "40\u00b025'",
        "40\u00b0 5' 12\"",
        "40\u00b025.5'N 3\u00b042.2'W",
        "40\u00b0 25,5' N, 3\u00b0 42,2' O",
        "40\u00b025.5\u2032N",
        "N 40\u00b025.5' W 3\u00b042.2'",
        "N40\u00b025,5', O3\u00b042,2'",
        "N 40\u00b025.5'",
        "40\u00b025.5' 3\u00b042.2'",
        "40\u00b0 25,5\u2032, 3\u00b0 42,2\u2032",
        "40\u00b025.5' N 3\u00b042.2'",
        "40\u00b025.5' 3\u00b042.2' W",
    ],
)
def test_more_secrets_and_coordinates_are_redacted(value: str) -> None:
    name = _scrub(f"Meter {value}")
    assert "[REDACTED]" in name
    leftover = name.replace("[REDACTED]", "")
    assert not any(char.isdigit() for char in leftover)
    assert "hunter" not in leftover and "ghp_" not in leftover


@pytest.mark.parametrize(
    "name",
    [
        "Token ring",
        "Secret garden pump",
        "API key rotation",
        "Clave general",
        "pin 1234",
        "Power 230.12 W 16.00 A",
        "Flow 20.00\u00b0C 22.00\u00b0C",
        "Timer 10:30:00",
        "Ratio 1:2:3",
        "Scene :: night",
        "Lonely lamp",
        "Clave 5",
        "Token 2",
        "API key 2 status",
        "Secret 2nd floor light",
        "Boiler 65\u00b0 5' delay",
        "Boiler 65\u00b0 5.5' delay",
        "Boiler 65\u00b0 5.5' Night",
        "65\u00b0 5.5' delay",
        "65\u00b0 5.5' Night",
        "Piso 2\u00ba 3' puerta",
        "Pump 10.25 s 3.50 W",
        "A::B",
        "Cafe:: lamp",
    ],
)
def test_more_ordinary_friendly_names_are_untouched(name: str) -> None:
    assert _one("sensor.power", friendly_name=name).friendly_name == name


def test_overlong_friendly_name_is_dropped() -> None:
    assert _one("sensor.power", friendly_name="x " * 100).friendly_name is None


@pytest.mark.parametrize(
    "value",
    ["12 Main Street", "nan", "inf", "-inf", "1e999", "unknown", "unavailable", "", "1_000"],
)
def test_non_finite_or_text_sensor_states_are_dropped(value: str) -> None:
    assert sanitize_states([_state("sensor.value", value)]) == ()


@pytest.mark.parametrize("value", [True, None, ["1"], float("nan"), float("inf"), 10**400])
def test_wrong_typed_sensor_states_are_dropped(value: object) -> None:
    assert sanitize_states([_state("sensor.value", value)]) == ()


@pytest.mark.parametrize("value", [3, -2.5, " 7.25 ", "1e3"])
def test_finite_sensor_states_are_kept(value: object) -> None:
    assert _one("sensor.value", value).state == str(value).strip()


@pytest.mark.parametrize(
    "entity_id",
    [
        "automation.a",
        "binary_sensor.a",
        "climate.a",
        "number.a",
        "switch.a",
        "water_heater.a",
    ],
)
def test_free_text_states_become_unknown(entity_id: str) -> None:
    assert _one(entity_id, "Alex is at 12 Main Street").state == "unknown"


def test_known_non_sensor_states_are_kept() -> None:
    assert _one("water_heater.tank", "Eco").state == "eco"
    assert _one("number.limit", "16").state == "16"
    assert _one("switch.plug", "unavailable").state == "unavailable"


@pytest.mark.parametrize(
    "entry",
    [
        {"disabled_by": "user"},
        {"hidden_by": "integration"},
        {"entity_category": "diagnostic"},
        {"entity_category": "config"},
        {"platform": "mobile_app"},
    ],
)
def test_registry_exclusions(entry: dict[str, str]) -> None:
    states = [_state("sensor.phone_battery_level", "80", device_class="battery")]
    registry = [{"entity_id": "sensor.phone_battery_level", **entry}]
    assert sanitize_states(states, registry) == ()
    assert len(sanitize_states(states, None)) == 1


def test_visible_registry_entry_is_kept() -> None:
    registry = [
        {
            "entity_id": "sensor.power",
            "disabled_by": None,
            "hidden_by": None,
            "entity_category": None,
            "platform": "shelly",
        }
    ]
    assert len(sanitize_states([_state("sensor.power")], registry)) == 1


@pytest.mark.parametrize("states", [None, 5, "sensor.a", {}, {"entity_id": "sensor.a"}])
def test_malformed_containers_do_not_raise(states: Any) -> None:
    assert sanitize_states(states, states) == ()


def test_malformed_items_do_not_raise() -> None:
    states: Any = [
        None,
        1,
        "x",
        [],
        {},
        {"entity_id": 3},
        {"entity_id": "nodot", "state": "1"},
        {"entity_id": "Sensor.Upper", "state": "1"},
        {"entity_id": "sensor.a b", "state": "1"},
        {"entity_id": "sensor.no_state"},
        {"entity_id": "sensor.bad_attributes", "state": "1", "attributes": "nope"},
        _state(
            "sensor.bad_values",
            device_class=["motion"],
            unit_of_measurement={},
            state_class=1,
            friendly_name=9,
            temperature="warm",
            hvac_action=[],
        ),
    ]
    registry: Any = [
        None,
        {"entity_id": []},
        {"entity_id": "sensor.bad_values", "platform": [], "entity_category": {}, "name": 4},
    ]
    assert sanitize_states(states, registry) == (
        SafeState("sensor.bad_attributes", "sensor", "1"),
        SafeState("sensor.bad_values", "sensor", "1"),
    )


def test_output_is_sorted_unique_and_independent_of_input_order() -> None:
    states = [
        _state("sensor.b"),
        _state("sensor.a"),
        _state("sensor.a"),
        _state("sensor.conflict", "1"),
        _state("sensor.conflict", "2"),
        _state("binary_sensor.dup", "on", device_class="motion"),
        _state("binary_sensor.dup", "on"),
    ]
    result = sanitize_states(states)
    assert [safe.entity_id for safe in result] == ["sensor.a", "sensor.b"]
    assert sanitize_states(list(reversed(states))) == result


def test_privacy_module_imports_only_stdlib_and_ha_env() -> None:
    source = (_SRC / "energy_advisor" / "inventory" / "privacy.py").read_text(encoding="utf-8")
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module
            imported.add(node.module)
    outside = {name for name in imported if name.split(".")[0] not in sys.stdlib_module_names}
    assert outside == {"energy_advisor.ha_env"}

    probe = (
        "import sys\n"
        "import energy_advisor.inventory.privacy\n"
        "print(' '.join(sorted(m for m in sys.modules if m.startswith('energy_advisor'))))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        env={**os.environ, "PYTHONPATH": str(_SRC)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == [
        "energy_advisor",
        "energy_advisor.ha_env",
        "energy_advisor.inventory",
        "energy_advisor.inventory.privacy",
    ]


def test_digit_runs_in_entity_ids_are_kept() -> None:
    # Real meter ids contain serial numbers.
    assert _one("sensor.meter_600123456789", "1").entity_id == "sensor.meter_600123456789"


def test_climate_history_sample_keeps_only_mode_action_and_setpoint() -> None:
    sample = sanitize_climate_sample(
        {
            "entity_id": "climate.anna_bedroom",
            "state": "heat",
            "last_changed": "2026-12-20T23:00:00+00:00",
            "context": {"user_id": "anna"},
            "attributes": {
                "friendly_name": "Anna's bedroom",
                "current_temperature": 18.4,
                "temperature": 21.5,
                "hvac_action": "heating",
                "preset_mode": "Anna is home",
                "latitude": 41.38,
            },
        }
    )

    assert dataclasses.asdict(sample) == {
        "state": "heat",
        "hvac_action": "heating",
        "setpoint": 21.5,
    }


@pytest.mark.parametrize(
    "row",
    [
        {},
        {"state": None, "attributes": None},
        {"state": "Anna is home", "attributes": "Anna"},
        {
            "state": 5,
            "attributes": {"hvac_action": "Anna is home", "temperature": "41.38, 2.17"},
        },
        {"state": "unknown", "attributes": {"temperature": float("nan"), "hvac_action": 1}},
    ],
)
def test_climate_history_sample_fails_closed(row: dict[str, Any]) -> None:
    assert sanitize_climate_sample(row) == SafeClimateSample(state="unknown")


def test_climate_history_sample_keeps_unavailable() -> None:
    assert sanitize_climate_sample({"state": "unavailable"}).state == "unavailable"
