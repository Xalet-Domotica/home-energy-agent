"""Heuristics that classify Home Assistant entities by energy capability.

``_detect_*`` picks the battery percent and EV charger energy sensors from
Energy Dashboard preferences, registry entries and current states that were
already read. ``classify_states`` groups the privacy-safe states into a
:class:`HomeInventory`. No network I/O.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

from energy_advisor.inventory.energy_prefs import _battery_energy_ids, _text
from energy_advisor.inventory.models import (
    UNAVAILABLE_STATES,
    Capability,
    HomeInventory,
    InventoryEntity,
)
from energy_advisor.inventory.privacy import (
    _EV_PATTERNS,
    _EV_WORDS,
    SafeState,
    _plain_words,
    mentions_charger,
)

_PACK_OR_MODULE = re.compile(r"(?:^|[._-])(?:pack|module)[._-]?\d+", re.IGNORECASE)
_PHANTOM_PACK_SOC = re.compile(r"pack[._-]?\d+[._-]?soc", re.IGNORECASE)
_SESSION_ENERGY = re.compile(
    r"(?:energy_charged|session_energy|last_session|current_session|session)",
    re.IGNORECASE,
)
_LIFETIME_ENERGY = re.compile(
    r"(?:total_energy|lifetime|energy_total|total_increasing)",
    re.IGNORECASE,
)
_EV_FALSE_POSITIVES = (
    "phone",
    "iphone",
    "android",
    "laptop",
    "toothbrush",
    "smart_plug",
    "smart plug",
    "smartplug",
    "battery_charger",
    "battery charger",
    "batterycharger",
)
_NON_EV_CHARGER_LABELS = (
    "solar_charger",
    "solar charger",
    "solarcharger",
    "inverter_charger",
    "inverter charger",
    "invertercharger",
    "battery_charger",
    "battery charger",
    "batterycharger",
    "phone charger",
    "phone_charger",
    "laptop charger",
    "laptop_charger",
)
_SOLAR_EV_INTEGRATIONS = (
    "fusionsolarplus",
    "fusion_solar_plus",
    "fusion solar plus",
    "fusionsolar",
    "fusion_solar",
    "fusion solar",
    "huawei_solar",
    "huawei solar",
    "huaweisolar",
    "fusioncharge",
    "fusion_charge",
    "fusion charge",
)
_CHARGER_WORD = re.compile(r"(?<![a-z0-9])charger(?![a-z0-9])", re.IGNORECASE)
_CHARGER_MODELS = frozenset(
    {
        "charger",
        "ev charger",
        "evcharger",
        "car charger",
        "carcharger",
        "wall charger",
        "home charger",
    }
)
_DOMAIN_CAPABILITIES: dict[str, Capability] = {
    "automation": "automation",
    "climate": "climate",
    "water_heater": "water_heater",
}
_SENSOR_CLASSES: dict[str, Capability] = {
    "battery": "battery",
    "energy": "energy",
    "gas": "gas",
    "power": "power",
    "temperature": "temperature",
    "water": "water",
}
_OPENING_CLASSES = frozenset({"door", "opening", "window"})
_TEMPERATURE_UNITS = frozenset({"°c", "°f"})
_PRICE_UNITS = frozenset({"eur/kwh", "€/kwh"})
# The only words, besides _EV_PATTERNS and bare numbers, that may appear in the
# object id, friendly name or registry names of an ``ev_control`` switch. Any other
# charger switch is ``ev_other``. Accents are removed first.
# A missing automation is harmless and a wrong one is not: keep this list short, and
# never add words for other functions (pause, stop, boost, schedule, lock, ...).
_EV_CONTROL_WORDS = frozenset(
    {
        # Charging control (EN, ES)
        "activado", "activar", "carga", "cargador", "cargando", "cargar", "charge",
        "charger", "charging", "control", "enable", "enabled", "habilitado",
        "habilitar", "interruptor", "switch",
        # Neutral
        "car", "coche", "de", "del", "el", "electric", "electrico", "ev", "la",
        "mi", "my", "the", "ve", "vehicle", "vehiculo",
        # Location
        "casa", "driveway", "garage", "garaje", "home", "house",
    }
)
_PLUG_WORDS = re.compile(r"\b(?:plugs?|sockets?|outlets?)\b")
_BATTERY_WORDS = re.compile(r"\b(?:battery|soc|state of charge)\b")


def classify_states(states: Sequence[SafeState]) -> HomeInventory:
    """Group privacy-safe states by energy capability, sorted by entity id.

    Entities without a capability are left out. ``unavailable`` and ``unknown``
    ones are kept with their state: consumers must check ``available`` before
    proposing an action, and must count unavailable devices when deciding
    whether a target is ambiguous. Raises ``TypeError`` for anything but
    ``SafeState``: raw Home Assistant items must go through ``sanitize_states``
    first.
    """
    entities: list[InventoryEntity] = []
    for state in states:
        if not isinstance(state, SafeState):
            raise TypeError(f"classify_states needs SafeState, not {type(state).__name__}")
        capability = _capability(state)
        if capability is None:
            continue
        entities.append(
            InventoryEntity(
                entity_id=state.entity_id,
                domain=state.domain,
                state=state.state,
                capability=capability,
                device_class=state.device_class,
                unit_of_measurement=state.unit_of_measurement,
                state_class=state.state_class,
                friendly_name=state.friendly_name,
                temperature=state.temperature,
                hvac_action=state.hvac_action,
            )
        )
    return HomeInventory(entities=tuple(sorted(entities, key=lambda item: item.entity_id)))


def _capability(state: SafeState) -> Capability | None:
    if state.domain == "sensor":
        return _sensor_capability(state)
    if state.domain == "switch":
        return _switch_capability(state)
    if state.domain == "binary_sensor":
        return "opening" if state.device_class in _OPENING_CLASSES else None
    if state.domain == "number":
        is_temperature = state.device_class == "temperature" or (
            state.device_class is None
            and _unit_key(state.unit_of_measurement) in _TEMPERATURE_UNITS
        )
        return "setpoint" if is_temperature else None
    return _DOMAIN_CAPABILITIES.get(state.domain)


def _switch_capability(state: SafeState) -> Capability | None:
    labels = _labels(state)
    named = any(_EV_WORDS.search(label) for label in labels)
    object_id = state.entity_id.partition(".")[2]
    names = (object_id, state.friendly_name or "", *state.registry_names)
    mentioned = any(map(mentions_charger, names))
    charger = (named or mentioned) and not _is_non_ev_charger(
        f"{state.entity_id} {state.friendly_name or ''}",
        state={"attributes": {"friendly_name": state.friendly_name}},
        entity_id=state.entity_id,
    )
    # A lost name cannot show that this is not a second charger.
    if state.device_class != "outlet" and (charger or state.name_hides_charger):
        return "ev_control" if named and _only_charging_words(state) else "ev_other"
    if state.device_class == "outlet" or any(_PLUG_WORDS.search(label) for label in labels):
        return "plug"
    return None


def _only_charging_words(state: SafeState) -> bool:
    """Whether every word of a switch's names is known to be about charging.

    Unlike ``_normalize_label`` this keeps letters of every alphabet, so a word
    in an unsupported language counts as unknown instead of disappearing. A name
    with an unreadable character, such as an emoji (see ``name_unreadable``), or
    too long to have been kept, is unknown too.
    """
    if state.name_too_long or state.name_unreadable:
        return False
    object_id = state.entity_id.partition(".")[2]
    for name in (object_id, state.friendly_name or "", *state.registry_names):
        if any(unicodedata.category(char).startswith("S") for char in name):
            return False
        remaining = _EV_WORDS.sub(" ", _plain_words(name)).split()
        if not all(word in _EV_CONTROL_WORDS or word.isdecimal() for word in remaining):
            return False
    return True


def _sensor_capability(state: SafeState) -> Capability | None:
    """Decide by device class. Only a sensor without one falls back to its unit."""
    unit = _unit_key(state.unit_of_measurement)
    if state.device_class == "monetary":
        return "price" if unit in _PRICE_UNITS else None
    if state.device_class is not None:
        return _SENSOR_CLASSES.get(state.device_class)
    if unit in {"wh", "kwh", "Mwh"}:
        return "energy"
    if unit in {"w", "kw"}:
        return "power"
    if unit in _TEMPERATURE_UNITS:
        return "temperature"
    if unit in _PRICE_UNITS:
        return "price"
    labels = _labels(state)
    if unit == "m3":
        gas = any(re.search(r"\bgas\b", label) for label in labels)
        water = any(re.search(r"\bwater\b", label) for label in labels)
        if gas != water:
            return "gas" if gas else "water"
        return None
    if unit == "%" and any(_BATTERY_WORDS.search(label) for label in labels):
        return "battery"
    return None


def _unit_key(unit: str | None) -> str:
    """Fold case and spelling. Mega keeps a capital M so it never matches milli."""
    text = unicodedata.normalize("NFKC", unit or "").replace(" ", "")
    folded = text.casefold()
    return f"M{folded[1:]}" if text.startswith("M") else folded


def _labels(state: SafeState) -> tuple[str, str]:
    """The object id and friendly name as separate lowercase word strings."""
    object_id = state.entity_id.partition(".")[2]
    return _normalize_label(object_id), _normalize_label(state.friendly_name or "")


def _detect_battery_soc(
    prefs: Mapping[str, Any],
    entity_map: Mapping[str, Mapping[str, Any]],
    state_map: Mapping[str, Mapping[str, Any]],
) -> str | None:
    energy_ids = _first_battery_energy_ids(prefs)
    if not energy_ids:
        return None
    device_ids: list[str] = []
    for entity_id in energy_ids:
        entry = entity_map.get(entity_id)
        device_id = _text(entry.get("device_id")) if entry else None
        if device_id and device_id not in device_ids:
            device_ids.append(device_id)
    if not device_ids:
        return None

    ranked: list[tuple[int, str]] = []
    for device_id in device_ids:
        for entity_id, entry in entity_map.items():
            if _text(entry.get("device_id")) != device_id:
                continue
            if not _entity_enabled(entry):
                continue
            if not entity_id.startswith("sensor."):
                continue
            state = state_map.get(entity_id)
            if state is None or not _state_available(state):
                continue
            if _percent_value(state.get("state")) is None:
                continue
            device_class = _device_class(entry, state)
            unit = _unit(entry, state)
            if device_class != "battery" or unit != "%":
                continue
            ranked.append((_soc_rank(entity_id, entry, state), entity_id))
    if not ranked:
        return None
    ranked.sort(key=lambda item: (-item[0], item[1]))
    best_score, best_id = ranked[0]
    primary = [entity_id for score, entity_id in ranked if score == best_score]
    if len(primary) > 1 and best_score < 50:
        return None
    return best_id


def _detect_ev_charger(
    prefs: Mapping[str, Any],
    entity_map: Mapping[str, Mapping[str, Any]],
    device_map: Mapping[str, Mapping[str, Any]],
    state_map: Mapping[str, Mapping[str, Any]],
) -> tuple[str | None, tuple[str, ...]]:
    dashboard_ids = _device_consumption_ids(prefs)
    dashboard_device_ids = _dashboard_device_ids(dashboard_ids, entity_map)
    grouped: dict[str, list[tuple[int, str]]] = {}
    for entity_id, state in state_map.items():
        entry = entity_map.get(entity_id, {})
        if entry and not _entity_enabled(entry):
            continue
        if not entity_id.startswith("sensor."):
            continue
        if not _state_available(state):
            continue
        if _device_class(entry, state) != "energy":
            continue
        if _state_class(entry, state) != "total_increasing":
            continue
        if _unit(entry, state) != "kWh":
            continue
        if _finite_number(state.get("state")) is None:
            continue
        device_id = _text(entry.get("device_id")) if entry else None
        device = device_map.get(device_id) if device_id else None
        haystack = _entity_haystack(entity_id, entry, state, device)
        on_dashboard = entity_id in dashboard_ids or (
            device_id is not None and device_id in dashboard_device_ids
        )
        if not _looks_like_ev_charger(
            haystack,
            entry=entry,
            device=device,
            state=state,
            entity_id=entity_id,
            on_dashboard=on_dashboard,
        ):
            continue
        score = _ev_rank(entity_id, entry, state, entity_id in dashboard_ids)
        group_key = device_id or entity_id
        grouped.setdefault(group_key, []).append((score, entity_id))

    chosen_per_device: list[tuple[int, str, bool]] = []
    for items in grouped.values():
        items.sort(key=lambda item: (-item[0], item[1]))
        score, entity_id = items[0]
        on_dashboard = any(candidate_id in dashboard_ids for _, candidate_id in items)
        chosen_per_device.append((score, entity_id, on_dashboard))

    if not chosen_per_device:
        return None, ()
    dashboard_matches = [item for item in chosen_per_device if item[2]]
    pool = dashboard_matches or chosen_per_device
    pool.sort(key=lambda item: (-item[0], item[1]))
    if len(pool) == 1:
        return pool[0][1], ()
    candidates = tuple(sorted(entity_id for _, entity_id, _ in pool))
    return None, candidates


def _soc_rank(
    entity_id: str,
    entry: Mapping[str, Any],
    state: Mapping[str, Any],
) -> int:
    haystack = _entity_haystack(entity_id, entry, state, None).lower()
    score = 0
    if "state_of_charge" in haystack or "state of charge" in haystack:
        score += 80
    if entity_id.endswith("_soc") or entity_id.endswith("_battery"):
        score += 10
    if _PACK_OR_MODULE.search(haystack) or _PHANTOM_PACK_SOC.search(haystack):
        score -= 60
    else:
        score += 20
    return score


def _ev_rank(
    entity_id: str,
    entry: Mapping[str, Any],
    state: Mapping[str, Any],
    on_dashboard: bool,
) -> int:
    haystack = _entity_haystack(entity_id, entry, state, None).lower()
    score = 0
    if on_dashboard:
        score += 50
    if _LIFETIME_ENERGY.search(haystack):
        score += 30
    if _SESSION_ENERGY.search(haystack):
        score -= 30
    unique_id = _text(entry.get("unique_id")) or ""
    if _LIFETIME_ENERGY.search(unique_id):
        score += 10
    if _SESSION_ENERGY.search(unique_id):
        score -= 10
    return score


def _looks_like_ev_charger(
    haystack: str,
    *,
    entry: Mapping[str, Any] | None = None,
    device: Mapping[str, Any] | None = None,
    state: Mapping[str, Any] | None = None,
    entity_id: str = "",
    on_dashboard: bool = False,
) -> bool:
    lowered = haystack.lower()
    if _is_non_ev_charger(lowered, entry=entry, device=device, state=state, entity_id=entity_id):
        return False
    if any(token in lowered for token in _EV_PATTERNS):
        return True
    if _solar_ev_integration_charger(entry or {}, device):
        return True
    return on_dashboard and _dashboard_charger_model(device)


def _is_non_ev_charger(
    haystack: str,
    *,
    entry: Mapping[str, Any] | None = None,
    device: Mapping[str, Any] | None = None,
    state: Mapping[str, Any] | None = None,
    entity_id: str = "",
) -> bool:
    lowered = haystack.lower()
    if any(token in lowered for token in _EV_FALSE_POSITIVES):
        return True
    identity = _charger_identity_text(entity_id, entry or {}, state or {}, device)
    if any(token in identity for token in _EV_FALSE_POSITIVES):
        return True
    normalized = _normalize_label(identity)
    return any(_normalize_label(token) in normalized for token in _NON_EV_CHARGER_LABELS)


def _charger_identity_text(
    entity_id: str,
    entry: Mapping[str, Any],
    state: Mapping[str, Any],
    device: Mapping[str, Any] | None,
) -> str:
    parts = [entity_id]
    for key in ("unique_id", "name", "original_name"):
        value = _text(entry.get(key))
        if value:
            parts.append(value)
    attributes = state.get("attributes")
    if isinstance(attributes, dict):
        friendly = _text(attributes.get("friendly_name"))
        if friendly:
            parts.append(friendly)
    if device:
        for key in ("name", "name_by_user", "model"):
            value = _text(device.get(key))
            if value:
                parts.append(value)
    return " ".join(parts).lower()


def _solar_ev_integration_charger(
    entry: Mapping[str, Any],
    device: Mapping[str, Any] | None,
) -> bool:
    if not _is_solar_ev_integration(entry, device):
        return False
    return _device_has_charger_label(device)


def _is_solar_ev_integration(
    entry: Mapping[str, Any],
    device: Mapping[str, Any] | None,
) -> bool:
    parts: list[str] = []
    platform = _text(entry.get("platform"))
    if platform:
        parts.append(platform)
    if device:
        for key in ("manufacturer", "model", "name", "name_by_user"):
            value = _text(device.get(key))
            if value:
                parts.append(value)
        identifiers = device.get("identifiers")
        if isinstance(identifiers, list):
            parts.append(json.dumps(identifiers))
    blob = _normalize_label(" ".join(parts))
    return any(_normalize_label(token) in blob for token in _SOLAR_EV_INTEGRATIONS)


def _device_has_charger_label(device: Mapping[str, Any] | None) -> bool:
    if not device:
        return False
    for key in ("model", "name", "name_by_user"):
        value = _text(device.get(key))
        if not value:
            continue
        if _label_is_non_ev_charger(value):
            continue
        if _CHARGER_WORD.search(value) or "scharger" in value.lower():
            return True
    return False


def _dashboard_charger_model(device: Mapping[str, Any] | None) -> bool:
    if not device:
        return False
    model = _text(device.get("model"))
    if not model or _label_is_non_ev_charger(model):
        return False
    return _normalize_label(model) in _CHARGER_MODELS


def _label_is_non_ev_charger(value: str) -> bool:
    lowered = value.lower()
    if any(token in lowered for token in _EV_FALSE_POSITIVES):
        return True
    normalized = _normalize_label(lowered)
    return any(_normalize_label(token) in normalized for token in _NON_EV_CHARGER_LABELS)


def _normalize_label(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _first_battery_energy_ids(prefs: Mapping[str, Any]) -> list[str]:
    sources = prefs.get("energy_sources")
    if not isinstance(sources, list):
        return []
    for item in sources:
        if isinstance(item, dict) and item.get("type") == "battery":
            energy_ids = _battery_energy_ids((item,))
            if energy_ids:
                return energy_ids
    return []


def _dashboard_device_ids(
    dashboard_ids: set[str],
    entity_map: Mapping[str, Mapping[str, Any]],
) -> set[str]:
    found: set[str] = set()
    for entity_id in dashboard_ids:
        entry = entity_map.get(entity_id)
        device_id = _text(entry.get("device_id")) if entry else None
        if device_id:
            found.add(device_id)
    return found


def _device_consumption_ids(prefs: Mapping[str, Any]) -> set[str]:
    devices = prefs.get("device_consumption") or []
    found: set[str] = set()
    if not isinstance(devices, list):
        return found
    for item in devices:
        if not isinstance(item, dict):
            continue
        stat = _text(item.get("stat_consumption"))
        if stat:
            found.add(stat)
    return found


def _index_states(
    states: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    if not states:
        return indexed
    for item in states:
        entity_id = _text(item.get("entity_id"))
        if entity_id:
            indexed[entity_id] = item
    return indexed


def _index_entities(
    registry: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    if not registry:
        return indexed
    for item in registry:
        entity_id = _text(item.get("entity_id"))
        if entity_id:
            indexed[entity_id] = item
    return indexed


def _index_devices(
    registry: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    if not registry:
        return indexed
    for item in registry:
        device_id = _text(item.get("id"))
        if device_id:
            indexed[device_id] = item
    return indexed


def _entity_enabled(entry: Mapping[str, Any]) -> bool:
    disabled = entry.get("disabled_by")
    return disabled in {None, ""}


def _state_available(state: Mapping[str, Any]) -> bool:
    raw = state.get("state")
    if not isinstance(raw, str):
        return isinstance(raw, (int, float)) and not isinstance(raw, bool)
    return raw.strip().lower() not in UNAVAILABLE_STATES


def _device_class(entry: Mapping[str, Any], state: Mapping[str, Any]) -> str | None:
    attributes = state.get("attributes")
    if isinstance(attributes, dict):
        value = _text(attributes.get("device_class"))
        if value:
            return value
    return _text(entry.get("device_class")) or _text(entry.get("original_device_class"))


def _state_class(entry: Mapping[str, Any], state: Mapping[str, Any]) -> str | None:
    attributes = state.get("attributes")
    if isinstance(attributes, dict):
        value = _text(attributes.get("state_class"))
        if value:
            return value
    capabilities = entry.get("capabilities")
    if isinstance(capabilities, dict):
        value = _text(capabilities.get("state_class"))
        if value:
            return value
    return _text(entry.get("state_class"))


def _unit(entry: Mapping[str, Any], state: Mapping[str, Any]) -> str | None:
    attributes = state.get("attributes")
    if isinstance(attributes, dict):
        value = _text(attributes.get("unit_of_measurement"))
        if value:
            return value
    return _text(entry.get("unit_of_measurement"))


def _entity_haystack(
    entity_id: str,
    entry: Mapping[str, Any],
    state: Mapping[str, Any],
    device: Mapping[str, Any] | None,
) -> str:
    parts = [entity_id]
    for key in ("unique_id", "name", "original_name", "platform"):
        value = _text(entry.get(key))
        if value:
            parts.append(value)
    attributes = state.get("attributes")
    if isinstance(attributes, dict):
        friendly = _text(attributes.get("friendly_name"))
        if friendly:
            parts.append(friendly)
    if device:
        for key in ("name", "name_by_user", "manufacturer", "model", "hw_version"):
            value = _text(device.get(key))
            if value:
                parts.append(value)
        identifiers = device.get("identifiers")
        if isinstance(identifiers, list):
            parts.append(json.dumps(identifiers))
    return " ".join(parts)


def _percent_value(value: object) -> float | None:
    number = _finite_number(value)
    if number is None or number < 0 or number > 100:
        return None
    return number


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return number
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in UNAVAILABLE_STATES:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
        if not math.isfinite(number):
            return None
        return number
    return None
