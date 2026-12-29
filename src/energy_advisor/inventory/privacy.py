"""Deterministic privacy filter for the Home Assistant inventory.

``sanitize_states`` turns raw ``/api/states`` items into :class:`SafeState`
records that hold allowlisted data only. Anything personal, unrecognized or
malformed is dropped or blanked, so the filter fails closed. No network I/O.
``sanitize_climate_sample`` does the same for one climate history row.

``PRIVATE_DOMAINS`` covers people and where they are (``person``,
``device_tracker``, ``zone``, ``geo_location``), what they see, say or plan
(``camera``, ``image``, ``image_processing``, ``calendar``, ``todo``,
``conversation``, ``notify``, ``persistent_notification``, ``mailbox``, ``tts``,
``stt``, ``wake_word``, ``assist_satellite``, ``media_player``, which reports
what someone is watching or listening to) and free text they typed
(``input_text``, ``text``).

A non-sensor state outside its domain's known vocabulary is replaced with
``"unknown"``: the entity stays visible and the free text does not.

Entity ids are deliberately not scrubbed or dropped for digit runs, because real
meter ids contain serial numbers. An id is only rejected when it is malformed or
holds an environment secret.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from energy_advisor.ha_env import redact_secrets

PRIVATE_DOMAINS = frozenset(
    {
        "assist_satellite",
        "calendar",
        "camera",
        "conversation",
        "device_tracker",
        "geo_location",
        "image",
        "image_processing",
        "input_text",
        "mailbox",
        "media_player",
        "notify",
        "person",
        "persistent_notification",
        "stt",
        "text",
        "todo",
        "tts",
        "wake_word",
        "zone",
    }
)

_ALLOWED_DOMAINS = frozenset(
    {"automation", "binary_sensor", "climate", "number", "sensor", "switch", "water_heater"}
)
_NO_READING = frozenset({"unavailable", "unknown"})
_ON_OFF = frozenset({"on", "off"}) | _NO_READING
_STATE_VOCABULARY = {
    "automation": _ON_OFF,
    "binary_sensor": _ON_OFF,
    "switch": _ON_OFF,
    "climate": frozenset({"off", "heat", "cool", "heat_cool", "auto", "dry", "fan_only"})
    | _NO_READING,
    "water_heater": frozenset(
        {"eco", "electric", "gas", "heat_pump", "high_demand", "performance"}
    )
    | _ON_OFF,
}
_HVAC_ACTIONS = frozenset(
    {"cooling", "defrosting", "drying", "fan", "heating", "idle", "off", "preheating"}
)
_STATE_CLASSES = frozenset({"measurement", "measurement_angle", "total", "total_increasing"})
_PRESENCE_CLASSES = frozenset({"motion", "moving", "occupancy", "presence"})
_PRIVATE_CATEGORIES = frozenset({"config", "diagnostic"})
# Integrations whose entities describe a person, their phone or their whereabouts.
_PERSONAL_PLATFORMS = frozenset(
    {
        "google_maps",
        "google_travel_time",
        "gpslogger",
        "icloud",
        "ios",
        "life360",
        "mobile_app",
        "owntracks",
        "proximity",
        "traccar",
        "traccar_server",
        "waze_travel_time",
    }
)
_LOCATION_WORDS = frozenset(
    {
        "address",
        "bssid",
        "coordinates",
        "geocoded",
        "geolocation",
        "gps",
        "lat",
        "latitud",
        "latitude",
        "lng",
        "location",
        "lon",
        "longitud",
        "longitude",
        "postcode",
        "ssid",
        "ubicacion",
        "zipcode",
    }
)
_LOCATION_PHRASES = (
    "postal code",
    "wi fi connection",
    "wi fi name",
    "wifi connection",
    "wifi name",
    "zip code",
)

_ENTITY_ID = re.compile(r"[a-z0-9_]+\.[a-z0-9_]+")
_SLUG = re.compile(r"[a-z0-9_]{1,32}")
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)
_MAX_NUMBER_CHARS = 32
_MAX_UNIT_CHARS = 16
_MAX_NAME_CHARS = 120
# The only punctuation a name may hold and still be readable, see ``_is_readable``.
_READABLE_PUNCTUATION = frozenset("-_.:/'")
# A decimal number, optionally followed by a degree sign (not a temperature).
_DECIMAL = r"-?\d{1,3}[.,]\d{2,}"
_DEGREE = r"\s?[°º](?!\s?[cf](?![a-z]))"
_SEPARATOR = r"\s?[,;/|]?\s?"
_SECONDS = r"""\d{1,2}(?:[.,]\d+)?\s?(?:["″”]|'')"""
# Uppercase only, also under IGNORECASE: "10.25 s" is a time.
_HEMISPHERE = r"(?-i:[NSEWO])(?![a-zA-Z])"
# The same letter written before the degrees, not as the end of a word.
_HEMISPHERE_PREFIX = r"(?<![^\W\d_])(?-i:[NSEWO])\s?"
# Degrees with decimal minutes: "40°25.5'".
_DECIMAL_MINUTES = r"\d{1,3}\s?[°º]\s?\d{1,2}[.,]\d+\s?['′’]"
_SECRET_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b[a-z][a-z0-9+.-]*://\S+",  # URLs can embed credentials
        r"\S+@\S+",  # email addresses and user@host
        r"\bbearer\s+\S+",
        r"\b(?:token|password|passwd|secret|api[ _-]?key|pin|contrase(?:ñ|n\u0303|n)a|clave)\b"
        r"\s*[:=]\s*\S+",
        # Without ":" or "=", only a value of four or more characters with a digit:
        # "password reset" and "Token 2" are names.
        # "pin" is left out: "Relay pin 4" is a name.
        r"\b(?:token|password|passwd|secret|api[ _-]?key|contrase(?:ñ|n\u0303|n)a|clave)\b"
        r"\s+(?=\S*\d)\S{4,}",
        r"\bgh[pousr]_\w+",  # GitHub tokens
        r"\beyJ[\w-]+(?:\.[\w-]+)*",  # JWT, including Home Assistant tokens
        r"\bsk-[\w-]{8,}",
        r"\b(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2}\b",  # MAC
        r"\b(?:\d{1,3}\.){3}\d{1,3}\b",  # IPv4
        # IPv6: all eight groups, or "::" with a group beside it and at least one digit.
        r"(?<!\w)(?:(?:[0-9a-f]{1,4}:){7}[0-9a-f]{1,4}"
        r"|(?=[a-f:]{0,39}\d)"
        r"(?:[0-9a-f]{1,4}(?::[0-9a-f]{1,4}){0,6}::(?:[0-9a-f]{1,4}(?::[0-9a-f]{1,4}){0,6})?"
        r"|::[0-9a-f]{1,4}(?::[0-9a-f]{1,4}){0,6}))(?!\w)",
        # Two coordinates in decimal minutes, with or without hemisphere letters. First,
        # so that the patterns below cannot take one half and leave the other.
        rf"(?:{_HEMISPHERE_PREFIX})?{_DECIMAL_MINUTES}(?:\s?{_HEMISPHERE})?{_SEPARATOR}"
        rf"(?:{_HEMISPHERE_PREFIX})?{_DECIMAL_MINUTES}(?:\s?{_HEMISPHERE})?",
        # Degrees, minutes and seconds. Without seconds or a hemisphere the minutes
        # need two digits: "65° 5' delay" is a name.
        rf"\d{{1,3}}\s?[°º]\s?(?:\d{{1,2}}\s?['′’]\s?{_SECONDS}(?:\s?{_HEMISPHERE})?"
        rf"|\d{{1,2}}(?:[.,]\d+)?\s?['′’]\s?{_HEMISPHERE}|\d{{2}}\s?['′’])",
        # One coordinate in decimal minutes after its hemisphere letter.
        rf"{_HEMISPHERE_PREFIX}{_DECIMAL_MINUTES}",
        # Labelled latitude or longitude.
        r"\b(?:lat|latitude|latitud|lon|lng|longitude|longitud)\b\s?[:=]?\s?"
        r"-?\d{1,3}[.,]\d+",
        # Pairs with hemisphere letters after or before the numbers, or degree signs.
        rf"{_DECIMAL}(?:{_DEGREE})?\s?(?-i:[NS])(?![a-z]){_SEPARATOR}"
        rf"{_DECIMAL}(?:{_DEGREE})?\s?(?-i:[EWO])(?![a-z])",
        rf"(?<![a-z])(?-i:[NS])\s?{_DECIMAL}(?:{_DEGREE})?{_SEPARATOR}"
        rf"(?-i:[EWO])\s?{_DECIMAL}(?:{_DEGREE})?",
        rf"{_DECIMAL}{_DEGREE}{_SEPARATOR}{_DECIMAL}{_DEGREE}",
        r"-?\d{1,3}\.\d{3,}\s*[,;/| ]\s*-?\d{1,3}\.\d{3,}",  # coordinate pair
        # Coordinate pair with two decimals, or with decimal commas.
        r"-?\b\d{1,3}\.\d{2,}(?:\s*[,;]\s*|\s+)-?\d{1,3}\.\d{2,}",
        r"-?\b\d{1,3},\d{2,}(?:\s*[;/]\s*|,?\s+)-?\d{1,3},\d{2,}",
        r"-?\b\d{1,3}[.,]\d{4,}",  # single coordinate
        r"(?:\+|\()?\d(?:[ .()-]{0,2}\d){8,}",  # phone numbers and long ids
        r"\b[0-9a-f]{16,}\b",
        r"(?=[\w+=-]*\d)(?=[\w+=-]*[a-z])[\w+=-]{20,}",  # other token-like runs
    )
)

_EV_PATTERNS = (
    "scharger",
    "fusioncharge",
    "fusion_charge",
    "fusion charge",
    "wallbox",
    "easee",
    "zaptec",
    "ocpp",
    "ohme",
    "trydan",
    "policharger",
    "wall_connector",
    "wall connector",
    "wallconnector",
    "evse",
    "ev_charger",
    "ev charger",
    "evcharger",
    "car_charger",
    "car charger",
    "carcharger",
    "chargepoint",
    "charge_point",
    "openevse",
    "open_evse",
    "go-e",
    "goe charger",
    "keba",
    "alfen",
    "hypervolt",
    "zappi",
    "myenergi",
)
# Word-bounded form of _EV_PATTERNS: "keba" must not match "kebab".
_EV_WORDS = re.compile(
    r"(?<![a-z])(?:"
    + "|".join(re.sub(r"[^a-z0-9]+", " ", pattern) for pattern in _EV_PATTERNS)
    + r")(?![a-z])"
)
# The same, also with numbers between the words ("ev 2 charger", "ev2 charger"). Only
# for detection: a switch that needs this is never automated.
_NUMBERED_EV_WORDS = re.compile(
    r"(?<![a-z])(?:"
    + "|".join(
        r"\d* (?:\d+ )*".join(re.findall(r"[a-z0-9]+", pattern)) for pattern in _EV_PATTERNS
    )
    + r")(?![a-z])"
)
# Generic Spanish charger names. A switch that only matches this counts towards
# ambiguity and is never automated.
_GENERIC_EV_WORDS = re.compile(
    r"(?<![a-z])cargador (?:\d+ )*(?:de |del )?(?:coche|ve|vehiculo)(?![a-z])"
)


@dataclass(frozen=True, slots=True)
class SafeState:
    """One Home Assistant state reduced to allowlisted, scrubbed values."""

    entity_id: str
    domain: str
    state: str
    device_class: str | None = None
    unit_of_measurement: str | None = None
    state_class: str | None = None
    friendly_name: str | None = None
    temperature: float | None = None
    hvac_action: str | None = None
    # Scrubbed entity registry ``name`` and ``original_name``. Only for classifying.
    registry_names: tuple[str, ...] = ()
    # A friendly or registry name was over the length limit and was not kept.
    name_too_long: bool = False
    # A friendly or registry name held a character outside the readable set, see
    # ``_is_readable``. Judged on the raw names: the kept ones may have lost it.
    name_unreadable: bool = False
    # A friendly or registry name was too long or redacted, and the raw entity id or
    # names mention an EV charger. Only for classifying.
    name_hides_charger: bool = False


@dataclass(frozen=True, slots=True)
class SafeClimateSample:
    """One climate history row reduced to mode, ``hvac_action`` and setpoint."""

    state: str
    hvac_action: str | None = None
    setpoint: float | None = None  # target temperature, in the device's own unit


def is_private_entity_id(entity_id: str) -> bool:
    """Return whether ``entity_id`` belongs to a private domain.

    Case and surrounding whitespace are ignored. External statistic ids such as
    ``tibber:energy`` have no entity domain and are not private.
    """
    domain, separator, _ = str(entity_id).strip().lower().partition(".")
    return bool(separator) and domain.strip() in PRIVATE_DOMAINS


def sanitize_states(
    states: Iterable[Mapping[str, Any]] | None,
    entity_registry: Iterable[Mapping[str, Any]] | None = None,
) -> tuple[SafeState, ...]:
    """Return the privacy-safe view of ``states``, sorted by entity id.

    ``entity_registry`` adds the disabled, hidden, diagnostic/config and
    personal-integration filters; without it those are skipped. An entity id
    listed twice is kept only when both items sanitize to the same record.
    """
    registry = _index_registry(entity_registry)
    found: dict[str, SafeState | None] = {}
    for item in _mappings(states):
        entity_id = item.get("entity_id")
        if not isinstance(entity_id, str):
            continue
        safe = _sanitize(entity_id, item, registry.get(entity_id, ()))
        if entity_id in found and found[entity_id] != safe:
            safe = None
        found[entity_id] = safe
    return tuple(safe for _, safe in sorted(found.items()) if safe is not None)


def sanitize_climate_sample(row: Mapping[str, Any]) -> SafeClimateSample:
    """Return the privacy-safe part of one climate history row.

    Everything else is dropped, including the entity id and the timestamps, so
    the caller must already have selected the entity and must read the time
    itself. A state outside the climate vocabulary becomes ``"unknown"``.
    """
    raw = row.get("attributes")
    attributes: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
    return SafeClimateSample(
        state=_state("climate", row.get("state")) or "unknown",
        hvac_action=_member(attributes.get("hvac_action"), _HVAC_ACTIONS),
        setpoint=_temperature(attributes.get("temperature")),
    )


def _sanitize(
    entity_id: str,
    item: Mapping[str, Any],
    entries: Iterable[Mapping[str, Any]],
) -> SafeState | None:
    if not _ENTITY_ID.fullmatch(entity_id) or redact_secrets(entity_id) != entity_id:
        return None
    domain, _, object_id = entity_id.partition(".")
    if domain not in _ALLOWED_DOMAINS:
        return None
    raw = item.get("attributes")
    attributes: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}

    names = [object_id, attributes.get("friendly_name")]
    device_classes = [attributes.get("device_class")]
    registry_names: list[object] = []
    for entry in entries:
        if _excluded_by_registry(entry):
            return None
        registry_names += [entry.get("name"), entry.get("original_name")]
        device_classes += [entry.get("device_class"), entry.get("original_device_class")]

    names += registry_names
    classes = [value.strip().lower() for value in device_classes if isinstance(value, str)]
    if _PRESENCE_CLASSES.intersection(classes):
        return None
    words = [_words(name) for name in names if isinstance(name, str)]
    if any(_names_location(text) for text in words):
        return None
    if domain in {"binary_sensor", "sensor"} and any(
        _PRESENCE_CLASSES.intersection(text.split()) for text in words
    ):
        return None

    state = _state(domain, item.get("state"))
    if state is None:
        return None
    return SafeState(
        entity_id=entity_id,
        domain=domain,
        state=state,
        device_class=next((value for value in map(_slug, classes) if value), None),
        unit_of_measurement=_unit(attributes.get("unit_of_measurement")),
        state_class=_member(attributes.get("state_class"), _STATE_CLASSES),
        friendly_name=_friendly_name(attributes.get("friendly_name")),
        temperature=_temperature(attributes.get("temperature")),
        hvac_action=_member(attributes.get("hvac_action"), _HVAC_ACTIONS),
        registry_names=tuple(sorted({n for n in map(_friendly_name, registry_names) if n})),
        name_too_long=any(isinstance(n, str) and len(n) > _MAX_NAME_CHARS for n in names[1:]),
        name_unreadable=any(
            isinstance(n, str) and len(n) <= _MAX_NAME_CHARS and not _is_readable(n)
            for n in names[1:]
        ),
        name_hides_charger=any(map(_is_lost_or_redacted, names[1:]))
        and any(isinstance(n, str) and mentions_charger(n) for n in names),
    )


def _mappings(items: object) -> Iterable[Mapping[str, Any]]:
    if not isinstance(items, Iterable):
        return ()
    return (item for item in items if isinstance(item, Mapping))


def _index_registry(registry: object) -> dict[str, list[Mapping[str, Any]]]:
    indexed: dict[str, list[Mapping[str, Any]]] = {}
    for entry in _mappings(registry):
        entity_id = entry.get("entity_id")
        if isinstance(entity_id, str):
            indexed.setdefault(entity_id, []).append(entry)
    return indexed


def _excluded_by_registry(entry: Mapping[str, Any]) -> bool:
    if any(entry.get(key) not in (None, "") for key in ("disabled_by", "hidden_by")):
        return True
    return (
        _member(entry.get("entity_category"), _PRIVATE_CATEGORIES) is not None
        or _member(entry.get("platform"), _PERSONAL_PLATFORMS) is not None
    )


def _plain_words(name: str) -> str:
    """Lowercase words without accents, keeping the letters of every alphabet."""
    decomposed = unicodedata.normalize("NFKD", name.lower())
    plain = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(re.findall(r"[^\W_]+", plain))


def mentions_charger(name: str) -> bool:
    """Whether ``name`` has any word that names an EV charger."""
    words = _plain_words(name)
    return bool(_NUMBERED_EV_WORDS.search(words) or _GENERIC_EV_WORDS.search(words))


def _words(value: str) -> str:
    """Lowercase, strip accents and reduce ``value`` to space-separated words."""
    decomposed = unicodedata.normalize("NFKD", value.lower())
    ascii_text = decomposed.encode("ascii", "ignore").decode("ascii")
    return " ".join(re.findall(r"[a-z0-9]+", ascii_text))


def _names_location(words: str) -> bool:
    if _LOCATION_WORDS.intersection(words.split()):
        return True
    padded = f" {words} "
    return any(f" {phrase} " in padded for phrase in _LOCATION_PHRASES)


def _state(domain: str, value: object) -> str | None:
    """Return the safe state string, or ``None`` to drop the entity."""
    if domain == "sensor":
        return _number_text(value)
    if domain == "number":
        return _number_text(value) or _member(value, _NO_READING) or "unknown"
    return _member(value, _STATE_VOCABULARY[domain]) or "unknown"


def _number_text(value: object) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    if isinstance(value, int) and value.bit_length() > 100:
        return None
    text = str(value).strip()
    if len(text) > _MAX_NUMBER_CHARS or not _NUMBER.fullmatch(text):
        return None
    return text if math.isfinite(float(text)) else None


def _temperature(value: object) -> float | None:
    text = _number_text(value)
    return None if text is None else float(text)


def _member(value: object, allowed: frozenset[str]) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    return text if text in allowed else None


def _slug(value: str) -> str | None:
    if not _SLUG.fullmatch(value) or _scrub(value) != value:
        return None
    return value


def _unit(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > _MAX_UNIT_CHARS or not text.isprintable() or _scrub(text) != text:
        return None
    return text


def _friendly_name(value: object) -> str | None:
    if not isinstance(value, str) or len(value) > _MAX_NAME_CHARS:
        return None
    printable = "".join(char if char.isprintable() else " " for char in value)
    return _scrub(" ".join(printable.split())) or None


def _is_readable(name: str) -> bool:
    """Whether every character of ``name`` is one the word check can rely on.

    Readable are letters, numbers, whitespace (separators and ASCII whitespace),
    the ASCII characters ``-_.:/'`` and a combining mark directly after a letter.
    """
    after_letter = False
    for char in name:
        kind = unicodedata.category(char)[0]
        if not (
            kind in "LNZ"
            or (kind == "M" and after_letter)
            or char in _READABLE_PUNCTUATION
            or (char.isascii() and char.isspace())
        ):
            return False
        after_letter = kind == "L"
    return True


def _is_lost_or_redacted(value: object) -> bool:
    """Whether the kept form of a name is missing text that the raw name had."""
    if not isinstance(value, str):
        return False
    if len(value) > _MAX_NAME_CHARS:
        return True
    printable = "".join(char if char.isprintable() else " " for char in value)
    text = " ".join(printable.split())
    return _scrub(text) != text


def _scrub(text: str) -> str:
    """Redact environment secrets and anything shaped like a secret or PII."""
    text = redact_secrets(text)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text
