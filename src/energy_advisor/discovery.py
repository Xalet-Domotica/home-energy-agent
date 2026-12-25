"""Read-only Home Assistant Energy Dashboard discovery.

The Energy Dashboard stores its meters in preferences that the HTTP REST API
does not expose. This module opens the Home Assistant WebSocket
(``/api/websocket``, or ``/core/websocket`` through the Supervisor proxy),
authenticates with the existing bearer token, and sends only read-only
commands: ``energy/get_prefs``, ``config/entity_registry/list``, and
``config/device_registry/list``. It may also ``GET /api/states`` to enrich
battery percent and EV charger discovery. It never calls ``energy/save_prefs``
or any other mutating command.

Home Assistant has two grid layouts:

- Legacy (through 2026.2): ``flow_from`` / ``flow_to`` lists on a grid source.
- Flat (2026.3+): one import/export pair on the grid source itself, with
  ``entity_energy_price_export`` for a dynamic export price.

Both layouts are accepted. Secrets stay in the environment and are stripped
from every error string. Registry or ``/api/states`` failures never abort
basic Energy Dashboard discovery. Those optional lookup failures are logged
and recorded as short, secret-redacted Discovery notes.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol
from urllib.parse import urlparse, urlunparse

import httpx
import yaml

from energy_advisor.config import AdvisorConfig, EntityMapping, TariffConfig
from energy_advisor.ha_client import HomeAssistantError
from energy_advisor.ha_env import redact_secrets, resolve_home_assistant_auth

logger = logging.getLogger(__name__)

_GET_PREFS = "energy/get_prefs"
_ENTITY_REGISTRY = "config/entity_registry/list"
_DEVICE_REGISTRY = "config/device_registry/list"
_AUTH = "auth"
_READ_ONLY_COMMANDS = frozenset({_GET_PREFS, _ENTITY_REGISTRY, _DEVICE_REGISTRY})
_STATES_PATH = "/api/states"
_MAX_WS_MESSAGE_BYTES = 32 * 1024 * 1024
_MAX_DIAGNOSTIC_REASON_CHARS = 120
_UNAVAILABLE = frozenset({"", "unavailable", "unknown", "none", "null"})
_CONNECTION_LOST_NAMES = frozenset(
    {
        "PayloadTooBig",
        "ConnectionClosed",
        "ConnectionClosedError",
        "ConnectionClosedOK",
        "BrokenPipeError",
        "ConnectionResetError",
        "ConnectionAbortedError",
    }
)
_BATTERY_ENERGY_KEYS = (
    "stat_energy_from",
    "stat_energy_to",
    "stat_energy_from_grid",
    "stat_energy_from_solar",
    "stat_energy_to_home",
    "stat_energy_to_grid",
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


class DiscoveryError(HomeAssistantError):
    """Energy Dashboard discovery failed, or the prefs cannot form a config."""


class JsonSocket(Protocol):
    """Minimal WebSocket surface used by discovery. Tests inject a fake."""

    def send(self, message: str) -> None: ...

    def recv(self, timeout: float | None = None) -> str | bytes: ...

    def close(self) -> None: ...


SocketFactory = Callable[[str], JsonSocket]
StatesFetcher = Callable[[], Sequence[Mapping[str, Any]] | None]


@dataclass(frozen=True, slots=True)
class DiscoveryResult:
    """Mapped advisor config plus diagnostics that YAML cannot hold."""

    config: AdvisorConfig | None
    warnings: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    yaml_text: str = ""
    raw_prefs: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _RegistrySnapshot:
    prefs: dict[str, Any]
    entities: tuple[Mapping[str, Any], ...] | None = None
    devices: tuple[Mapping[str, Any], ...] | None = None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _OptionalRead:
    items: tuple[Mapping[str, Any], ...] | None = None
    reason: str | None = None
    connection_lost: bool = False


def websocket_url(base_url: str) -> str:
    """Return the Home Assistant WebSocket URL for an HTTP(S) base URL."""
    cleaned = base_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("base_url must start with http:// or https://")
    scheme = "wss" if parsed.scheme == "https" else "ws"
    path = parsed.path.rstrip("/")
    host = parsed.hostname or ""
    if host == "supervisor" and path in {"", "/core", "/core/api"}:
        # Supervisor proxies Core WebSocket at /core/websocket, not /api/websocket.
        websocket_path = "/core/websocket"
    elif path.endswith("/api/websocket") or path.endswith("/core/websocket"):
        websocket_path = path
    elif path:
        websocket_path = f"{path}/api/websocket"
    else:
        websocket_path = "/api/websocket"
    return urlunparse((scheme, parsed.netloc, websocket_path, "", "", ""))


def discover_from_env(
    *,
    socket_factory: SocketFactory | None = None,
    timeout: float = 15.0,
    states_fetcher: StatesFetcher | None = None,
    http_transport: httpx.BaseTransport | None = None,
) -> DiscoveryResult:
    """Discover Energy Dashboard prefs using the environment credentials.

    Standalone installs use ``HA_URL`` and ``HA_TOKEN``. When those are unset
    and ``SUPERVISOR_TOKEN`` is present, discovery talks to the Supervisor
    Core proxy.
    """
    url, token = resolve_home_assistant_auth()
    return discover_energy_dashboard(
        url,
        token,
        socket_factory=socket_factory,
        timeout=timeout,
        states_fetcher=states_fetcher,
        http_transport=http_transport,
    )


def discover_energy_dashboard(
    base_url: str,
    token: str,
    *,
    socket_factory: SocketFactory | None = None,
    timeout: float = 15.0,
    states_fetcher: StatesFetcher | None = None,
    http_transport: httpx.BaseTransport | None = None,
) -> DiscoveryResult:
    """Authenticate, read Energy Dashboard prefs, and enrich optional sensors."""
    cleaned_token = token.strip()
    if not cleaned_token:
        raise ValueError("token is required")
    snapshot = fetch_discovery_snapshot(
        base_url,
        cleaned_token,
        socket_factory=socket_factory,
        timeout=timeout,
    )
    states_read = _load_states(
        base_url,
        cleaned_token,
        timeout=timeout,
        states_fetcher=states_fetcher,
        http_transport=http_transport,
    )
    mapped = map_energy_prefs(snapshot.prefs)
    enriched = enrich_discovery(
        mapped,
        entity_registry=snapshot.entities,
        device_registry=snapshot.devices,
        states=states_read.items,
    )
    extra_notes = list(snapshot.notes)
    if states_read.reason:
        extra_notes.append(
            _optional_skip_note("Home Assistant current states", states_read.reason)
        )
    return _with_extra_notes(enriched, extra_notes)


def fetch_energy_prefs(
    base_url: str,
    token: str,
    *,
    socket_factory: SocketFactory | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Return the Energy Dashboard preferences object. Read-only."""
    return fetch_discovery_snapshot(
        base_url,
        token,
        socket_factory=socket_factory,
        timeout=timeout,
        include_registries=False,
    ).prefs


def fetch_discovery_snapshot(
    base_url: str,
    token: str,
    *,
    socket_factory: SocketFactory | None = None,
    timeout: float = 15.0,
    include_registries: bool = True,
) -> _RegistrySnapshot:
    """Read prefs and, when possible, the entity and device registries."""
    url = websocket_url(base_url)
    factory = socket_factory or (lambda uri: _connect(uri, timeout))
    socket: JsonSocket | None = None
    deadline = time.monotonic() + timeout
    entities: tuple[Mapping[str, Any], ...] | None = None
    devices: tuple[Mapping[str, Any], ...] | None = None
    notes: list[str] = []
    try:
        socket = factory(url)
        _authenticate(socket, token, deadline)
        result = _command(socket, 1, _GET_PREFS, token, deadline)
        if include_registries:
            entity_read = _optional_registry(socket, 2, _ENTITY_REGISTRY, token, deadline)
            entities = entity_read.items
            if entity_read.reason:
                notes.append(
                    _record_optional_failure(
                        "Home Assistant entity registry",
                        entity_read.reason,
                    )
                )
            # A closed socket (PayloadTooBig, broken pipe, timeout) cannot
            # answer a second registry command without a duplicate failure.
            if not entity_read.connection_lost:
                device_read = _optional_registry(
                    socket, 3, _DEVICE_REGISTRY, token, deadline
                )
                devices = device_read.items
                if device_read.reason:
                    notes.append(
                        _record_optional_failure(
                            "Home Assistant device registry",
                            device_read.reason,
                        )
                    )
    except DiscoveryError as exc:
        raise DiscoveryError(_redact(str(exc), token)) from None
    except Exception as exc:
        raise DiscoveryError(_redact(f"Home Assistant WebSocket error: {exc}", token)) from None
    finally:
        if socket is not None:
            try:
                socket.close()
            except Exception:
                pass
    if not isinstance(result, dict):
        raise DiscoveryError("energy/get_prefs result must be an object")
    return _RegistrySnapshot(
        prefs=result,
        entities=entities,
        devices=devices,
        notes=tuple(notes),
    )


def map_energy_prefs(prefs: Mapping[str, Any]) -> DiscoveryResult:
    """Map Energy Dashboard prefs onto ``EntityMapping`` and ``TariffConfig``."""
    warnings: list[str] = []
    notes: list[str] = []
    sources = prefs.get("energy_sources")
    if sources is None:
        sources = []
    if not isinstance(sources, list):
        raise DiscoveryError("energy_sources must be a list")

    grids = [item for item in sources if isinstance(item, dict) and item.get("type") == "grid"]
    solars = [item for item in sources if isinstance(item, dict) and item.get("type") == "solar"]
    batteries = [
        item for item in sources if isinstance(item, dict) and item.get("type") == "battery"
    ]
    others = [
        str(item.get("type"))
        for item in sources
        if isinstance(item, dict) and item.get("type") not in {"grid", "solar", "battery"}
    ]
    if others:
        notes.append(
            "These Energy Dashboard sources are skipped because this advisor only "
            "reads electricity: " + ", ".join(sorted(set(others))) + "."
        )

    grid_import, import_price_entity, import_static, import_notes = _map_grid_import(grids)
    warnings.extend(import_notes)
    grid_export, export_price_entity, export_static, export_notes = _map_grid_export(grids)
    warnings.extend(export_notes)

    solar = _first_stat(solars, "stat_energy_from")
    if len(solars) > 1:
        warnings.append(
            f"Energy Dashboard has {len(solars)} solar sources; "
            f"using {solar!r} and ignoring the rest."
        )
    if solar is None:
        notes.append("No solar production sensor is set on the Energy Dashboard.")

    battery_soc, battery_notes = _map_battery(batteries)
    notes.extend(battery_notes)

    devices = prefs.get("device_consumption") or []
    if isinstance(devices, list) and devices:
        notes.append(
            "Device meters on the Energy Dashboard are not treated as an EV charger. "
            "If one of those meters is your car charger, set ev_charger_entity in "
            "Add-on Options to that cumulative kWh sensor. Auto-discovery stays on."
        )
    else:
        notes.append(
            "The Energy Dashboard does not list an EV charger. "
            "If you have one, set ev_charger_entity in Add-on Options to the "
            "cumulative kWh sensor. Auto-discovery stays on."
        )

    _warn_external_statistics(
        [grid_import, grid_export, solar, battery_soc, import_price_entity, export_price_entity],
        warnings,
    )

    if grid_import is None:
        warnings.append(
            "Energy Dashboard has no grid import meter (flow_from / stat_energy_from). "
            "A config cannot be built without entities.grid_import."
        )
        return DiscoveryResult(
            config=None,
            warnings=tuple(warnings),
            notes=tuple(notes),
            raw_prefs=dict(prefs),
        )

    tariff = _tariff_from_prices(
        import_price_entity,
        import_static,
        export_price_entity,
        export_static,
        warnings,
    )
    if tariff is None:
        return DiscoveryResult(
            config=None,
            warnings=tuple(warnings),
            notes=tuple(notes),
            raw_prefs=dict(prefs),
        )

    config = AdvisorConfig(
        entities=EntityMapping(
            grid_import=grid_import,
            grid_export=grid_export,
            solar_production=solar,
            battery_soc=battery_soc,
        ),
        tariff=tariff,
    )
    return DiscoveryResult(
        config=config,
        warnings=tuple(warnings),
        notes=tuple(notes),
        yaml_text=config_to_yaml(config, warnings=warnings, notes=notes),
        raw_prefs=dict(prefs),
    )


def enrich_discovery(
    result: DiscoveryResult,
    *,
    entity_registry: Sequence[Mapping[str, Any]] | None,
    device_registry: Sequence[Mapping[str, Any]] | None,
    states: Sequence[Mapping[str, Any]] | None,
) -> DiscoveryResult:
    """Fill ``battery_soc`` and ``ev_charger`` from registries and current states.

    Missing registries or states leave the Energy Dashboard mapping unchanged.
    Ambiguous EV charger matches stay unset and are listed in the notes.
    """
    if result.config is None:
        return result
    notes = list(result.notes)
    entities = result.config.entities
    battery_soc = entities.battery_soc
    ev_charger = entities.ev_charger
    state_map = _index_states(states)
    entity_map = _index_entities(entity_registry)
    device_map = _index_devices(device_registry)

    if battery_soc is None and entity_map and state_map:
        detected_soc = _detect_battery_soc(result.raw_prefs, entity_map, state_map)
        if detected_soc:
            battery_soc = detected_soc
            notes = _drop_notes(notes, "battery_soc_entity", "measure energy in kWh")
            notes.append(f"Auto-detected battery charge percent sensor: {detected_soc}.")

    if ev_charger is None and entity_map and state_map:
        chosen, candidates = _detect_ev_charger(
            result.raw_prefs,
            entity_map,
            device_map,
            state_map,
        )
        if chosen:
            ev_charger = chosen
            notes = _drop_notes(notes, "EV charger", "ev_charger_entity")
            notes.append(f"Auto-detected EV charger energy meter: {chosen}.")
        elif candidates:
            notes = _drop_notes(notes, "EV charger", "ev_charger_entity")
            listed = ", ".join(candidates)
            notes.append(
                "Multiple EV charger energy meters were found: "
                + listed
                + ". Set ev_charger_entity in Add-on Options to the meter you want. "
                "Auto-discovery stays on."
            )

    if (
        battery_soc == entities.battery_soc
        and ev_charger == entities.ev_charger
        and notes == list(result.notes)
    ):
        return result

    config = result.config.model_copy(
        update={
            "entities": entities.model_copy(
                update={"battery_soc": battery_soc, "ev_charger": ev_charger}
            )
        }
    )
    return replace(
        result,
        config=config,
        notes=tuple(notes),
        yaml_text=config_to_yaml(config, warnings=result.warnings, notes=notes),
    )


def notes_after_entity_overrides(
    notes: Sequence[str],
    *,
    ev_charger_entity: str | None = None,
    battery_soc_entity: str | None = None,
) -> tuple[str, ...]:
    """Rewrite discovery notes so they name the sensors actually in use."""
    rewritten = list(notes)
    charger = _text(ev_charger_entity)
    battery = _text(battery_soc_entity)
    if battery:
        rewritten = _drop_notes(
            rewritten,
            "battery_soc_entity",
            "measure energy in kWh",
            "Auto-detected battery charge percent sensor",
            "Battery charge percent is taken from",
        )
        rewritten.append(f"Battery charge percent is taken from {battery}.")
    if charger:
        rewritten = _drop_notes(
            rewritten,
            "EV charger",
            "ev_charger_entity",
            "Auto-detected EV charger energy meter",
            "Multiple EV charger energy meters",
        )
        rewritten.append(f"EV charger energy meter is taken from {charger}.")
    return tuple(rewritten)


def config_to_yaml(
    config: AdvisorConfig,
    *,
    warnings: Sequence[str] = (),
    notes: Sequence[str] = (),
) -> str:
    """Render a ready-to-use advisor YAML document. Contains no secrets."""
    entities = {
        key: value
        for key, value in config.entities.model_dump().items()
        if value is not None
    }
    tariff: dict[str, Any] = {
        "kind": config.tariff.kind,
        "export_compensation_eur_per_kwh": config.tariff.export_compensation_eur_per_kwh,
        "cap_export_credit_at_import_cost": config.tariff.cap_export_credit_at_import_cost,
    }
    if config.tariff.kind == "flat":
        tariff["import_rate_eur_per_kwh"] = config.tariff.import_rate_eur_per_kwh
    elif config.tariff.kind == "sensor":
        tariff["import_price_entity"] = config.tariff.import_price_entity
        if config.tariff.export_price_entity:
            tariff["export_price_entity"] = config.tariff.export_price_entity
    payload = {"entities": entities, "tariff": tariff}
    comments = [
        "# Generated by energy-advisor discover from the Home Assistant Energy Dashboard.",
        "# Secrets (HA_TOKEN) stay in the environment and are not written here.",
    ]
    for warning in warnings:
        comments.append(f"# Warning: {warning}")
    for note in notes:
        comments.append(f"# Note: {note}")
    body = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    return "\n".join(comments) + "\n" + body


def _connect(url: str, timeout: float) -> JsonSocket:
    from websockets.sync.client import connect

    return connect(
        url,
        open_timeout=timeout,
        close_timeout=timeout,
        proxy=None,
        max_size=_MAX_WS_MESSAGE_BYTES,
    )


def _authenticate(socket: JsonSocket, token: str, deadline: float) -> None:
    hello = _recv_json(socket, token, deadline)
    if hello.get("type") != "auth_required":
        raise DiscoveryError("Home Assistant WebSocket did not request authentication")
    socket.send(json.dumps({"type": _AUTH, "access_token": token}))
    reply = _recv_json(socket, token, deadline)
    kind = reply.get("type")
    if kind == "auth_ok":
        return
    if kind == "auth_invalid":
        raise DiscoveryError("Home Assistant rejected the access token")
    raise DiscoveryError("Home Assistant WebSocket authentication failed")


def _command(
    socket: JsonSocket,
    message_id: int,
    command: str,
    token: str,
    deadline: float,
) -> Any:
    if command not in _READ_ONLY_COMMANDS:
        raise DiscoveryError(f"read-only discovery refused {command}")
    socket.send(json.dumps({"id": message_id, "type": command}))
    while True:
        message = _recv_json(socket, token, deadline)
        if message.get("id") != message_id:
            continue
        if message.get("type") == "result":
            if message.get("success") is True:
                return message.get("result")
            error = message.get("error")
            detail = ""
            if isinstance(error, dict):
                detail = _redact(str(error.get("message") or error.get("code") or ""), token)
            suffix = f": {detail}" if detail else ""
            raise DiscoveryError(f"{command} failed{suffix}")
        if message.get("type") in {"auth_invalid", "auth_required"}:
            raise DiscoveryError("Home Assistant WebSocket authentication failed")


def _optional_registry(
    socket: JsonSocket,
    message_id: int,
    command: str,
    token: str,
    deadline: float,
) -> _OptionalRead:
    try:
        result = _command(socket, message_id, command, token, deadline)
    except Exception as exc:
        return _OptionalRead(
            reason=_short_redacted_reason(exc, token),
            connection_lost=_websocket_unusable(exc),
        )
    items = _as_mapping_tuple(result)
    if items is None:
        return _OptionalRead(reason="unexpected payload")
    return _OptionalRead(items=items)


def _load_states(
    base_url: str,
    token: str,
    *,
    timeout: float,
    states_fetcher: StatesFetcher | None,
    http_transport: httpx.BaseTransport | None,
) -> _OptionalRead:
    try:
        if states_fetcher is not None:
            payload = states_fetcher()
        else:
            payload = _fetch_states(base_url, token, timeout, http_transport)
    except Exception as exc:
        reason = _short_redacted_reason(exc, token)
        _record_optional_failure("Home Assistant current states", reason)
        return _OptionalRead(reason=reason)
    if payload is None:
        return _OptionalRead()
    items = _as_mapping_tuple(payload)
    if items is None:
        reason = "unexpected payload"
        _record_optional_failure("Home Assistant current states", reason)
        return _OptionalRead(reason=reason)
    return _OptionalRead(items=items)


def _fetch_states(
    base_url: str,
    token: str,
    timeout: float,
    transport: httpx.BaseTransport | None,
) -> Any:
    cleaned_url = base_url.strip().rstrip("/")
    if not cleaned_url.startswith(("http://", "https://")):
        raise ValueError("base_url must start with http:// or https://")
    with httpx.Client(
        base_url=cleaned_url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        },
        transport=transport,
        timeout=timeout,
        follow_redirects=False,
    ) as client:
        if _STATES_PATH != "/api/states":
            raise DiscoveryError(f"read-only discovery refused GET {_STATES_PATH}")
        response = client.get(_STATES_PATH)
        if response.status_code != 200:
            raise DiscoveryError(
                f"Home Assistant returned HTTP {response.status_code} for GET {_STATES_PATH}"
            )
        return response.json()


def _recv_json(socket: JsonSocket, token: str, deadline: float) -> dict[str, Any]:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise DiscoveryError("Home Assistant WebSocket timed out")
    try:
        raw = socket.recv(timeout=remaining)
    except TimeoutError:
        raise DiscoveryError("Home Assistant WebSocket timed out") from None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        raise DiscoveryError("Home Assistant WebSocket returned non-JSON") from None
    if not isinstance(payload, dict):
        raise DiscoveryError("Home Assistant WebSocket message must be an object")
    return payload


def _map_grid_import(
    grids: Sequence[Mapping[str, Any]],
) -> tuple[str | None, str | None, float | None, list[str]]:
    warnings: list[str] = []
    flows = _import_flows(grids)
    if len(grids) > 1:
        warnings.append(
            f"Energy Dashboard has {len(grids)} grid sources; using the first import meter."
        )
    if len(flows) > 1:
        extras = ", ".join(flow["stat"] for flow in flows[1:] if flow["stat"])
        warnings.append(
            "Energy Dashboard has multiple grid import flows; using "
            f"{flows[0]['stat']!r} and ignoring {extras}."
        )
    if not flows:
        return None, None, None, warnings
    chosen = flows[0]
    if chosen["stat_cost"] and not chosen["price_entity"] and chosen["static"] is None:
        warnings.append(
            f"Grid import {chosen['stat']!r} has a cost statistic but no price entity "
            "or static price. Add tariff rates yourself."
        )
    return chosen["stat"], chosen["price_entity"], chosen["static"], warnings


def _map_grid_export(
    grids: Sequence[Mapping[str, Any]],
) -> tuple[str | None, str | None, float | None, list[str]]:
    warnings: list[str] = []
    flows = _export_flows(grids)
    if len(flows) > 1:
        extras = ", ".join(flow["stat"] for flow in flows[1:] if flow["stat"])
        warnings.append(
            "Energy Dashboard has multiple grid export flows; using "
            f"{flows[0]['stat']!r} and ignoring {extras}."
        )
    if not flows:
        return None, None, None, warnings
    chosen = flows[0]
    if chosen["stat_cost"] and not chosen["price_entity"] and chosen["static"] is None:
        warnings.append(
            f"Grid export {chosen['stat']!r} has a compensation statistic but no price "
            "entity or static price. Export credit stays at the configured fallback."
        )
    return chosen["stat"], chosen["price_entity"], chosen["static"], warnings


def _import_flows(grids: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    flows: list[dict[str, Any]] = []
    for grid in grids:
        nested = grid.get("flow_from")
        if isinstance(nested, list):
            for item in nested:
                if not isinstance(item, dict):
                    continue
                stat = _text(item.get("stat_energy_from"))
                if not stat:
                    continue
                flows.append(
                    {
                        "stat": stat,
                        "stat_cost": _text(item.get("stat_cost")),
                        "price_entity": _text(item.get("entity_energy_price")),
                        "static": _number(item.get("number_energy_price")),
                    }
                )
            continue
        stat = _text(grid.get("stat_energy_from"))
        if not stat:
            continue
        flows.append(
            {
                "stat": stat,
                "stat_cost": _text(grid.get("stat_cost")),
                "price_entity": _text(grid.get("entity_energy_price")),
                "static": _number(grid.get("number_energy_price")),
            }
        )
    return flows


def _export_flows(grids: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    flows: list[dict[str, Any]] = []
    for grid in grids:
        nested = grid.get("flow_to")
        if isinstance(nested, list):
            for item in nested:
                if not isinstance(item, dict):
                    continue
                stat = _text(item.get("stat_energy_to"))
                if not stat:
                    continue
                flows.append(
                    {
                        "stat": stat,
                        "stat_cost": _text(item.get("stat_compensation")),
                        "price_entity": _text(item.get("entity_energy_price")),
                        "static": _number(item.get("number_energy_price")),
                    }
                )
            continue
        stat = _text(grid.get("stat_energy_to"))
        if not stat:
            continue
        flows.append(
            {
                "stat": stat,
                "stat_cost": _text(grid.get("stat_compensation")),
                "price_entity": _text(grid.get("entity_energy_price_export")),
                "static": _number(grid.get("number_energy_price_export")),
            }
        )
    return flows


def _map_battery(batteries: Sequence[Mapping[str, Any]]) -> tuple[str | None, list[str]]:
    notes: list[str] = []
    if not batteries:
        notes.append("No battery is set on the Energy Dashboard.")
        return None, notes
    if len(batteries) > 1:
        notes.append(
            f"The Energy Dashboard has {len(batteries)} batteries. "
            "The first charge-percent sensor is used."
        )
    soc = None
    energy_ids: list[str] = []
    for battery in batteries:
        if soc is None:
            soc = _text(battery.get("stat_soc"))
        energy_ids.extend(_battery_energy_ids((battery,)))
    if soc:
        notes.append(f"Battery charge percent is taken from {soc}.")
        return soc, notes
    if energy_ids:
        notes.append(
            "The battery sensors on the Energy Dashboard measure energy in kWh ("
            + ", ".join(energy_ids)
            + "), not charge percent. To use a battery percentage sensor, set "
            "battery_soc_entity in Add-on Options. Auto-discovery stays on."
        )
        return None, notes
    notes.append(
        "The battery on the Energy Dashboard has neither a charge-percent sensor "
        "nor kWh energy meters."
    )
    return None, notes


def _tariff_from_prices(
    import_price_entity: str | None,
    import_static: float | None,
    export_price_entity: str | None,
    export_static: float | None,
    warnings: list[str],
) -> TariffConfig | None:
    if export_static is not None and export_static < 0:
        warnings.append(
            "Energy Dashboard export price is negative; static export compensation stays 0."
        )
        export_static = None
    export_compensation = export_static if export_static is not None else 0.0
    if import_price_entity:
        if import_static is not None:
            warnings.append(
                "Grid import lists both a price entity and a static price; using the price entity."
            )
        return TariffConfig(
            kind="sensor",
            import_price_entity=import_price_entity,
            export_price_entity=export_price_entity,
            export_compensation_eur_per_kwh=export_compensation,
            cap_export_credit_at_import_cost=True,
        )
    if import_static is None or import_static < 0:
        warnings.append(
            "Energy Dashboard has no usable import price entity or static import price. "
            "Set tariff.kind and the rates yourself."
        )
        return None
    if export_price_entity:
        warnings.append(
            f"Export price sensor {export_price_entity!r} needs tariff kind sensor. "
            "Import uses a static price, so export compensation falls back to "
            f"{export_compensation} unless you switch the tariff to kind: sensor."
        )
    return TariffConfig(
        kind="flat",
        import_rate_eur_per_kwh=import_static,
        export_compensation_eur_per_kwh=export_compensation,
        cap_export_credit_at_import_cost=True,
    )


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


def _battery_energy_ids(batteries: Sequence[Mapping[str, Any]]) -> list[str]:
    found: list[str] = []
    for battery in batteries:
        for key in _BATTERY_ENERGY_KEYS:
            value = _text(battery.get(key))
            if value and value not in found:
                found.append(value)
    return found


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
    return raw.strip().lower() not in _UNAVAILABLE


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
        if not text or text.lower() in _UNAVAILABLE:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
        if not math.isfinite(number):
            return None
        return number
    return None


def _drop_notes(notes: Sequence[str], *needles: str) -> list[str]:
    kept: list[str] = []
    for note in notes:
        if any(needle in note for needle in needles):
            continue
        kept.append(note)
    return kept


def _as_mapping_tuple(payload: object) -> tuple[Mapping[str, Any], ...] | None:
    if payload is None:
        return None
    if isinstance(payload, dict):
        nested = payload.get("entities") or payload.get("devices") or payload.get("states")
        if nested is not None:
            payload = nested
        else:
            return None
    if not isinstance(payload, list):
        return None
    items = tuple(item for item in payload if isinstance(item, dict))
    return items


def _first_stat(sources: Sequence[Mapping[str, Any]], key: str) -> str | None:
    for source in sources:
        value = _text(source.get(key))
        if value:
            return value
    return None


def _text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _number(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return number
    return None


def _warn_external_statistics(entity_ids: Sequence[str | None], warnings: list[str]) -> None:
    external = [entity_id for entity_id in entity_ids if entity_id and ":" in entity_id]
    if not external:
        return
    warnings.append(
        "Energy Dashboard uses external statistic ids that /api/states and "
        "/api/history/period cannot query: " + ", ".join(external)
    )


def _redact(message: str, token: str) -> str:
    if token and token in message:
        return message.replace(token, "[REDACTED]")
    return message


def _short_redacted_reason(exc: BaseException, token: str) -> str:
    name = type(exc).__name__
    raw = str(exc).strip() or name
    if name not in raw and name in {"PayloadTooBig", "TimeoutError"}:
        raw = f"{name}: {raw}"
    cleaned = redact_secrets(_redact(raw, token), extra=(token,))
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > _MAX_DIAGNOSTIC_REASON_CHARS:
        cleaned = cleaned[: _MAX_DIAGNOSTIC_REASON_CHARS - 3] + "..."
    return cleaned


def _websocket_unusable(exc: BaseException) -> bool:
    pending: list[BaseException] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        ident = id(current)
        if ident in seen:
            continue
        seen.add(ident)
        if type(current).__name__ in _CONNECTION_LOST_NAMES:
            return True
        if isinstance(
            current,
            (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, EOFError),
        ):
            return True
        text = str(current).lower()
        if "timed out" in text or "broken pipe" in text or "connection closed" in text:
            return True
        if "payload" in text and "too" in text:
            return True
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
    return False


def _optional_skip_note(source: str, reason: str) -> str:
    return (
        "Automatic EV/battery sensor lookup may be incomplete because "
        f"{source} could not be read ({reason})."
    )


def _record_optional_failure(source: str, reason: str) -> str:
    logger.warning("%s could not be read: %s", source, reason)
    return _optional_skip_note(source, reason)


def _with_extra_notes(result: DiscoveryResult, extra: Sequence[str]) -> DiscoveryResult:
    if not extra:
        return result
    notes = tuple([*result.notes, *extra])
    yaml_text = result.yaml_text
    if result.config is not None:
        yaml_text = config_to_yaml(result.config, warnings=result.warnings, notes=notes)
    return replace(result, notes=notes, yaml_text=yaml_text)
