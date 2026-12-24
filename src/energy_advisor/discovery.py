"""Read-only Home Assistant Energy Dashboard discovery.

The Energy Dashboard stores its meters in preferences that the HTTP REST API
does not expose. This module opens the Home Assistant WebSocket
(``/api/websocket``, or ``/core/websocket`` through the Supervisor proxy),
authenticates with the existing bearer token, and sends only
``energy/get_prefs``. It never calls ``energy/save_prefs`` or any other
mutating command.

Home Assistant has two grid layouts:

- Legacy (through 2026.2): ``flow_from`` / ``flow_to`` lists on a grid source.
- Flat (2026.3+): one import/export pair on the grid source itself, with
  ``entity_energy_price_export`` for a dynamic export price.

Both layouts are accepted. Secrets stay in the environment and are stripped
from every error string.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlparse, urlunparse

import yaml

from energy_advisor.config import AdvisorConfig, EntityMapping, TariffConfig
from energy_advisor.ha_client import HomeAssistantError
from energy_advisor.ha_env import resolve_home_assistant_auth

_GET_PREFS = "energy/get_prefs"
_AUTH = "auth"


class DiscoveryError(HomeAssistantError):
    """Energy Dashboard discovery failed, or the prefs cannot form a config."""


class JsonSocket(Protocol):
    """Minimal WebSocket surface used by discovery. Tests inject a fake."""

    def send(self, message: str) -> None: ...

    def recv(self, timeout: float | None = None) -> str | bytes: ...

    def close(self) -> None: ...


SocketFactory = Callable[[str], JsonSocket]


@dataclass(frozen=True, slots=True)
class DiscoveryResult:
    """Mapped advisor config plus diagnostics that YAML cannot hold."""

    config: AdvisorConfig | None
    warnings: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    yaml_text: str = ""
    raw_prefs: Mapping[str, Any] = field(default_factory=dict)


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
) -> DiscoveryResult:
    """Discover Energy Dashboard prefs using the environment credentials.

    Standalone installs use ``HA_URL`` and ``HA_TOKEN``. When those are unset
    and ``SUPERVISOR_TOKEN`` is present, discovery talks to the Supervisor
    Core proxy.
    """
    url, token = resolve_home_assistant_auth()
    return discover_energy_dashboard(
        url, token, socket_factory=socket_factory, timeout=timeout
    )


def discover_energy_dashboard(
    base_url: str,
    token: str,
    *,
    socket_factory: SocketFactory | None = None,
    timeout: float = 15.0,
) -> DiscoveryResult:
    """Authenticate, read ``energy/get_prefs``, and map the result."""
    cleaned_token = token.strip()
    if not cleaned_token:
        raise ValueError("token is required")
    prefs = fetch_energy_prefs(
        base_url,
        cleaned_token,
        socket_factory=socket_factory,
        timeout=timeout,
    )
    return map_energy_prefs(prefs)


def fetch_energy_prefs(
    base_url: str,
    token: str,
    *,
    socket_factory: SocketFactory | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Return the Energy Dashboard preferences object. Read-only."""
    url = websocket_url(base_url)
    factory = socket_factory or (lambda uri: _connect(uri, timeout))
    socket: JsonSocket | None = None
    deadline = time.monotonic() + timeout
    try:
        socket = factory(url)
        _authenticate(socket, token, deadline)
        result = _command(socket, 1, _GET_PREFS, token, deadline)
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
    return result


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
            "If one of those meters is your car charger, set entities.ev_charger in a "
            "custom advisor YAML and set config_path in Add-on Options to that file."
        )
    else:
        notes.append(
            "The Energy Dashboard does not list an EV charger. "
            "If you have one, set entities.ev_charger in a custom advisor YAML and "
            "set config_path in Add-on Options to that file."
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

    return connect(url, open_timeout=timeout, close_timeout=timeout, proxy=None)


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
    if command != _GET_PREFS:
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
            raise DiscoveryError(f"energy/get_prefs failed{suffix}")
        if message.get("type") in {"auth_invalid", "auth_required"}:
            raise DiscoveryError("Home Assistant WebSocket authentication failed")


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
        for key in (
            "stat_energy_from",
            "stat_energy_to",
            "stat_energy_from_grid",
            "stat_energy_from_solar",
            "stat_energy_to_home",
            "stat_energy_to_grid",
        ):
            value = _text(battery.get(key))
            if value:
                energy_ids.append(value)
    if soc:
        notes.append(f"Battery charge percent is taken from {soc}.")
        return soc, notes
    if energy_ids:
        notes.append(
            "The battery sensors on the Energy Dashboard measure energy in kWh ("
            + ", ".join(energy_ids)
            + "), not charge percent. To use a battery percentage sensor, set "
            "entities.battery_soc in a custom advisor YAML and set config_path in "
            "Add-on Options to that file."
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
