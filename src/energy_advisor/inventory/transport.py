"""Read-only WebSocket and REST reads against Home Assistant.

The Energy Dashboard stores its meters in preferences that the HTTP REST API
does not expose. This module opens the Home Assistant WebSocket
(``/api/websocket``, or ``/core/websocket`` through the Supervisor proxy),
authenticates with the existing bearer token, and sends only read-only
commands: ``energy/get_prefs``, ``config/entity_registry/list``, and
``config/device_registry/list``. It may also ``GET /api/states`` to enrich
battery percent and EV charger discovery and to build the home inventory. The
inventory-only scan sends just the entity registry command. The related-automation
read uses its own session, sends only ``search/related``, and keeps only the
automation ids from each reply. It never calls ``energy/save_prefs`` or any other
mutating command.

Secrets stay in the environment and are stripped from every error string.
Registry or ``/api/states`` failures never abort basic Energy Dashboard
discovery. Those optional lookup failures are logged and recorded as short,
secret-redacted Discovery notes.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlparse, urlunparse

import httpx

from energy_advisor.ha_env import redact_secrets
from energy_advisor.inventory.models import DiscoveryError

logger = logging.getLogger(__name__)

_GET_PREFS = "energy/get_prefs"
_ENTITY_REGISTRY = "config/entity_registry/list"
_DEVICE_REGISTRY = "config/device_registry/list"
_SEARCH_RELATED = "search/related"
_AUTH = "auth"
_READ_ONLY_COMMANDS = frozenset(
    {_GET_PREFS, _ENTITY_REGISTRY, _DEVICE_REGISTRY, _SEARCH_RELATED}
)
_AUTOMATION_ID = re.compile(r"automation\.[a-z0-9_]+")
_MAX_RELATED_CLOSE_SECONDS = 0.5
_STATES_PATH = "/api/states"
_MAX_WS_MESSAGE_BYTES = 32 * 1024 * 1024
_MAX_DIAGNOSTIC_REASON_CHARS = 120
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


class JsonSocket(Protocol):
    """Minimal WebSocket surface used by discovery. Tests inject a fake."""

    def send(self, message: str) -> None: ...

    def recv(self, timeout: float | None = None) -> str | bytes: ...

    def close(self) -> None: ...


SocketFactory = Callable[[str], JsonSocket]
StatesFetcher = Callable[[], Sequence[Mapping[str, Any]] | None]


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
    entities: tuple[Mapping[str, Any], ...] | None = None
    devices: tuple[Mapping[str, Any], ...] | None = None
    notes: list[str] = []
    with _session(
        base_url, token, socket_factory=socket_factory, timeout=timeout
    ) as (socket, deadline):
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
    if not isinstance(result, dict):
        raise DiscoveryError("energy/get_prefs result must be an object")
    return _RegistrySnapshot(
        prefs=result,
        entities=entities,
        devices=devices,
        notes=tuple(notes),
    )


def _fetch_entity_registry(
    base_url: str,
    token: str,
    *,
    socket_factory: SocketFactory | None,
    timeout: float,
) -> _OptionalRead:
    """Read only the entity registry. Connection and login failures raise."""
    with _session(
        base_url, token, socket_factory=socket_factory, timeout=timeout
    ) as (socket, deadline):
        return _optional_registry(socket, 1, _ENTITY_REGISTRY, token, deadline)


def _fetch_related_automations(
    base_url: str,
    token: str,
    entity_ids: Sequence[str],
    *,
    socket_factory: SocketFactory | None,
    timeout: float,
) -> dict[str, tuple[str, ...]]:
    """Map each entity to the automations that ``search/related`` lists for it.

    An entity that could not be checked has no key. Connection and login
    failures raise. ``timeout`` covers the whole session, closing included.
    """
    wanted = tuple(dict.fromkeys(entity_ids))
    related: dict[str, tuple[str, ...]] = {}
    if not wanted:
        return related
    # The closing handshake comes out of the budget, so a stalled server cannot
    # hold the caller past ``timeout``.
    close_timeout = min(_MAX_RELATED_CLOSE_SECONDS, timeout / 4)
    budget = timeout - close_timeout
    factory = socket_factory or (
        lambda uri: _connect(uri, budget, close_timeout=close_timeout)
    )
    with _session(
        base_url, token, socket_factory=factory, timeout=budget
    ) as (socket, deadline):
        for message_id, entity_id in enumerate(wanted, start=1):
            try:
                result = _command(
                    socket,
                    message_id,
                    _SEARCH_RELATED,
                    token,
                    deadline,
                    params={"item_type": "entity", "item_id": entity_id},
                )
            except Exception as exc:
                # Home Assistant's message can name automations and people.
                _record_related_failure(type(exc).__name__)
                if _websocket_unusable(exc):
                    break
                continue
            automations = _automation_ids(result)
            if automations is None:
                _record_related_failure("unexpected payload")
                continue
            related[entity_id] = automations
    return related


def _automation_ids(result: object) -> tuple[str, ...] | None:
    """Keep only automation ids from a ``search/related`` reply.

    The reply also names people, areas, devices and more, all dropped here.
    Home Assistant omits empty sets, so a missing key means none were found.
    A list with entries but no valid id is unknown, not empty.
    """
    if not isinstance(result, dict):
        return None
    listed = result.get("automation", [])
    if not isinstance(listed, list):
        return None
    valid = {item for item in listed if isinstance(item, str) and _AUTOMATION_ID.fullmatch(item)}
    if listed and not valid:
        return None
    return tuple(sorted(valid))


def _record_related_failure(reason: str) -> None:
    logger.warning("Related automations could not be read: %s", reason)


@contextmanager
def _session(
    base_url: str,
    token: str,
    *,
    socket_factory: SocketFactory | None,
    timeout: float,
) -> Iterator[tuple[JsonSocket, float]]:
    """Yield an authenticated socket and its deadline, and always close it.

    Errors leave as :class:`DiscoveryError` with the token redacted.
    """
    url = websocket_url(base_url)
    factory = socket_factory or (lambda uri: _connect(uri, timeout))
    socket: JsonSocket | None = None
    deadline = time.monotonic() + timeout
    try:
        socket = factory(url)
        _authenticate(socket, token, deadline)
        yield socket, deadline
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


def _connect(url: str, timeout: float, *, close_timeout: float | None = None) -> JsonSocket:
    from websockets.sync.client import connect

    return connect(
        url,
        open_timeout=timeout,
        close_timeout=timeout if close_timeout is None else close_timeout,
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
    params: Mapping[str, str] | None = None,
) -> Any:
    if command not in _READ_ONLY_COMMANDS:
        raise DiscoveryError(f"read-only discovery refused {command}")
    # ``id`` and ``type`` come last so ``params`` can never replace them.
    socket.send(json.dumps({**(params or {}), "id": message_id, "type": command}))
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
