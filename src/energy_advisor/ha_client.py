"""Home Assistant access: the read-only energy data port and the gated writer.

``EnergyDataSource`` is the port. ``HomeAssistantClient`` is the adapter. It
issues only ``GET /api/states/{entity_id}`` and
``GET /api/history/period/{start}``. It never calls ``/api/services`` or any
other mutating route.

``AutomationWriter`` is a separate class, so that holding a data source never
grants write access. Only the action gateway may use it. It touches nothing but
automations whose config id it accepts (``xalet_energy_<16 hex>_<slot>``):

- ``GET``, ``POST`` and ``DELETE /api/config/automation/config/{config_id}``
- ``GET /api/states``, to resolve a config id to its ``automation.*`` entity
- ``POST /api/services/automation/turn_off`` for that one entity

It follows no redirects and never retries. Its errors carry the HTTP status,
never the response body or the token.

Timezones. Home Assistant timestamps are ISO-8601, usually with an offset.
Hour buckets follow the clock of ``start``:

- Aware ``start``: every sample is converted to ``start.tzinfo`` before
  bucketing. Point timestamps are aware, on the hour, in that zone, so
  ``timestamp.hour`` is the local hour the tariff engine expects.
- Naive ``start``: offsets are dropped and the wall clock is kept. Pass naive
  bounds only when the history timestamps are already in local time.

Cumulative kWh sensors (grid import, grid export, solar, EV) become
non-negative hourly deltas. ``unavailable``, ``unknown``, empty, and
non-numeric states are missing data (``None``), never zero. A downward step
is a meter reset and is skipped. ``battery_soc`` is the percent reading in
effect at the end of the hour, kept only when it falls in ``0..100``.

Climate history (``ClimateHistorySource``) is not bucketed by hour. It is one
history ``GET`` for full rows, reduced to the points where mode,
``hvac_action`` or setpoint change, under a total time budget.
"""

from __future__ import annotations

import bisect
import math
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, wait
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, NamedTuple, Protocol, Self, TypeVar, runtime_checkable
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict

from energy_advisor.config import EntityMapping
from energy_advisor.engine.metrics import HourlyEnergyPoint
from energy_advisor.ha_env import resolve_home_assistant_auth
from energy_advisor.inventory.privacy import SafeClimateSample, sanitize_climate_sample
from energy_advisor.prices import normalize_price

_ENERGY = Decimal("0.000001")
# 0.000001 kWh of noise is not a meter reset. A larger drop is.
_STEP_NOISE = Decimal("0.000001")
_NON_NUMERIC = frozenset({"", "unavailable", "unknown", "none", "null", "nan"})
_UNAVAILABLE = frozenset({"", "unavailable", "unknown", "none", "null"})

CLIMATE_HISTORY_ROW_CAP = 10_000  # raw rows per entity, counted before collapsing
CLIMATE_HISTORY_TIMEOUT_S = 10.0  # for the whole read, not per socket operation
METER_HISTORY_TIMEOUT_S = 10.0  # likewise

_T = TypeVar("_T")

_CONFIG_ID = re.compile(r"xalet_energy_[0-9a-f]{16}_[1-9]")
_AUTOMATION_ENTITY = re.compile(r"automation\.[a-z0-9_]+")

_POINT_FIELD = {
    "grid_import": "grid_import_kwh",
    "grid_export": "grid_export_kwh",
    "solar_production": "solar_production_kwh",
    "ev_charger": "ev_charge_kwh",
    "battery_soc": "battery_soc_pct",
}


class HomeAssistantError(RuntimeError):
    """Home Assistant returned an error, or this client refused the call."""


class HistoryTimeoutError(HomeAssistantError):
    """The climate history read did not finish within its time budget."""


class HomeAssistantWriteError(HomeAssistantError):
    """An ``AutomationWriter`` request failed.

    ``status`` is the HTTP status Home Assistant answered with. ``None`` means a
    timeout or lost connection: a write may or may not have happened.
    """

    def __init__(self, message: str, *, status: int | None) -> None:
        super().__init__(message)
        self.status = status


class AutomationState(NamedTuple):
    """The ``automation.*`` entity behind one config id."""

    entity_id: str
    enabled: bool


class EntityStatus(BaseModel):
    """Current Home Assistant state for one configured entity.

    ``available`` is false when ``state`` is ``unavailable``, ``unknown``,
    or empty. ``state`` keeps the raw string either way. A non-numeric state
    such as ``on`` is still available; hourly energy code maps it to ``None``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    entity_id: str
    state: str
    available: bool
    last_updated: datetime | None
    unit: str | None


@runtime_checkable
class EnergyDataSource(Protocol):
    """Port for hourly energy readings and current entity status.

    Both adapters in this package (``HomeAssistantClient`` and
    ``DemoDataSource``) implement it. Detectors consume the results and do
    not talk to Home Assistant themselves.
    """

    def fetch_hourly_points(
        self,
        start: datetime,
        end: datetime,
        entities: EntityMapping,
    ) -> list[HourlyEnergyPoint]:
        """Return one point per local hour in ``[start, end)``."""

    def fetch_entity_statuses(self, entities: EntityMapping) -> dict[str, EntityStatus]:
        """Return the current status of each configured entity, keyed by id."""

    def fetch_hourly_prices(
        self,
        start: datetime,
        end: datetime,
        entity_ids: Sequence[str],
    ) -> dict[str, list[Decimal | None]]:
        """Return one normalized per-kWh price per hour for each entity.

        ``None`` means that hour had no usable numeric price. It is not zero.
        """
        ...

    def fetch_statuses(self, entity_ids: Sequence[str]) -> dict[str, EntityStatus]:
        """Return the current status of each entity id."""
        ...


@dataclass(frozen=True, slots=True)
class ClimateTransition:
    """Mode, ``hvac_action`` and setpoint from ``at`` until the next transition."""

    at: datetime
    state: str
    hvac_action: str | None
    setpoint: float | None  # in the device's own unit


@dataclass(frozen=True, slots=True)
class ClimateHistory:
    """One climate entity's history, oldest first.

    Time before the first transition is unknown. ``truncated_before`` is set
    when the raw row cap dropped older rows: everything before it was cut off,
    and it equals the first transition's ``at``.
    """

    transitions: tuple[ClimateTransition, ...] = ()
    truncated_before: datetime | None = None


@runtime_checkable
class ClimateHistorySource(Protocol):
    """Optional port for climate history, separate from ``EnergyDataSource``."""

    def fetch_climate_history(
        self,
        start: datetime,
        end: datetime,
        entity_ids: Sequence[str],
    ) -> dict[str, ClimateHistory]:
        """Return the history in ``[start, end)`` for each requested entity id."""
        ...


@dataclass(frozen=True, slots=True)
class MeterReading:
    """One state of a cumulative meter. ``value`` is ``None`` when it had no number."""

    at: datetime
    value: Decimal | None
    unit: str | None


@runtime_checkable
class MeterHistorySource(Protocol):
    """Optional port for the raw history of one meter."""

    def fetch_meter_history(
        self,
        start: datetime,
        end: datetime,
        entity_id: str,
    ) -> list[MeterReading]:
        """Return the readings of ``entity_id`` in ``[start, end)``."""
        ...


@dataclass(frozen=True, slots=True)
class _Sample:
    at: datetime
    value: Decimal | None


@dataclass(frozen=True, slots=True)
class _PriceSample:
    at: datetime
    value: Decimal | None
    unit: str | None


class HomeAssistantClient:
    """Read-only ``httpx`` client for Home Assistant states and history.

    ``base_url`` is the Home Assistant root (``http://homeassistant.local:8123``),
    not a path under ``/api``. ``token`` is sent as a Bearer token. Pass
    ``transport`` in tests; ``httpx.MockTransport`` keeps the suite offline.
    Redirects are not followed.
    """

    def __init__(
        self,
        base_url: str,
        token: str,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 15.0,
    ) -> None:
        self._http = _http_client(base_url, token, transport, timeout)

    @classmethod
    def from_env(
        cls,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 15.0,
    ) -> HomeAssistantClient:
        """Build a client from ``HA_URL`` and ``HA_TOKEN``.

        When those variables are unset and ``SUPERVISOR_TOKEN`` is present,
        connect to the Supervisor Core proxy at ``http://supervisor/core``.
        Explicit ``HA_URL`` and ``HA_TOKEN`` keep the standalone behaviour.
        Raises ``ValueError`` naming every missing variable. Blank values
        count as missing. These secrets are never read from YAML.
        """
        url, token = resolve_home_assistant_auth()
        return cls(url, token, transport, timeout)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> HomeAssistantClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def fetch_hourly_points(
        self,
        start: datetime,
        end: datetime,
        entities: EntityMapping,
    ) -> list[HourlyEnergyPoint]:
        """Return one point per local hour in ``[start, end)``.

        The first point is labeled with the hour containing ``start`` (floored).
        ``end`` is exclusive. History is requested for exactly that window.
        See the module docstring for timezones and meter deltas.
        """
        if (start.tzinfo is None) != (end.tzinfo is None):
            raise ValueError("start and end must both be naive or both be timezone-aware")
        hours = _hours_between(start, end)
        if not hours:
            return []

        roles = _roles(entities)
        payload = self._get(
            _history_path(start),
            {
                "filter_entity_id": ",".join(entity_id for _, entity_id, _ in roles),
                "end_time": end.isoformat(),
            },
        )
        grouped = _group_history(payload, start)
        series = {
            role: _series_values(kind, grouped.get(entity_id, []), hours)
            for role, entity_id, kind in roles
        }
        return _points_for(hours, series)

    def fetch_entity_statuses(self, entities: EntityMapping) -> dict[str, EntityStatus]:
        """GET ``/api/states/{entity_id}`` for each configured entity."""
        statuses: dict[str, EntityStatus] = {}
        for _, entity_id, _ in _roles(entities):
            payload = self._get(_state_path(entity_id))
            if not isinstance(payload, dict):
                raise HomeAssistantError(f"state response for {entity_id} must be an object")
            status = _status_from_payload(entity_id, payload)
            statuses[status.entity_id] = status
        return statuses

    def fetch_hourly_prices(
        self,
        start: datetime,
        end: datetime,
        entity_ids: Sequence[str],
    ) -> dict[str, list[Decimal | None]]:
        """GET history for price sensors and align a per-kWh rate to each hour.

        Each hour is a time-weighted average of the normalized prices in
        effect during ``[hour, next_hour)``. A sample that arrives within 60
        seconds after the hour boundary still counts as that hour's opening
        price, because Home Assistant often records the update a moment late.
        Unavailable, unknown, non-numeric, and unrecognized units make the
        hour ``None``. A missing price is never stored as zero. See
        ``energy_advisor.prices`` for unit assumptions.
        """
        if (start.tzinfo is None) != (end.tzinfo is None):
            raise ValueError("start and end must both be naive or both be timezone-aware")
        hours = _hours_between(start, end)
        unique_ids = [entity_id for entity_id in dict.fromkeys(entity_ids) if entity_id]
        if not hours or not unique_ids:
            return {entity_id: [None] * len(hours) for entity_id in unique_ids}

        payload = self._get(
            _history_path(start),
            {
                "filter_entity_id": ",".join(unique_ids),
                "end_time": end.isoformat(),
            },
        )
        grouped = _group_price_history(payload, start)
        return {
            entity_id: _hourly_prices(grouped.get(entity_id, []), hours) for entity_id in unique_ids
        }

    def fetch_statuses(self, entity_ids: Sequence[str]) -> dict[str, EntityStatus]:
        """GET ``/api/states/{entity_id}`` for each entity id."""
        statuses: dict[str, EntityStatus] = {}
        for entity_id in dict.fromkeys(entity_ids):
            if not entity_id:
                continue
            payload = self._get(_state_path(entity_id))
            if not isinstance(payload, dict):
                raise HomeAssistantError(f"state response for {entity_id} must be an object")
            status = _status_from_payload(entity_id, payload)
            statuses[status.entity_id] = status
        return statuses

    def fetch_climate_history(
        self,
        start: datetime,
        end: datetime,
        entity_ids: Sequence[str],
    ) -> dict[str, ClimateHistory]:
        """GET history for climate entities and keep only the transitions.

        Full rows are requested, because ``hvac_action`` and the setpoint are
        attributes. Each row is reduced by ``sanitize_climate_sample``. Only the
        newest ``CLIMATE_HISTORY_ROW_CAP`` raw rows of an entity are kept, and
        there is no pagination. An entity without rows has no transitions.

        Raises ``HistoryTimeoutError`` when the whole read takes longer than
        ``CLIMATE_HISTORY_TIMEOUT_S``, and ``HomeAssistantError`` for any other
        failure.
        """
        if (start.tzinfo is None) != (end.tzinfo is None):
            raise ValueError("start and end must both be naive or both be timezone-aware")
        unique_ids = [entity_id for entity_id in dict.fromkeys(entity_ids) if entity_id]
        if not instant_before(start, end) or not unique_ids:
            return {entity_id: ClimateHistory() for entity_id in unique_ids}

        budget = CLIMATE_HISTORY_TIMEOUT_S

        def read() -> dict[str, ClimateHistory]:
            try:
                payload = self._get(
                    _history_path(start),
                    {"filter_entity_id": ",".join(unique_ids), "end_time": end.isoformat()},
                    timeout=budget,
                )
            except httpx.TimeoutException:
                raise HistoryTimeoutError("climate history read timed out") from None
            except httpx.HTTPError:
                raise HomeAssistantError("climate history read failed") from None
            return _climate_histories(payload, start, unique_ids)

        return _within_budget(read, budget)

    def fetch_meter_history(
        self,
        start: datetime,
        end: datetime,
        entity_id: str,
    ) -> list[MeterReading]:
        """GET the history of one cumulative meter, under a total time budget.

        Raises ``HistoryTimeoutError`` over ``METER_HISTORY_TIMEOUT_S`` and
        ``HomeAssistantError`` for any other failure.
        """
        budget = METER_HISTORY_TIMEOUT_S

        def read() -> list[MeterReading]:
            try:
                payload = self._get(
                    _history_path(start),
                    {"filter_entity_id": entity_id, "end_time": end.isoformat()},
                    timeout=budget,
                )
            except httpx.TimeoutException:
                raise HistoryTimeoutError("meter history read timed out") from None
            except httpx.HTTPError:
                raise HomeAssistantError("meter history read failed") from None
            return _meter_readings(payload, start, entity_id)

        return _within_budget(read, budget)

    def _get(
        self, path: str, params: dict[str, str] | None = None, timeout: float | None = None
    ) -> Any:
        if not (path.startswith("/api/states/") or path.startswith("/api/history/period/")):
            raise HomeAssistantError(
                f"read-only client refused {path}; only GET /api/states/{{entity_id}} "
                "and GET /api/history/period/{{start}} are allowed"
            )
        response = self._http.get(
            path,
            params=params,
            timeout=httpx.USE_CLIENT_DEFAULT if timeout is None else timeout,
        )
        if response.status_code != 200:
            raise HomeAssistantError(
                f"Home Assistant returned HTTP {response.status_code} for GET {path}"
            )
        try:
            return response.json()
        except ValueError as exc:
            raise HomeAssistantError(f"Home Assistant returned non-JSON for GET {path}") from exc


class AutomationWriter:
    """Gated writes for Xalet Energy automations. See the module docstring.

    Every method refuses a foreign config id with ``HomeAssistantError`` before
    sending anything. A request that fails raises ``HomeAssistantWriteError``.
    """

    def __init__(
        self,
        base_url: str,
        token: str,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 15.0,
    ) -> None:
        self._http = _http_client(base_url, token, transport, timeout)

    @classmethod
    def from_env(
        cls,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 15.0,
    ) -> Self:
        """Build a writer with the same credentials as ``HomeAssistantClient.from_env``."""
        url, token = resolve_home_assistant_auth()
        return cls(url, token, transport, timeout)

    def close(self) -> None:
        self._http.close()

    def read_config(self, config_id: str) -> dict[str, Any] | None:
        """Return the stored automation config, or ``None`` when HA answers 404."""
        path = _config_path(config_id)
        response = self._request("GET", path)
        if response.status_code == 404:
            return None
        payload = _ok_json(response, "GET", path)
        if not isinstance(payload, dict):
            raise HomeAssistantWriteError(
                f"Home Assistant returned an unexpected body for GET {path}",
                status=response.status_code,
            )
        return payload

    def write_config(self, config_id: str, config: Mapping[str, object]) -> None:
        """Create or replace one automation config."""
        path = _config_path(config_id)
        _require_ok(self._request("POST", path, dict(config)), "POST", path)

    def delete_config(self, config_id: str) -> None:
        """Delete one automation config. An absent id raises with HA's status."""
        path = _config_path(config_id)
        _require_ok(self._request("DELETE", path), "DELETE", path)

    def find_automation(self, config_id: str) -> AutomationState | None:
        """Return the loaded automation whose ``attributes.id`` is ``config_id``.

        ``None`` when there is none, or when its state is neither ``on`` nor
        ``off``. Two entities with the id are an error. Every other state in the
        response is discarded.
        """
        _require_config_id(config_id)
        path = "/api/states"
        response = self._request("GET", path)
        payload = _ok_json(response, "GET", path)
        if not isinstance(payload, list):
            raise HomeAssistantWriteError(
                f"Home Assistant returned an unexpected body for GET {path}",
                status=response.status_code,
            )
        matches: list[tuple[str, object]] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            entity_id = item.get("entity_id")
            attributes = item.get("attributes")
            if (
                isinstance(entity_id, str)
                and _AUTOMATION_ENTITY.fullmatch(entity_id)
                and isinstance(attributes, dict)
                and attributes.get("id") == config_id
            ):
                matches.append((entity_id, item.get("state")))
        if len(matches) > 1:
            raise HomeAssistantWriteError(
                f"more than one automation has the id {config_id}",
                status=response.status_code,
            )
        if not matches or matches[0][1] not in ("on", "off"):
            return None
        entity_id, state = matches[0]
        return AutomationState(entity_id, state == "on")

    def turn_off(self, config_id: str) -> None:
        """Call ``automation.turn_off`` on the entity resolved from ``config_id``.

        Raises ``HomeAssistantError``, without writing, when none is found.
        """
        found = self.find_automation(config_id)
        if found is None:
            raise HomeAssistantError(f"no loaded automation has the id {config_id}")
        path = "/api/services/automation/turn_off"
        _require_ok(self._request("POST", path, {"entity_id": found.entity_id}), "POST", path)

    def _request(
        self, method: str, path: str, body: dict[str, object] | None = None
    ) -> httpx.Response:
        """Send one request, once."""
        try:
            return self._http.request(method, path, json=body)
        except httpx.HTTPError:
            raise HomeAssistantWriteError(
                f"no response from Home Assistant for {method} {path}", status=None
            ) from None


def _http_client(
    base_url: str,
    token: str,
    transport: httpx.BaseTransport | None,
    timeout: float,
) -> httpx.Client:
    cleaned_url = base_url.strip().rstrip("/")
    cleaned_token = token.strip()
    if not cleaned_url.startswith(("http://", "https://")):
        raise ValueError("base_url must start with http:// or https://")
    if not cleaned_token:
        raise ValueError("token is required")
    try:
        return httpx.Client(
            base_url=cleaned_url,
            headers={
                "Authorization": f"Bearer {cleaned_token}",
                "Accept": "application/json",
            },
            transport=transport,
            timeout=timeout,
            follow_redirects=False,
        )
    except httpx.InvalidURL:
        raise ValueError("base_url is not a valid URL") from None


def _require_config_id(config_id: str) -> None:
    if not _CONFIG_ID.fullmatch(config_id):
        raise HomeAssistantError(f"writer refused automation id {config_id!r}")


def _config_path(config_id: str) -> str:
    _require_config_id(config_id)
    return f"/api/config/automation/config/{config_id}"


def _require_ok(response: httpx.Response, method: str, path: str) -> None:
    if response.status_code != 200:
        raise HomeAssistantWriteError(
            f"Home Assistant returned HTTP {response.status_code} for {method} {path}",
            status=response.status_code,
        )


def _ok_json(response: httpx.Response, method: str, path: str) -> Any:
    _require_ok(response, method, path)
    try:
        return response.json()
    except ValueError:
        raise HomeAssistantWriteError(
            f"Home Assistant returned non-JSON for {method} {path}",
            status=response.status_code,
        ) from None


def _roles(entities: EntityMapping) -> list[tuple[str, str, str]]:
    """Configured ``(role, entity_id, kind)`` pairs. Kind is ``counter`` or ``level``."""
    found: tuple[tuple[str, str | None, str], ...] = (
        ("grid_import", entities.grid_import, "counter"),
        ("grid_export", entities.grid_export, "counter"),
        ("solar_production", entities.solar_production, "counter"),
        ("ev_charger", entities.ev_charger, "counter"),
        ("battery_soc", entities.battery_soc, "level"),
    )
    return [(role, entity_id, kind) for role, entity_id, kind in found if entity_id]


def _state_path(entity_id: str) -> str:
    return "/api/states/" + quote(entity_id, safe="._")


def _history_path(start: datetime) -> str:
    # HA documents the timestamp as one URL-encoded path segment.
    # 2021-01-01T00:00:00+00:00 -> 2021-01-01T00%3A00%3A00%2B00%3A00.
    return "/api/history/period/" + quote(start.isoformat(), safe="")


def next_hour(moment: datetime) -> datetime:
    """Return the next hourly instant.

    Naive values advance on the wall clock. Aware values advance in UTC so a
    daylight-saving fold keeps both repeated hours and a spring-forward day
    does not invent a nonexistent local hour.
    """
    if moment.tzinfo is None:
        return moment + timedelta(hours=1)
    return (moment.astimezone(UTC) + timedelta(hours=1)).astimezone(moment.tzinfo)


def hour_key(moment: datetime) -> datetime:
    """Stable key for one hourly instant. Aware values compare in UTC."""
    if moment.tzinfo is None:
        return moment
    return moment.astimezone(UTC)


def instant_before(left: datetime, right: datetime) -> bool:
    """Return whether ``left`` is strictly before ``right``.

    Aware values compare in UTC. Python treats the two local 02:00 folds as
    equal, so a wall-clock comparison would stop a window too early.
    """
    return hour_key(left) < hour_key(right)


def _hours_between(start: datetime, end: datetime) -> list[datetime]:
    if not instant_before(start, end):
        return []
    cursor = start.replace(minute=0, second=0, microsecond=0)
    hours: list[datetime] = []
    while instant_before(cursor, end):
        hours.append(cursor)
        cursor = next_hour(cursor)
    return hours


def _group_history(payload: object, start: datetime) -> dict[str, list[_Sample]]:
    if not isinstance(payload, list):
        raise HomeAssistantError("history response must be a list")
    grouped: dict[str, list[_Sample]] = {}
    for item in payload:
        states = item if isinstance(item, list) else [item]
        for state in states:
            if not isinstance(state, dict):
                raise HomeAssistantError("history state must be an object")
            entity_id = state.get("entity_id")
            if not isinstance(entity_id, str) or not entity_id:
                raise HomeAssistantError("history state is missing entity_id")
            grouped.setdefault(entity_id, []).append(_sample_from_state(state, start))
    return grouped


def _sample_from_state(state: dict[str, Any], start: datetime) -> _Sample:
    parsed = _state_timestamp(state, start)
    return _Sample(parsed, _parse_decimal(state.get("state")))


def _state_timestamp(state: dict[str, Any], start: datetime) -> datetime:
    raw_time = state.get("last_updated")
    if not isinstance(raw_time, str) or not raw_time.strip():
        raw_time = state.get("last_changed")
    if not isinstance(raw_time, str) or not raw_time.strip():
        raise HomeAssistantError("history state is missing last_updated")
    return _to_caller_zone(_parse_timestamp(raw_time), start)


def _within_budget(work: Callable[[], _T], seconds: float) -> _T:
    """Run ``work``, giving up after ``seconds`` of wall-clock time.

    ``httpx`` timeouts apply to each socket operation, so a server that keeps
    sending slowly would never trip them. An abandoned read finishes on its own
    daemon thread and its result is discarded.
    """
    future: Future[_T] = Future()

    def run() -> None:
        try:
            future.set_result(work())
        except BaseException as exc:
            future.set_exception(exc)

    threading.Thread(target=run, name="ha-history", daemon=True).start()
    if not wait([future], timeout=seconds).done:
        raise HistoryTimeoutError(f"history read exceeded {seconds:g} s")
    return future.result()


def _meter_readings(payload: object, start: datetime, entity_id: str) -> list[MeterReading]:
    if not isinstance(payload, list):
        raise HomeAssistantError("history response must be a list")
    readings: list[MeterReading] = []
    for item in payload:
        for row in item if isinstance(item, list) else [item]:
            if not isinstance(row, dict):
                raise HomeAssistantError("history state must be an object")
            if row.get("entity_id") == entity_id:
                readings.append(
                    MeterReading(
                        _state_timestamp(row, start),
                        _parse_decimal(row.get("state")),
                        _unit_of(row.get("attributes")),
                    )
                )
    return readings


def _climate_histories(
    payload: object, start: datetime, entity_ids: Sequence[str]
) -> dict[str, ClimateHistory]:
    if not isinstance(payload, list):
        raise HomeAssistantError("history response must be a list")
    rows: dict[str, list[tuple[datetime, SafeClimateSample]]] = {
        entity_id: [] for entity_id in entity_ids
    }
    for item in payload:
        for row in item if isinstance(item, list) else [item]:
            if not isinstance(row, dict):
                raise HomeAssistantError("history state must be an object")
            entity_id = row.get("entity_id")
            if not isinstance(entity_id, str) or not entity_id:
                raise HomeAssistantError("history state is missing entity_id")
            if entity_id in rows:
                sample = sanitize_climate_sample(row)
                rows[entity_id].append((_state_timestamp(row, start), sample))
    return {entity_id: _climate_history(found) for entity_id, found in rows.items()}


def _climate_history(rows: list[tuple[datetime, SafeClimateSample]]) -> ClimateHistory:
    """Order, cap, then collapse one entity's rows."""
    ordered = sorted(rows, key=lambda row: hour_key(row[0]))
    kept = ordered[-CLIMATE_HISTORY_ROW_CAP:]
    transitions: list[ClimateTransition] = []
    previous: SafeClimateSample | None = None
    for at, sample in kept:
        if sample != previous:
            transitions.append(
                ClimateTransition(at, sample.state, sample.hvac_action, sample.setpoint)
            )
            previous = sample
    truncated_before = kept[0][0] if len(kept) < len(ordered) else None
    return ClimateHistory(tuple(transitions), truncated_before)


def _group_price_history(payload: object, start: datetime) -> dict[str, list[_PriceSample]]:
    if not isinstance(payload, list):
        raise HomeAssistantError("history response must be a list")
    grouped: dict[str, list[_PriceSample]] = {}
    for item in payload:
        states = item if isinstance(item, list) else [item]
        for state in states:
            if not isinstance(state, dict):
                raise HomeAssistantError("history state must be an object")
            entity_id = state.get("entity_id")
            if not isinstance(entity_id, str) or not entity_id:
                raise HomeAssistantError("history state is missing entity_id")
            grouped.setdefault(entity_id, []).append(_price_sample_from_state(state, start))
    return grouped


def _price_sample_from_state(state: dict[str, Any], start: datetime) -> _PriceSample:
    return _PriceSample(
        _state_timestamp(state, start),
        _parse_decimal(state.get("state")),
        _unit_of(state.get("attributes")),
    )


def _hourly_prices(
    samples: list[_PriceSample],
    hours: Sequence[datetime],
) -> list[Decimal | None]:
    ordered = sorted(samples, key=lambda sample: hour_key(sample.at))
    fallback_unit = next((sample.unit for sample in ordered if sample.unit), None)
    return [_price_at(ordered, hour, fallback_unit) for hour in hours]


_PRICE_START_GRACE = timedelta(seconds=60)


def _normalized_price(sample: _PriceSample, fallback_unit: str | None) -> Decimal | None:
    if sample.value is None:
        return None
    unit = sample.unit if sample.unit is not None else fallback_unit
    return normalize_price(sample.value, unit)


def _price_at(
    samples: Sequence[_PriceSample],
    hour: datetime,
    fallback_unit: str | None,
) -> Decimal | None:
    """Time-weighted average price for ``[hour, next_hour)``, or ``None``."""
    if not samples:
        return None
    start = hour_key(hour)
    end = hour_key(next_hour(hour))
    times = [hour_key(sample.at) for sample in samples]
    index = bisect.bisect_right(times, start) - 1
    current = _normalized_price(samples[index], fallback_unit) if index >= 0 else None
    if index < 0:
        current = _grace_opening_price(samples, start, end, fallback_unit)
    cursor = start
    weighted = Decimal("0")
    missing = False
    for sample in samples:
        at = hour_key(sample.at)
        if at <= start or at >= end:
            continue
        elapsed = Decimal(str((at - cursor).total_seconds()))
        if elapsed > 0:
            if current is None:
                missing = True
            else:
                weighted += current * elapsed
        current = _normalized_price(sample, fallback_unit)
        cursor = at
    elapsed = Decimal(str((end - cursor).total_seconds()))
    if elapsed > 0:
        if current is None:
            missing = True
        else:
            weighted += current * elapsed
    duration = Decimal(str((end - start).total_seconds()))
    if missing or duration <= 0:
        return None
    return weighted / duration


def _grace_opening_price(
    samples: Sequence[_PriceSample],
    start: datetime,
    end: datetime,
    fallback_unit: str | None,
) -> Decimal | None:
    """First usable price shortly after the hour, when nothing was in effect yet."""
    grace_end = start + _PRICE_START_GRACE
    for sample in samples:
        at = hour_key(sample.at)
        if at <= start:
            continue
        if at > grace_end or at >= end:
            return None
        return _normalized_price(sample, fallback_unit)
    return None


def _parse_timestamp(value: str) -> datetime:
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError as exc:
        raise HomeAssistantError(f"could not parse Home Assistant timestamp {value!r}") from exc


def _to_caller_zone(moment: datetime, start: datetime) -> datetime:
    """Move ``moment`` onto the clock used to bucket hours.

    See the module docstring. Aware ``start`` converts into ``start.tzinfo``.
    Naive ``start`` keeps the wall-clock components and drops any offset.
    """
    if start.tzinfo is None:
        return moment.replace(tzinfo=None)
    if moment.tzinfo is None:
        return moment.replace(tzinfo=start.tzinfo)
    return moment.astimezone(start.tzinfo)


def _parse_decimal(raw: object) -> Decimal | None:
    """Parse a Home Assistant state. Unusable states are ``None``, never zero."""
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip()
        if text.lower() in _NON_NUMERIC:
            return None
    elif isinstance(raw, (int, float)):
        if isinstance(raw, float) and not math.isfinite(raw):
            return None
        text = str(raw)
    else:
        return None
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    return value


def _series_values(
    kind: str,
    samples: list[_Sample],
    hours: Sequence[datetime],
) -> list[float | None]:
    ordered = sorted(samples, key=lambda sample: hour_key(sample.at))
    if kind == "level":
        return [_level_at(ordered, hour) for hour in hours]
    return [_counter_delta(ordered, hour) for hour in hours]


def _counter_delta(samples: Sequence[_Sample], hour: datetime) -> float | None:
    """Non-negative kWh gained during ``[hour, hour + 1h]``.

    The closing reading is the last sample at or before the end of the hour,
    and the opening reading is the last sample at or before the start. A
    silent hour whose state is still numeric is a real ``0``, because the
    meter did not move. ``None`` means the hour had no usable numeric step.

    Steps are summed in order. A downward step is a counter reset and is
    skipped, so the hour is never negative. A non-numeric sample breaks the
    chain: energy across ``unavailable`` or ``unknown`` is unknown, not zero.
    """
    if not samples:
        return None
    times = [hour_key(sample.at) for sample in samples]
    hour_end = hour_key(next_hour(hour))
    close_index = bisect.bisect_right(times, hour_end) - 1
    if close_index < 0:
        return None
    open_index = bisect.bisect_right(times, hour_key(hour)) - 1
    if open_index < 0:
        first_inside = bisect.bisect_right(times, hour_key(hour))
        return sum_counter_steps(samples[first_inside : close_index + 1])
    if open_index == close_index:
        if samples[open_index].value is None:
            return None
        return 0.0
    return sum_counter_steps(samples[open_index : close_index + 1])


def sum_counter_steps(chain: Sequence[_Sample | MeterReading]) -> float | None:
    """Sum the upward steps of a cumulative meter. Resets are skipped.

    A missing value breaks the chain. ``None`` means there was no usable step.
    """
    total = Decimal("0")
    saw_step = False
    previous: Decimal | None = None
    for sample in chain:
        if sample.value is None:
            previous = None
            continue
        if previous is None:
            previous = sample.value
            continue
        step = sample.value - previous
        previous = sample.value
        if step < 0:
            if step >= -_STEP_NOISE:
                step = Decimal("0")
            else:
                continue
        total += step
        saw_step = True
    if not saw_step:
        return None
    return _as_energy(total)


def _level_at(samples: Sequence[_Sample], hour: datetime) -> float | None:
    """Percent in effect at the end of the hour, or ``None`` outside ``0..100``."""
    if not samples:
        return None
    times = [hour_key(sample.at) for sample in samples]
    index = bisect.bisect_right(times, hour_key(next_hour(hour))) - 1
    if index < 0:
        return None
    value = samples[index].value
    if value is None or value < 0 or value > 100:
        return None
    return _as_energy(value)


def _points_for(
    hours: Sequence[datetime],
    series: dict[str, list[float | None]],
) -> list[HourlyEnergyPoint]:
    points: list[HourlyEnergyPoint] = []
    for index, hour in enumerate(hours):
        fields: dict[str, float | None] = {}
        for role, values in series.items():
            fields[_POINT_FIELD[role]] = values[index]
        points.append(HourlyEnergyPoint(timestamp=hour, **fields))
    return points


def _status_from_payload(entity_id: str, payload: dict[str, Any]) -> EntityStatus:
    raw_state = payload.get("state")
    state = raw_state if isinstance(raw_state, str) else ""
    reported_id = payload.get("entity_id")
    if isinstance(reported_id, str) and reported_id.strip():
        entity_id = reported_id
    return EntityStatus(
        entity_id=entity_id,
        state=state,
        available=state.strip().lower() not in _UNAVAILABLE,
        last_updated=_optional_timestamp(payload.get("last_updated")),
        unit=_unit_of(payload.get("attributes")),
    )


def _optional_timestamp(raw: object) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    return _parse_timestamp(raw)


def _unit_of(attributes: object) -> str | None:
    if not isinstance(attributes, dict):
        return None
    raw = attributes.get("unit_of_measurement")
    if not isinstance(raw, str) or not raw.strip():
        return None
    return raw.strip()


def _as_energy(value: Decimal) -> float:
    return float(value.quantize(_ENERGY, rounding=ROUND_HALF_UP))
