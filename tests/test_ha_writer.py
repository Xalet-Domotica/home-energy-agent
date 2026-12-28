"""Offline tests for the gated Home Assistant writer."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from energy_advisor.gateway.digest import config_ids
from energy_advisor.ha_client import (
    AutomationState,
    AutomationWriter,
    HomeAssistantClient,
    HomeAssistantError,
    HomeAssistantWriteError,
)

_ID = "xalet_energy_0123456789abcdef_1"
_OTHER_ID = "xalet_energy_0123456789abcdef_2"
_TOKEN = "secret-token-value"
_CONFIG_PATH = f"/api/config/automation/config/{_ID}"

_Handler = Callable[[httpx.Request], httpx.Response]
_Call = Callable[[AutomationWriter], object]

_CALLS: dict[str, _Call] = {
    "read_config": lambda writer: writer.read_config(_ID),
    "write_config": lambda writer: writer.write_config(_ID, {"alias": "a"}),
    "delete_config": lambda writer: writer.delete_config(_ID),
    "find_automation": lambda writer: writer.find_automation(_ID),
    "turn_off": lambda writer: writer.turn_off(_ID),
}


def _writer(handler: _Handler) -> AutomationWriter:
    return AutomationWriter("http://ha.local:8123", _TOKEN, httpx.MockTransport(handler))


def _state(
    entity_id: str, state: str = "on", config_id: str = _ID, alias: str = "Night setback"
) -> dict[str, Any]:
    return {
        "entity_id": entity_id,
        "state": state,
        "attributes": {"id": config_id, "friendly_name": alias},
    }


def _states(*items: object) -> _Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        assert (request.method, request.url.path) == ("GET", "/api/states")
        return httpx.Response(200, json=list(items))

    return handler


@pytest.mark.parametrize(
    "config_id",
    [
        "",
        "my_own_automation",
        "xalet_energy_0123456789abcdef_0",
        "xalet_energy_0123456789abcdef_10",
        "xalet_energy_0123456789ABCDEF_1",
        "xalet_energy_0123456789abcde_1",
        f"{_ID}\n",
        f"{_ID}/../other",
        f"x{_ID}",
    ],
)
def test_writer_refuses_foreign_ids(config_id: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(request.url)

    writer = _writer(handler)
    calls: tuple[Callable[[], object], ...] = (
        lambda: writer.read_config(config_id),
        lambda: writer.write_config(config_id, {}),
        lambda: writer.delete_config(config_id),
        lambda: writer.find_automation(config_id),
        lambda: writer.turn_off(config_id),
    )
    for call in calls:
        with pytest.raises(HomeAssistantError, match="refused"):
            call()


@pytest.mark.parametrize("status", [200, 401, 403, 404, 500])
def test_write_status_mapping(status: int) -> None:
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        return httpx.Response(status, json={"alias": "a"})

    writer = _writer(handler)
    for name, method in (("write_config", "POST"), ("delete_config", "DELETE")):
        seen.clear()
        if status == 200:
            _CALLS[name](writer)
        else:
            with pytest.raises(HomeAssistantWriteError) as caught:
                _CALLS[name](writer)
            assert caught.value.status == status
        assert seen == [(method, _CONFIG_PATH)]

    if status == 200:
        assert writer.read_config(_ID) == {"alias": "a"}
    elif status == 404:
        assert writer.read_config(_ID) is None
    else:
        with pytest.raises(HomeAssistantWriteError) as caught:
            writer.read_config(_ID)
        assert caught.value.status == status


def test_write_config_sends_the_given_config() -> None:
    bodies: list[object] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {_TOKEN}"
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"result": "ok"})

    config = {"alias": "Night", "triggers": [{"trigger": "time", "at": "23:00:00"}]}
    _writer(handler).write_config(_ID, config)
    assert bodies == [config]


@pytest.mark.parametrize("error", [httpx.ReadTimeout, httpx.ConnectError])
@pytest.mark.parametrize("name", list(_CALLS))
def test_timeout_has_unknown_outcome(name: str, error: type[httpx.TransportError]) -> None:
    attempts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request.method)
        raise error(f"boom {_TOKEN}", request=request)

    with pytest.raises(HomeAssistantWriteError) as caught:
        _CALLS[name](_writer(handler))
    assert caught.value.status is None
    assert _TOKEN not in str(caught.value)
    assert len(attempts) == 1


def test_redirects_are_not_followed() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(307, headers={"Location": "http://elsewhere.local/x"})

    with pytest.raises(HomeAssistantWriteError) as caught:
        _writer(handler).write_config(_ID, {})
    assert caught.value.status == 307
    assert seen == [_CONFIG_PATH]


def test_find_automation_matches_attribute_id_not_alias() -> None:
    handler = _states(
        _state(f"automation.{_ID}", config_id="someone_else", alias=_ID),
        _state("sensor.decoy", config_id=_ID),
        "not an object",
        {"entity_id": "automation.no_attributes", "state": "on"},
        _state("automation.renamed_by_user", state="off", alias="Anything"),
    )
    assert _writer(handler).find_automation(_ID) == AutomationState(
        "automation.renamed_by_user", False
    )
    assert _writer(handler).find_automation(_OTHER_ID) is None


@pytest.mark.parametrize("state", ["unavailable", "unknown", ""])
def test_unavailable_automation_is_not_found(state: str) -> None:
    writer = _writer(_states(_state("automation.night", state=state)))
    assert writer.find_automation(_ID) is None


def test_two_automations_with_one_id_is_an_error() -> None:
    writer = _writer(_states(_state("automation.one"), _state("automation.two", "unavailable")))
    with pytest.raises(HomeAssistantWriteError, match="more than one"):
        writer.find_automation(_ID)


def test_turn_off_targets_only_the_resolved_entity() -> None:
    writes: list[tuple[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(
                200,
                json=[
                    _state("automation.mine"),
                    _state("automation.theirs", config_id="someone_else"),
                    _state("automation.sibling", config_id=_OTHER_ID),
                ],
            )
        writes.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json=[])

    _writer(handler).turn_off(_ID)
    assert writes == [("/api/services/automation/turn_off", {"entity_id": "automation.mine"})]


def test_turn_off_writes_nothing_when_not_found() -> None:
    with pytest.raises(HomeAssistantError, match="no loaded automation"):
        _writer(_states()).turn_off(_ID)


def test_read_client_has_no_write_methods() -> None:
    for name in ("write_config", "delete_config", "turn_off", "find_automation", "read_config"):
        assert not hasattr(HomeAssistantClient, name)
    assert not issubclass(HomeAssistantClient, AutomationWriter)
    assert not issubclass(AutomationWriter, HomeAssistantClient)


_JSON_CALLS = ("read_config", "find_automation", "turn_off")


@pytest.mark.parametrize(
    ("name", "status"),
    [(name, 500) for name in _CALLS] + [(name, 200) for name in _JSON_CALLS],
)
def test_write_errors_hide_body_and_token(name: str, status: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text=f"private-body {_TOKEN}")

    with pytest.raises(HomeAssistantWriteError) as caught:
        _CALLS[name](_writer(handler))
    assert caught.value.status == status
    assert caught.value.__cause__ is None
    for secret in ("private-body", _TOKEN):
        assert secret not in str(caught.value)
        assert secret not in repr(caught.value)


def test_from_env_uses_the_environment_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HA_URL", raising=False)
    monkeypatch.delenv("HA_TOKEN", raising=False)
    monkeypatch.setenv("SUPERVISOR_TOKEN", "supervisor")
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers["Authorization"]))
        return httpx.Response(404)

    writer = AutomationWriter.from_env(httpx.MockTransport(handler))
    assert writer.read_config(_ID) is None
    writer.close()
    assert seen == [(f"http://supervisor/core{_CONFIG_PATH}", "Bearer supervisor")]


@pytest.mark.parametrize("url", ["http://[::1", "http://ha.local:port"])
def test_invalid_url_is_a_value_error(url: str) -> None:
    with pytest.raises(ValueError, match="not a valid URL"):
        AutomationWriter(url, _TOKEN)


@pytest.mark.parametrize("proposal_id", ["", "inventory:climate_night_setback:climate.a", "ñ/..\n"])
def test_writer_accepts_every_planned_config_id(proposal_id: str) -> None:
    writer = _writer(lambda request: httpx.Response(404))

    for config_id in config_ids(proposal_id):
        assert writer.read_config(config_id) is None
