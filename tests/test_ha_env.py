"""Supervisor token auto-configuration and secret redaction."""

from __future__ import annotations

import httpx
import pytest
from tests.test_discovery import FULL_PREFS, FakeSocket

from energy_advisor.discovery import discover_from_env, websocket_url
from energy_advisor.ha_client import HomeAssistantClient
from energy_advisor.ha_env import resolve_home_assistant_auth


def _clear_ha_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HA_URL", "HA_TOKEN", "SUPERVISOR_TOKEN"):
        monkeypatch.delenv(name, raising=False)


def test_supervisor_token_is_used_when_ha_url_and_token_are_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_ha_env(monkeypatch)
    monkeypatch.setenv("SUPERVISOR_TOKEN", "supervisor-secret")
    assert resolve_home_assistant_auth() == ("http://supervisor/core", "supervisor-secret")


def test_explicit_ha_url_and_token_win_over_supervisor_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_ha_env(monkeypatch)
    monkeypatch.setenv("HA_URL", "http://ha.local:8123")
    monkeypatch.setenv("HA_TOKEN", "long-lived-token")
    monkeypatch.setenv("SUPERVISOR_TOKEN", "supervisor-secret")
    assert resolve_home_assistant_auth() == ("http://ha.local:8123", "long-lived-token")


def test_from_env_uses_supervisor_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_ha_env(monkeypatch)
    monkeypatch.setenv("SUPERVISOR_TOKEN", "supervisor-secret")
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        assert request.method == "GET"
        return httpx.Response(
            200,
            json={
                "entity_id": "sensor.grid_import_kwh",
                "state": "1",
                "last_updated": "2026-06-15T12:00:00+00:00",
                "attributes": {"unit_of_measurement": "kWh"},
            },
        )

    from energy_advisor.config import EntityMapping

    with HomeAssistantClient.from_env(httpx.MockTransport(handler)) as client:
        client.fetch_entity_statuses(EntityMapping(grid_import="sensor.grid_import_kwh"))

    assert seen[0].url.host == "supervisor"
    assert seen[0].url.path == "/core/api/states/sensor.grid_import_kwh"
    assert seen[0].headers["Authorization"] == "Bearer supervisor-secret"
    assert all("/api/services" not in str(request.url) for request in seen)


def test_discover_from_env_uses_supervisor_websocket(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_ha_env(monkeypatch)
    monkeypatch.setenv("SUPERVISOR_TOKEN", "supervisor-secret")
    socket = FakeSocket(
        [
            {"type": "auth_required", "ha_version": "2026.12.0"},
            {"type": "auth_ok", "ha_version": "2026.12.0"},
            {"id": 1, "type": "result", "success": True, "result": FULL_PREFS},
        ]
    )
    seen: list[str] = []

    def factory(url: str) -> FakeSocket:
        seen.append(url)
        return socket

    result = discover_from_env(socket_factory=factory, states_fetcher=lambda: [])
    assert seen == ["ws://supervisor/core/websocket"]
    assert socket.sent[0] == {"type": "auth", "access_token": "supervisor-secret"}
    assert socket.sent[1] == {"id": 1, "type": "energy/get_prefs"}
    assert result.config is not None
    assert "supervisor-secret" not in result.yaml_text


def test_supervisor_websocket_url() -> None:
    assert websocket_url("http://supervisor/core") == "ws://supervisor/core/websocket"
    assert websocket_url("http://supervisor/core/") == "ws://supervisor/core/websocket"
    assert websocket_url("http://ha.local:8123") == "ws://ha.local:8123/api/websocket"


def test_partial_standalone_env_does_not_fall_back_to_supervisor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_ha_env(monkeypatch)
    monkeypatch.setenv("HA_URL", "http://ha.local:8123")
    monkeypatch.setenv("SUPERVISOR_TOKEN", "supervisor-secret")
    with pytest.raises(ValueError, match="HA_TOKEN"):
        resolve_home_assistant_auth()
