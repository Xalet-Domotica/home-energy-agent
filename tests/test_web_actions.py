"""Offline tests for the approve, reject, disable and remove routes."""

from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from energy_advisor.config import load_config
from energy_advisor.demo_data import (
    DemoDataSource,
    demo_home_inventory,
    demo_related_automations,
)
from energy_advisor.discovery import DiscoveryResult
from energy_advisor.events import EventStore, EventType
from energy_advisor.gateway.digest import config_ids
from energy_advisor.gateway.executor import ActionGateway
from energy_advisor.inventory.models import HomeInventory
from energy_advisor.web.app import ServeSettings, create_app
from test_gateway_executor import FakeHome

_EXAMPLE = Path(__file__).resolve().parents[1] / "config.example.yaml"
_ACTIONS = ("approve", "reject", "disable", "remove")


@pytest.fixture
def home(monkeypatch: pytest.MonkeyPatch) -> FakeHome:
    for name in ("HA_URL", "HA_TOKEN", "SUPERVISOR_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    result = FakeHome()
    monkeypatch.setattr(
        "energy_advisor.web.app.ActionGateway",
        partial(ActionGateway, writer_factory=result.writer, confirm_timeout=0),
    )
    return result


def _settings(tmp_path: Path, **overrides: Any) -> ServeSettings:
    values: dict[str, Any] = {
        "config_path": _EXAMPLE,
        "no_llm": True,
        "timezone": "Europe/Madrid",
        "days": 1,
        "source_factory": DemoDataSource,
        "inventory_factory": demo_home_inventory,
        "related_factory": demo_related_automations,
        "allow_automation_apply": True,
        "events_db": tmp_path / "events.db",
    }
    return ServeSettings(**(values | overrides))


def _client(app: FastAPI) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))


def _analyze(client: TestClient, **body: object) -> dict[str, Any]:
    """The first automation proposal of a new analysis."""
    response = client.post("/api/analyze", json=body)
    assert response.status_code == 200
    return next(item for item in response.json()["proposals"] if item["kind"] == "automation")


def _url(proposal_id: str, action: str) -> str:
    return f"/api/proposals/{quote(proposal_id, safe='')}/{action}"


def _body(card: dict[str, Any], action: str, **changes: object) -> dict[str, object]:
    body: dict[str, object] = {"expected_version": card["approval"]["version"]}
    if action == "approve":
        body["digest"] = card["approval"]["digest"]
    return body | changes


def _post(
    client: TestClient, card: dict[str, Any], action: str, **changes: object
) -> httpx.Response:
    return client.post(_url(card["id"], action), json=_body(card, action, **changes))


def _outcome(response: httpx.Response) -> tuple[int, str]:
    return response.status_code, response.json()["code"]


def _types(tmp_path: Path, proposal_id: str) -> list[str]:
    return [item.type for item in EventStore(tmp_path / "events.db").events(proposal_id)]


def _break_chain(path: Path) -> None:
    connection = sqlite3.connect(path)
    with connection:
        connection.execute("DROP TRIGGER events_no_update")
        connection.execute("UPDATE events SET payload_hash = 'edited' WHERE seq = 1")
        connection.execute(
            "CREATE TRIGGER events_no_update BEFORE UPDATE ON events"
            " BEGIN SELECT RAISE(ABORT, 'events are append-only'); END"
        )
    connection.close()


def test_approve_disable_remove_round_trip(tmp_path: Path, home: FakeHome) -> None:
    client = _client(create_app(_settings(tmp_path)))
    card = _analyze(client)

    approved = _post(client, card, "approve")
    assert approved.status_code == 200
    assert approved.json() == {"state": "applied", "version": 3, "code": "applied", "enabled": True}
    assert home.configs

    disabled = _post(client, card, "disable", expected_version=3)
    assert (disabled.status_code, disabled.json()["state"]) == (200, "disabled")
    removed = _post(client, card, "remove", expected_version=4)
    assert (removed.status_code, removed.json()["state"]) == (200, "removed")
    assert not home.configs


def test_approve_a_history_backed_setback_with_heating_off_now(
    tmp_path: Path, home: FakeHome
) -> None:
    def inventory() -> HomeInventory:
        return HomeInventory(
            tuple(
                replace(item, state="off", hvac_action="off")
                if item.domain == "climate"
                else item
                for item in demo_home_inventory().entities
            )
        )

    settings = _settings(tmp_path, inventory_factory=inventory, climate_factory=inventory)
    client = _client(create_app(settings))
    response = client.post("/api/analyze", json={})
    card = next(
        item
        for item in response.json()["proposals"]
        if item["id"] == "inventory:climate_night_setback:climate.living_room"
    )
    assert card["evidence"]["heating_nights"] == 6  # only history knows this

    approved = _post(client, card, "approve")

    assert (approved.status_code, approved.json()["state"]) == (200, "applied")
    assert home.configs


def test_reject_logs_and_writes_nothing(tmp_path: Path, home: FakeHome) -> None:
    client = _client(create_app(_settings(tmp_path, allow_automation_apply=False)))
    card = _analyze(client)

    rejected = _post(client, card, "reject")
    assert (rejected.status_code, rejected.json()["state"]) == (200, "rejected")
    assert _outcome(_post(client, card, "reject")) == (409, "state_not_allowed")
    assert home.requests == []


def test_routes_require_json_post(tmp_path: Path, home: FakeHome) -> None:
    client = _client(create_app(_settings(tmp_path)))
    card = _analyze(client)

    for action in _ACTIONS:
        url = _url(card["id"], action)
        for method in ("GET", "PUT", "DELETE"):
            assert client.request(method, url).status_code == 405
        for headers in ({}, {"content-type": "text/plain"}):
            refused = client.post(url, content=b'{"expected_version": 1}', headers=headers)
            assert _outcome(refused) == (415, "json_required")
        for bad in (
            {},
            _body(card, action, spec={}),
            _body(card, action, expected_version="1"),
        ):
            assert _outcome(client.post(url, json=bad)) == (422, "invalid_request")
        broken = client.post(url, content=b"{", headers={"content-type": "application/json"})
        assert _outcome(broken) == (422, "invalid_request")
    assert home.requests == []
    assert _types(tmp_path, card["id"]) == ["proposal_created"]


def test_demo_rejects_all_actions(home: FakeHome) -> None:
    client = _client(
        create_app(ServeSettings(demo=True, no_llm=True, allow_automation_apply=True))
    )
    card = _analyze(client)
    for action in _ACTIONS:
        response = client.post(
            _url(card["id"], action),
            json={"expected_version": 1} | ({"digest": "x"} if action == "approve" else {}),
        )
        assert _outcome(response) == (403, "demo_mode")
    assert home.requests == []


def test_approve_requires_the_flag(tmp_path: Path, home: FakeHome) -> None:
    client = _client(create_app(_settings(tmp_path, allow_automation_apply=False)))
    card = _analyze(client)
    assert _outcome(_post(client, card, "approve", digest="x")) == (403, "apply_disabled")
    assert home.requests == []


def test_approve_rescans_in_auto_discover_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, home: FakeHome
) -> None:
    result = DiscoveryResult(config=load_config(_EXAMPLE), inventory=demo_home_inventory())
    monkeypatch.setattr("energy_advisor.web.app.discover_from_env", lambda: result)
    scans: list[HomeInventory] = []

    def scan() -> HomeInventory:
        scans.append(demo_home_inventory())
        return scans[-1]

    monkeypatch.setattr("energy_advisor.web.app.scan_home_inventory_from_env", scan)
    settings = _settings(tmp_path, config_path=None, auto_discover=True, inventory_factory=None)
    client = _client(create_app(settings))

    card = _analyze(client)
    assert not scans
    assert _post(client, card, "approve").status_code == 200
    assert len(scans) == 1


def test_approve_blocks_when_device_became_unavailable(tmp_path: Path, home: FakeHome) -> None:
    gone: set[str] = set()

    def inventory() -> HomeInventory:
        return HomeInventory(
            tuple(
                replace(item, state="unavailable") if item.entity_id in gone else item
                for item in demo_home_inventory().entities
            )
        )

    client = _client(create_app(_settings(tmp_path, inventory_factory=inventory)))
    card = _analyze(client)
    gone.update(card["affected_entities"])

    assert _outcome(_post(client, card, "approve")) == (409, "constraints_blocked")
    assert home.requests == []


def test_unverified_related_read_blocks(tmp_path: Path, home: FakeHome) -> None:
    broken: list[bool] = []

    def related(ids: Any) -> Any:
        if broken:
            raise OSError("no answer")
        return demo_related_automations(ids)

    client = _client(create_app(_settings(tmp_path, related_factory=related)))
    card = _analyze(client)
    broken.append(True)

    assert _outcome(_post(client, card, "approve")) == (409, "constraints_unverified")
    assert home.requests == []


def test_language_change_makes_digest_stale(tmp_path: Path, home: FakeHome) -> None:
    client = _client(create_app(_settings(tmp_path)))
    english = _analyze(client, language="en")
    spanish = _analyze(client, language="es")
    assert english["approval"]["digest"] != spanish["approval"]["digest"]

    assert _outcome(_post(client, english, "approve")) == (409, "digest_mismatch")
    assert home.requests == []


def test_restart_requires_new_analysis_but_allows_remove(tmp_path: Path, home: FakeHome) -> None:
    first = _client(create_app(_settings(tmp_path)))
    card = _analyze(first)
    assert _post(first, card, "approve").status_code == 200

    client = _client(create_app(_settings(tmp_path)))
    for action in ("approve", "reject"):
        refused = _post(client, card, action)
        assert _outcome(refused) == (409, "analysis_required")
        assert refused.json()["error"] == "run the analysis again"
    removed = _post(client, card, "remove", expected_version=3)
    assert (removed.status_code, removed.json()["state"]) == (200, "removed")
    assert not home.configs


def test_encoded_proposal_id_routes(tmp_path: Path, home: FakeHome) -> None:
    client = _client(create_app(_settings(tmp_path)))
    card = _analyze(client)
    assert ":" in card["id"]

    response = client.post(
        _url(card["id"], "approve"),
        json=_body(card, "approve"),
        headers={"X-Ingress-Path": "/api/hassio_ingress/abc"},
    )
    assert response.status_code == 200
    assert _types(tmp_path, card["id"])[-1] == "automation_applied"


def test_unknown_ids_are_not_found(tmp_path: Path, home: FakeHome) -> None:
    client = _client(create_app(_settings(tmp_path)))
    response = client.post("/api/analyze", json={})
    manual = next(item for item in response.json()["proposals"] if item["kind"] == "manual")

    for proposal_id, action in (
        (manual["id"], "approve"),
        (manual["id"], "reject"),
        ("nope", "disable"),
        ("nope", "remove"),
    ):
        body = {"expected_version": 0} | ({"digest": "x"} if action == "approve" else {})
        assert _outcome(client.post(_url(proposal_id, action), json=body)) == (
            404,
            "unknown_proposal",
        )
    assert home.requests == []


def test_concurrent_approve_requests_apply_once(tmp_path: Path, home: FakeHome) -> None:
    app = create_app(_settings(tmp_path))
    card = _analyze(_client(app))

    async def run() -> list[httpx.Response]:
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            return await asyncio.gather(
                *(
                    client.post(_url(card["id"], "approve"), json=_body(card, "approve"))
                    for _ in range(2)
                )
            )

    responses = asyncio.run(run())

    assert sorted(response.status_code for response in responses) == [200, 409]
    assert sorted(home.posts()) == sorted(config_ids(card["id"]))


def test_ha_failure_offers_copy_yaml(tmp_path: Path, home: FakeHome) -> None:
    client = _client(create_app(_settings(tmp_path)))
    card = _analyze(client)

    home.absent_delete_status = 500  # rollback would not work, so nothing is started
    refused = _post(client, card, "approve")
    assert _outcome(refused) == (502, "rollback_unavailable")
    assert refused.json()["copy_yaml"] is True

    home.absent_delete_status = 400
    home.loads = False
    failed = _post(client, card, "approve")
    assert _outcome(failed) == (502, "apply_failed")
    assert failed.json()["copy_yaml"] is True
    assert failed.json()["state"] == "failed"


@pytest.mark.parametrize("code", ["rollback_failed", "loaded_disabled"])
def test_other_failed_applies_are_502(tmp_path: Path, home: FakeHome, code: str) -> None:
    client = _client(create_app(_settings(tmp_path)))
    card = _analyze(client)
    if code == "rollback_failed":
        home.loads = False
        home.delete_status = 500
    else:
        home.state = "off"
    if code == "loaded_disabled":
        assert len(config_ids(card["id"])) > 1 and card["yaml"].count("alias:") > 1

    failed = _post(client, card, "approve")

    assert _outcome(failed) == (502, code)
    assert failed.json()["copy_yaml"] is True


def test_existing_automation_is_reported_and_can_be_removed(
    tmp_path: Path, home: FakeHome
) -> None:
    client = _client(create_app(_settings(tmp_path)))
    card = _analyze(client)
    home.configs[config_ids(card["id"])[0]] = {"alias": "orphan"}

    refused = _post(client, card, "approve")
    assert _outcome(refused) == (409, "automation_exists")
    assert "copy_yaml" not in refused.json()

    # Remove is not among the card's actions, and is accepted all the same.
    assert "remove" not in card["approval"]["actions"]
    assert _post(client, card, "remove").status_code == 200
    assert not home.configs


def test_disable_without_a_loaded_automation_offers_remove(
    tmp_path: Path, home: FakeHome
) -> None:
    client = _client(create_app(_settings(tmp_path)))
    card = _analyze(client)
    assert _post(client, card, "approve").status_code == 200
    home.configs.clear()
    home.loaded.clear()

    refused = _post(client, card, "disable", expected_version=3)
    assert _outcome(refused) == (409, "automation_not_found")


def test_broken_chain_keeps_disable_and_remove(tmp_path: Path, home: FakeHome) -> None:
    first = _client(create_app(_settings(tmp_path)))
    card = _analyze(first)
    assert _post(first, card, "approve").status_code == 200
    _break_chain(tmp_path / "events.db")
    rows = len(EventStore(tmp_path / "events.db").events())

    client = _client(create_app(_settings(tmp_path)))
    payload = client.post("/api/analyze", json={}).json()
    assert payload["events"] == {"status": "chain_broken", "appended": 0}
    assert all(item["approval"] is None for item in payload["proposals"])
    assert len(EventStore(tmp_path / "events.db").events()) == rows
    for action in ("approve", "reject"):
        assert _outcome(_post(client, card, action)) == (503, "log_broken")

    assert _post(client, card, "disable", expected_version=3).status_code == 200
    assert _post(client, card, "remove", expected_version=4).status_code == 200
    assert not home.configs


def test_chain_broken_while_running_blocks_approve(tmp_path: Path, home: FakeHome) -> None:
    client = _client(create_app(_settings(tmp_path)))
    card = _analyze(client)
    _break_chain(tmp_path / "events.db")

    for action in ("approve", "reject"):
        assert _outcome(_post(client, card, action)) == (503, "log_broken")
    assert home.requests == []


def test_no_event_log_is_503(tmp_path: Path, home: FakeHome) -> None:
    client = _client(create_app(_settings(tmp_path, events_db=None)))
    card = _analyze(client)
    for action in _ACTIONS:
        body = {"expected_version": 1} | ({"digest": "x"} if action == "approve" else {})
        response = client.post(_url(card["id"], action), json=body)
        assert _outcome(response) == (503, "log_unavailable")
    assert home.requests == []


def test_unlogged_apply_is_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, home: FakeHome
) -> None:
    client = _client(create_app(_settings(tmp_path)))
    card = _analyze(client)
    monkeypatch.setattr(ActionGateway, "_log_outcome", lambda *_args: None)

    response = _post(client, card, "approve")

    assert _outcome(response) == (503, "outcome_not_logged")
    assert response.json()["state"] == "interrupted"


_HISTORY = "/api/proposals/history"


def _log(tmp_path: Path, proposal_id: str, *types: EventType) -> None:
    store = EventStore(tmp_path / "events.db")
    for type_ in types:
        store.append(
            proposal_id=proposal_id,
            type=type_,
            payload_hash="a" * 64,
            expected_version=len(store.events(proposal_id)),
        )


def test_history_lists_managed_after_restart(tmp_path: Path, home: FakeHome) -> None:
    first = _client(create_app(_settings(tmp_path)))
    card = _analyze(first)
    assert _post(first, card, "approve").status_code == 200

    client = _client(create_app(_settings(tmp_path)))
    history = client.get(_HISTORY).json()

    assert history["status"] == "ok"
    [entry] = history["managed"]
    assert entry == {
        "proposal_id": card["id"],
        "state": "applied",
        "version": 3,
        "actions": ["disable", "remove"],
        "hash": card["approval"]["digest"][:12],
    }
    newest = history["events"][0]
    assert set(newest) == {"time", "type", "proposal_id", "hash"}
    assert newest["type"] == "automation_applied"
    assert newest["hash"] == card["approval"]["digest"][:12]

    # No card and no analysis: the history alone is enough to remove it.
    removed = client.post(
        _url(entry["proposal_id"], "remove"), json={"expected_version": entry["version"]}
    )
    assert removed.status_code == 200
    assert not home.configs
    assert client.get(_HISTORY).json()["managed"] == []


def test_history_lists_only_managed_states(tmp_path: Path, home: FakeHome) -> None:
    approved: EventType = "proposal_approved"
    _log(tmp_path, "pending", "proposal_created")
    _log(tmp_path, "rejected", "proposal_rejected")
    _log(tmp_path, "failed", approved, "automation_apply_failed")
    _log(tmp_path, "removed", approved, "automation_applied", "automation_removed")
    _log(tmp_path, "applied", approved, "automation_applied")
    _log(tmp_path, "disabled", approved, "automation_applied", "automation_disabled")
    _log(tmp_path, "interrupted", approved, "proposal_created")
    _log(tmp_path, "cleanup_needed", approved, "automation_rollback_failed")

    managed = _client(create_app(_settings(tmp_path))).get(_HISTORY).json()["managed"]

    assert [(item["proposal_id"], item["version"], item["actions"]) for item in managed] == [
        ("cleanup_needed", 2, ["remove"]),
        ("interrupted", 2, ["remove"]),
        ("disabled", 3, ["remove"]),
        ("applied", 2, ["disable", "remove"]),
    ]
    assert all(item["state"] == item["proposal_id"] for item in managed)
    assert home.requests == []


def test_history_omits_an_apply_in_flight(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, home: FakeHome
) -> None:
    _log(tmp_path, "busy", "proposal_approved")
    monkeypatch.setattr(ActionGateway, "in_flight", lambda _self, _id: True)

    history = _client(create_app(_settings(tmp_path))).get(_HISTORY).json()

    assert history["managed"] == []
    assert [item["type"] for item in history["events"]] == ["proposal_approved"]


def test_managed_is_not_cut_by_the_event_limit(tmp_path: Path, home: FakeHome) -> None:
    _log(tmp_path, "old", "proposal_approved", "automation_applied")
    EventStore(tmp_path / "events.db").record_created((f"p{i}", "b" * 64) for i in range(150))

    history = _client(create_app(_settings(tmp_path))).get(_HISTORY).json()

    [entry] = history["managed"]
    assert entry["proposal_id"] == "old"
    # Its own events are past the limit, and the digest is still there.
    logged = EventStore(tmp_path / "events.db").events("old")[-1].payload_hash
    assert entry["hash"] == logged[:12]
    assert [item["proposal_id"] for item in history["events"]] == [
        f"p{i}" for i in range(149, 49, -1)
    ]


def test_history_has_no_names_or_yaml(tmp_path: Path, home: FakeHome) -> None:
    client = _client(create_app(_settings(tmp_path)))
    card = _analyze(client)
    assert _post(client, card, "approve").status_code == 200

    text = client.get(_HISTORY).text

    names = [item.friendly_name for item in demo_home_inventory().entities if item.friendly_name]
    aliases = [str(config["alias"]) for config in home.configs.values()]
    assert names and aliases
    for private in (*names, *aliases, "alias", "yaml", "description", card["approval"]["digest"]):
        assert private not in text


@pytest.mark.parametrize("while_running", [False, True])
def test_history_reports_unusable_log(
    tmp_path: Path, home: FakeHome, while_running: bool
) -> None:
    client = _client(create_app(_settings(tmp_path)))
    card = _analyze(client)
    assert _post(client, card, "approve").status_code == 200
    _break_chain(tmp_path / "events.db")
    if not while_running:
        client = _client(create_app(_settings(tmp_path)))

    history = client.get(_HISTORY).json()

    assert history["status"] == "chain_broken"
    [entry] = history["managed"]
    assert (entry["version"], entry["actions"]) == (3, ["disable", "remove"])
    assert history["events"][0]["type"] == "automation_applied"
    for action, version in (("disable", 3), ("remove", 4)):
        url = _url(card["id"], action)
        assert client.post(url, json={"expected_version": version}).status_code == 200
    assert not home.configs


def test_history_without_a_readable_log(tmp_path: Path, home: FakeHome) -> None:
    empty = {"managed": [], "events": []}
    for app, status in (
        (create_app(_settings(tmp_path, events_db=None)), "disabled"),
        (create_app(ServeSettings(demo=True, no_llm=True)), "disabled"),
        (create_app(_settings(tmp_path, events_db=tmp_path / "no" / "events.db")), "unavailable"),
    ):
        response = _client(app).get(_HISTORY)
        assert (response.status_code, response.json()) == (200, {"status": status, **empty})

    client = _client(create_app(_settings(tmp_path)))
    (tmp_path / "events.db").unlink()
    assert client.get(_HISTORY).json() == {"status": "unavailable", **empty}
