"""Offline tests for approve and apply, against a fake Home Assistant."""

from __future__ import annotations

import ast
import json
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

import energy_advisor
from energy_advisor.engine.proposals import (
    AutomationAction,
    AutomationProposal,
    AutomationSpec,
    AutomationTrigger,
    payload_hash,
)
from energy_advisor.events import EventStore, EventStoreError, ProposalEvent
from energy_advisor.gateway.digest import approval_digest, config_ids, planned_writes
from energy_advisor.gateway.executor import (
    ActionGateway,
    GatewayRefused,
    GatewayResult,
    proposal_state,
)
from energy_advisor.ha_client import AutomationWriter
from energy_advisor.inventory.models import HomeInventory, InventoryEntity
from energy_advisor.policy import load_default_policy

_CLIMATE = "climate.living_room"
_PROPOSAL_ID = f"inventory:climate_night_setback:{_CLIMATE}"
_CONFIG_PREFIX = "/api/config/automation/config/"
_FIRST, _SECOND = config_ids(_PROPOSAL_ID)


class _Crash(BaseException):
    """Stands for the process dying: nothing may catch it."""


class FakeHome:
    """Automation config endpoints and states, with faults that tests switch on."""

    def __init__(self) -> None:
        self.configs: dict[str, dict[str, Any]] = {}
        self.requests: list[tuple[str, str]] = []  # (method, config id or "states")
        self.loads = True
        self.state = "on"
        self.absent_delete_status = 400
        self.delete_status: int | None = None  # for existing configs
        self.post_faults: dict[str, Callable[[], httpx.Response]] = {}
        self.lost_posts: set[str] = set()  # faulted POSTs that have not been stored (yet)
        self.delete_faults: dict[str, int] = {}
        self.read_faults: set[str] = set()  # ids whose GET fails once a DELETE was sent
        self.on_post: Callable[[], object] = lambda: None
        self._lock = threading.Lock()

    def writer(self) -> AutomationWriter:
        return AutomationWriter("http://ha.local:8123", "token", httpx.MockTransport(self.handle))

    def posts(self) -> list[str]:
        return [target for method, target in self.requests if method == "POST"]

    def handle(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            path = request.url.path
            if path == "/api/states":
                self.requests.append(("GET", "states"))
                return httpx.Response(200, json=self._states())
            assert path.startswith(_CONFIG_PREFIX), path
            config_id = path.removeprefix(_CONFIG_PREFIX)
            self.requests.append((request.method, config_id))
            if request.method == "GET":
                if config_id in self.read_faults and ("DELETE", config_id) in self.requests[:-1]:
                    if any(method == "POST" for method, _ in self.requests):
                        return httpx.Response(500)
                if config_id in self.configs:
                    return httpx.Response(200, json=self.configs[config_id])
                return httpx.Response(404)
            if request.method == "DELETE":
                if config_id not in self.configs:
                    return httpx.Response(self.absent_delete_status)
                if status := self.delete_faults.get(config_id, self.delete_status):
                    return httpx.Response(status)
                del self.configs[config_id]
                return httpx.Response(200, json={})
            self.on_post()
            if config_id not in self.lost_posts:
                self.configs[config_id] = json.loads(request.content)
            if fault := self.post_faults.get(config_id):
                return fault()  # unless lost, the config is stored even though the call fails
            return httpx.Response(200, json={})

    def _states(self) -> list[dict[str, Any]]:
        if not self.loads:
            return []
        return [
            {
                "entity_id": f"automation.a{config_id[-1]}",
                "state": self.state,
                "attributes": {"id": config_id},
            }
            for config_id in self.configs
        ]


def _proposal(temperature: float = 20.0) -> AutomationProposal:
    specs = tuple(
        AutomationSpec(
            alias=alias,
            description="Overnight setback",
            triggers=(AutomationTrigger(at=at),),
            actions=(
                AutomationAction(
                    action="climate.set_temperature", entity_id=_CLIMATE, temperature=value
                ),
            ),
        )
        for alias, at, value in (
            ("Lower", "23:00:00", temperature),
            ("Restore", "07:00:00", 21.0),
        )
    )
    return AutomationProposal(
        id=_PROPOSAL_ID,
        source="inventory",
        code="climate_night_setback",
        title="Night setback",
        summary="Lower the heating overnight.",
        affected_entities=(_CLIMATE,),
        automations=specs,
    )


def _inventory(state: str = "heat") -> HomeInventory:
    return HomeInventory(
        (InventoryEntity(_CLIMATE, "climate", state, "climate", temperature=21.0),)
    )


@pytest.fixture
def home() -> FakeHome:
    return FakeHome()


@pytest.fixture
def store(tmp_path: Path) -> EventStore:
    result = EventStore(tmp_path / "events.db")
    result.record_created([(_PROPOSAL_ID, payload_hash(_proposal()))])
    return result


def _gateway(store: EventStore, home: FakeHome, **policy: Any) -> ActionGateway:
    return ActionGateway(
        store,
        load_default_policy(**({"allow_automation_apply": True} | policy)),
        writer_factory=home.writer,
        confirm_timeout=0,
    )


def _approve(gateway: ActionGateway, **changes: Any) -> GatewayResult:
    proposal = changes.pop("proposal", _proposal())
    arguments: dict[str, Any] = {
        "digest": approval_digest(planned_writes(proposal)),
        "expected_version": 1,
        "inventory": _inventory(),
        "related": {_CLIMATE: ()},
    }
    return gateway.approve(proposal, **(arguments | changes))


def _types(store: EventStore) -> list[str]:
    return [item.type for item in store.events(_PROPOSAL_ID)]


def _state(store: EventStore) -> str:
    return proposal_state(
        store.events(_PROPOSAL_ID), payload_hash=payload_hash(_proposal()), in_flight=False
    )


def test_approve_applies_exact_digested_configs(store: EventStore, home: FakeHome) -> None:
    writes = planned_writes(_proposal())

    result = _approve(_gateway(store, home))

    assert result == GatewayResult(state="applied", version=3, code="applied", enabled=True)
    assert home.configs == {item.config_id: item.config for item in writes}
    events = store.events(_PROPOSAL_ID)
    assert _types(store) == ["proposal_created", "proposal_approved", "automation_applied"]
    assert {item.payload_hash for item in events[1:]} == {approval_digest(writes)}
    assert store.verify_chain() is None


def test_new_automation_that_is_off_is_reported(store: EventStore, home: FakeHome) -> None:
    home.state = "off"

    result = _approve(_gateway(store, home))

    assert (result.state, result.enabled) == ("applied", False)


@pytest.mark.parametrize(
    ("policy", "changes", "code"),
    [
        ({"allow_automation_apply": False}, {}, "policy_refused"),
        ({"extra_protected": ("climate.living*",)}, {}, "policy_refused"),
        ({}, {"inventory": _inventory("unavailable")}, "constraints_blocked"),
        ({}, {"inventory": None}, "constraints_unverified"),
        ({}, {"related": {}}, "constraints_unverified"),
        ({}, {"digest": "0" * 64}, "digest_mismatch"),
        ({}, {"expected_version": 0}, "stale_version"),
    ],
    ids=["flag", "policy", "blocked", "no_scan", "unverified", "digest", "version"],
)
def test_each_gate_blocks_before_any_write(
    store: EventStore,
    home: FakeHome,
    policy: dict[str, Any],
    changes: dict[str, Any],
    code: str,
) -> None:
    with pytest.raises(GatewayRefused) as refused:
        _approve(_gateway(store, home, **policy), **changes)

    assert refused.value.code == code
    assert home.requests == []
    assert _types(store) == ["proposal_created"]


def test_broken_chain_blocks_before_any_write(
    store: EventStore, home: FakeHome, tmp_path: Path
) -> None:
    connection = sqlite3.connect(tmp_path / "events.db")
    connection.executescript(
        "DROP TRIGGER events_no_update; UPDATE events SET payload_hash = 'edited';"
        "CREATE TRIGGER events_no_update BEFORE UPDATE ON events BEGIN SELECT 1; END;"
    )
    connection.close()

    with pytest.raises(GatewayRefused) as refused:
        _approve(_gateway(store, home))

    assert refused.value.code == "log_broken"
    assert home.requests == []


def test_apply_order_is_last_first(store: EventStore, home: FakeHome) -> None:
    _approve(_gateway(store, home))

    steps = [item for item in home.requests if item[0] == "POST" or item[1] == "states"]
    assert steps == [("POST", _SECOND), ("GET", "states"), ("POST", _FIRST), ("GET", "states")]


def test_concurrent_approve_applies_once(store: EventStore, home: FakeHome) -> None:
    gateway = _gateway(store, home)
    barrier = threading.Barrier(2)
    outcomes: list[str] = []
    seen: list[str] = []

    def watch() -> None:
        events = store.events(_PROPOSAL_ID)
        seen.append(
            proposal_state(events, payload_hash=None, in_flight=gateway.in_flight(_PROPOSAL_ID))
        )

    def run() -> None:
        barrier.wait()
        try:
            outcomes.append(_approve(gateway).code)
        except GatewayRefused as error:
            outcomes.append(error.code)

    home.on_post = watch
    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(outcomes) == ["applied", "state_not_allowed"]
    assert home.posts() == [_SECOND, _FIRST]
    assert seen == ["applying", "applying"]
    assert not gateway.in_flight(_PROPOSAL_ID)


def _status(status: int) -> Callable[[], httpx.Response]:
    return lambda: httpx.Response(status)


def _raise(error: BaseException) -> Callable[[], httpx.Response]:
    def fault() -> httpx.Response:
        raise error

    return fault


def test_second_failure_deletes_first_and_is_logged(store: EventStore, home: FakeHome) -> None:
    home.post_faults[_FIRST] = _status(500)  # the second POST

    result = _approve(_gateway(store, home))

    assert result == GatewayResult(state="failed", version=3, code="apply_failed")
    assert home.configs == {}
    assert _types(store)[-1] == "automation_apply_failed"


def test_failed_apply_can_be_approved_again(store: EventStore, home: FakeHome) -> None:
    home.post_faults[_FIRST] = _status(500)
    gateway = _gateway(store, home)
    _approve(gateway)
    home.post_faults.clear()

    assert _approve(gateway, expected_version=3).state == "applied"


_UNKNOWN_FAULTS = [_raise(httpx.ReadTimeout("slow")), _raise(RuntimeError("unexpected"))]
_UNKNOWN_IDS = ["timeout", "unexpected_exception"]


@pytest.mark.parametrize("fault", _UNKNOWN_FAULTS, ids=_UNKNOWN_IDS)
def test_timed_out_post_is_also_deleted(
    store: EventStore, home: FakeHome, fault: Callable[[], httpx.Response]
) -> None:
    home.post_faults[_SECOND] = fault  # the first POST

    result = _approve(_gateway(store, home))

    # Gone, but a POST without an answer is never reported as cleaned up.
    assert result == GatewayResult(state="cleanup_needed", version=3, code="rollback_failed")
    assert home.configs == {}
    assert ("DELETE", _SECOND) in home.requests
    assert home.posts() == [_SECOND]
    assert _types(store)[-1] == "automation_rollback_failed"


@pytest.mark.parametrize("status", [502, 503, 504])
def test_proxy_error_is_an_unknown_outcome(
    store: EventStore, home: FakeHome, status: int
) -> None:
    home.post_faults[_FIRST] = _status(status)

    result = _approve(_gateway(store, home))

    assert (result.state, result.code) == ("cleanup_needed", "rollback_failed")



@pytest.mark.parametrize("fault", _UNKNOWN_FAULTS, ids=_UNKNOWN_IDS)
@pytest.mark.parametrize("lost", [_FIRST, _SECOND], ids=["risky_half", "safe_half"])
def test_write_that_lands_late_keeps_remove_and_the_safe_half(
    store: EventStore, home: FakeHome, fault: Callable[[], httpx.Response], lost: str
) -> None:
    home.post_faults[lost] = fault
    home.lost_posts.add(lost)

    result = _approve(_gateway(store, home))
    home.configs[lost] = {"alias": "landed late"}

    assert result.state == "cleanup_needed"
    assert _types(store)[-1] == "automation_rollback_failed"
    # A late risky half still has its safe half beside it.
    assert set(home.configs) == ({_FIRST, _SECOND} if lost == _FIRST else {_SECOND})


@pytest.mark.parametrize("problem", ["delete_refused", "delete_ignored", "read_fails"])
def test_cleanup_stops_before_the_safe_half(
    store: EventStore, home: FakeHome, problem: str
) -> None:
    home.post_faults[_FIRST] = _status(500)
    if problem == "read_fails":
        home.read_faults.add(_FIRST)
    else:
        home.delete_faults[_FIRST] = 500 if problem == "delete_refused" else 200

    result = _approve(_gateway(store, home))

    assert result.state == "cleanup_needed"
    assert _SECOND in home.configs
    assert ("DELETE", _SECOND) not in home.requests


@pytest.mark.parametrize("status", [200, 500], ids=["delete_ignored", "delete_refused"])
def test_failed_rollback_needs_cleanup(store: EventStore, home: FakeHome, status: int) -> None:
    home.post_faults[_FIRST] = _status(500)
    # A 200 that leaves the config in place must not count as cleanup either.
    home.delete_status = status

    result = _approve(_gateway(store, home))

    assert result == GatewayResult(state="cleanup_needed", version=3, code="rollback_failed")
    assert set(home.configs) == {_FIRST, _SECOND}
    assert _types(store)[-1] == "automation_rollback_failed"


def test_not_loaded_automation_rolls_back(store: EventStore, home: FakeHome) -> None:
    home.loads = False  # an automations.yaml the UI does not include

    result = _approve(_gateway(store, home))

    assert result.state == "failed"
    assert home.configs == {}
    assert home.posts() == [_SECOND]


@pytest.mark.parametrize("status", [200, 401, 403, 405, 500])
def test_undeletable_home_is_refused_before_post(
    store: EventStore, home: FakeHome, status: int
) -> None:
    home.absent_delete_status = status

    with pytest.raises(GatewayRefused) as refused:
        _approve(_gateway(store, home))

    assert refused.value.code == "rollback_unavailable"
    assert home.posts() == []
    assert _types(store) == ["proposal_created"]


@pytest.mark.parametrize("config_id", [_FIRST, _SECOND])
def test_existing_config_is_not_overwritten(
    store: EventStore, home: FakeHome, config_id: str
) -> None:
    home.configs[config_id] = {"alias": "kept"}

    with pytest.raises(GatewayRefused) as refused:
        _approve(_gateway(store, home))

    assert refused.value.code == "automation_exists"
    assert home.configs == {config_id: {"alias": "kept"}}
    assert {method for method, _ in home.requests} == {"GET"}


def test_analyze_during_apply_does_not_lose_the_outcome(store: EventStore, home: FakeHome) -> None:
    hashes = iter(("a" * 64, "b" * 64))
    home.on_post = lambda: store.record_created([(_PROPOSAL_ID, next(hashes))])

    result = _approve(_gateway(store, home))

    assert (result.state, result.version) == ("applied", 5)
    assert _types(store)[-1] == "automation_applied"
    assert _state(store) == "applied"


def test_other_event_during_apply_is_not_overwritten(store: EventStore, home: FakeHome) -> None:
    def intrude() -> None:
        if len(store.events(_PROPOSAL_ID)) == 2:
            store.append(
                proposal_id=_PROPOSAL_ID,
                type="automation_removed",
                payload_hash="c" * 64,
                expected_version=2,
            )

    home.on_post = intrude

    result = _approve(_gateway(store, home))

    assert result.code == "outcome_not_logged"
    assert _types(store)[-1] == "automation_removed"


def test_unlogged_outcome_is_an_error_and_reads_interrupted(
    store: EventStore, home: FakeHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    append = store.append

    def failing(**fields: Any) -> ProposalEvent:
        if fields["type"] != "proposal_approved":
            raise EventStoreError("disk full")
        return append(**fields)

    monkeypatch.setattr(store, "append", failing)

    result = _approve(_gateway(store, home))

    assert result == GatewayResult(
        state="interrupted", version=2, code="outcome_not_logged", enabled=True
    )
    assert _state(store) == "interrupted"


def test_crash_after_claim_is_interrupted(store: EventStore, home: FakeHome) -> None:
    home.post_faults[_FIRST] = _raise(_Crash())
    gateway = _gateway(store, home)

    with pytest.raises(_Crash):
        _approve(gateway)

    assert _state(store) == "interrupted"
    assert not gateway.in_flight(_PROPOSAL_ID)
    assert set(home.configs) == {_FIRST, _SECOND}  # never cleaned up on its own
    before = list(home.requests)
    with pytest.raises(GatewayRefused) as refused:
        _approve(gateway, expected_version=2)
    assert refused.value.code == "state_not_allowed"
    assert home.requests == before


@pytest.mark.parametrize(
    ("types", "current", "in_flight", "expected"),
    [
        ([], "h", False, "pending"),
        (["proposal_created"], "h", False, "pending"),
        (["proposal_rejected", "proposal_created"], "h", False, "rejected"),
        (["proposal_rejected"], "other", False, "pending"),
        (["proposal_approved"], "h", True, "applying"),
        (["proposal_approved", "proposal_created"], "h", False, "interrupted"),
        (["automation_applied"], "h", False, "applied"),
        (["automation_disabled"], "h", False, "disabled"),
        (["automation_apply_failed"], "h", False, "failed"),
        (["automation_rollback_failed"], "h", False, "cleanup_needed"),
        (["automation_removed"], "h", False, "removed"),
    ],
)
def test_state_follows_the_lifecycle_table(
    types: list[str], current: str, in_flight: bool, expected: str
) -> None:
    events = [
        ProposalEvent(
            seq=number,
            proposal_id=_PROPOSAL_ID,
            version=number,
            type=kind,
            payload_hash="h",
            created_at="2026-01-01T00:00:00+00:00",
            prev_hash="p",
            hash="x",
        )
        for number, kind in enumerate(types, start=1)
    ]

    assert proposal_state(events, payload_hash=current, in_flight=in_flight) == expected


def test_only_executor_calls_write_methods() -> None:
    writes = {"write_config", "delete_config", "turn_off"}
    root = Path(energy_advisor.__file__).parent
    callers: set[str] = set()
    importers: set[str] = set()
    for path in root.rglob("*.py"):
        name = path.relative_to(root).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr in writes:
                callers.add(name)
            if isinstance(node, ast.ImportFrom) and any(
                alias.name == "AutomationWriter" for alias in node.names
            ):
                importers.add(name)

    assert callers == {"gateway/executor.py"}
    assert importers == {"gateway/executor.py"}


def _no_credentials() -> AutomationWriter:
    raise ValueError("HA_TOKEN is missing")


def _unreachable() -> AutomationWriter:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    return AutomationWriter("http://ha.local:8123", "token", httpx.MockTransport(handler))


@pytest.mark.parametrize("factory", [_no_credentials, _unreachable])
def test_unreachable_home_assistant_is_refused_before_the_claim(
    store: EventStore, factory: Callable[[], AutomationWriter]
) -> None:
    gateway = ActionGateway(
        store, load_default_policy(allow_automation_apply=True), writer_factory=factory
    )

    with pytest.raises(GatewayRefused) as refused:
        _approve(gateway)

    assert refused.value.code == "ha_unavailable"
    assert _types(store) == ["proposal_created"]
