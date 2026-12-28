import ast
import sqlite3
import threading
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, get_args

import pytest

import energy_advisor.events
from energy_advisor.events import (
    EventStore,
    EventStoreError,
    EventType,
    VersionConflictError,
)

THREADS = 8
ROUNDS = 25


def _store(tmp_path: Path) -> EventStore:
    return EventStore(tmp_path / "events.db")


def _append(store: EventStore, proposal_id: str, payload_hash: str, expected_version: int = 0):
    return store.append(
        proposal_id=proposal_id,
        type="proposal_created",
        payload_hash=payload_hash,
        expected_version=expected_version,
    )


def _sql(path: Path, *statements: str) -> list[Any]:
    with closing(sqlite3.connect(path, isolation_level=None)) as connection:
        rows: list[Any] = []
        for statement in statements:
            rows = connection.execute(statement).fetchall()
        return rows


def _count(path: Path) -> int:
    return _sql(path, "SELECT COUNT(*) FROM events")[0][0]


def _race(work: Callable[[int], Any]) -> list[Any]:
    """Run ``work`` in THREADS threads released together; return results or exceptions."""
    barrier = threading.Barrier(THREADS)
    outcomes: list[Any] = [None] * THREADS

    def run(index: int) -> None:
        barrier.wait(timeout=10)
        try:
            outcomes[index] = work(index)
        except Exception as error:  # noqa: BLE001 - the test inspects it
            outcomes[index] = error

    threads = [threading.Thread(target=run, args=(index,)) for index in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads)
    return outcomes


def _three_events(tmp_path: Path) -> tuple[EventStore, Path]:
    """A store with three events."""
    store = _store(tmp_path)
    assert store.record_created([("a", "h1"), ("a", "h2"), ("b", "h3")]) == 3
    return store, tmp_path / "events.db"


def _tamper(path: Path, *statements: str) -> None:
    """Run ``statements`` with the row triggers dropped, then restore them so the file opens."""
    names = ("events_no_update", "events_no_delete")
    restore = _sql(path, f"SELECT sql FROM sqlite_master WHERE name IN {names}")
    assert len(restore) == len(names)
    drop = [f"DROP TRIGGER {name}" for name in names]
    _sql(path, *drop, *statements, *(row[0] for row in restore))


def _insert_hashed(path: Path, verb: str = "INSERT", **changes: int | str) -> None:
    """Write a row with a correct hash of its own, chained onto the last one."""
    last_seq, last_hash = _sql(path, "SELECT seq, hash FROM events ORDER BY seq DESC LIMIT 1")[0]
    fields: dict[str, int | str] = {
        "seq": last_seq + 1,
        "proposal_id": "new",
        "version": 1,
        "type": "proposal_created",
        "payload_hash": "new",
        "created_at": "2026-01-01T00:00:00+00:00",
        "prev_hash": last_hash,
        **changes,
    }
    fields["hash"] = energy_advisor.events.store._chain_hash(**fields)
    columns = ", ".join(fields)
    marks = ", ".join("?" * len(fields))
    with closing(sqlite3.connect(path, isolation_level=None)) as connection:
        connection.execute(
            f"{verb} INTO events ({columns}) VALUES ({marks})", tuple(fields.values())
        )


def test_store_uses_wal(tmp_path: Path) -> None:
    _store(tmp_path)

    assert _sql(tmp_path / "events.db", "PRAGMA journal_mode") == [("wal",)]
    assert _sql(tmp_path / "events.db", "PRAGMA user_version") == [(1,)]


def test_stale_expected_version_is_rejected(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _append(store, "a", "h1")

    with pytest.raises(VersionConflictError) as conflict:
        _append(store, "a", "h2")
    assert (conflict.value.expected, conflict.value.actual) == (0, 1)

    with pytest.raises(VersionConflictError):
        _append(store, "a", "h2", expected_version=2)
    assert _append(store, "a", "h2", expected_version=1).version == 2
    assert _count(tmp_path / "events.db") == 2


def test_concurrent_appends_with_same_expected_version_have_one_winner(tmp_path: Path) -> None:
    store = _store(tmp_path)

    for round_number in range(ROUNDS):
        outcomes = _race(
            lambda index, version=round_number: _append(store, "a", f"h{version}-{index}", version)
        )

        losers = [outcome for outcome in outcomes if isinstance(outcome, Exception)]
        assert len(losers) == THREADS - 1, outcomes
        assert all(isinstance(error, VersionConflictError) for error in losers), losers
        assert all(error.actual == round_number + 1 for error in losers)

    assert _count(tmp_path / "events.db") == ROUNDS
    assert store.verify_chain() is None


def test_concurrent_record_created_appends_once(tmp_path: Path) -> None:
    store = _store(tmp_path)

    for round_number in range(ROUNDS):
        items = [(f"a{round_number}", "h1"), (f"b{round_number}", "h2")]
        outcomes = _race(lambda _index, pairs=items: store.record_created(pairs))

        assert sorted(outcomes, key=str) == [0] * (THREADS - 1) + [2]

    assert _count(tmp_path / "events.db") == 2 * ROUNDS
    assert store.verify_chain() is None


def test_concurrent_first_open_of_a_new_database(tmp_path: Path) -> None:
    for round_number in range(ROUNDS):
        path = tmp_path / f"new-{round_number}.db"
        outcomes = _race(
            lambda index, target=path: EventStore(target).record_created([(f"p{index}", "h")])
        )

        assert outcomes == [1] * THREADS
        assert EventStore(path).verify_chain() is None


def test_versions_are_per_proposal_and_chain_is_global(tmp_path: Path) -> None:
    store = _store(tmp_path)

    first = _append(store, "a", "h1")
    second = _append(store, "b", "h2")
    third = _append(store, "a", "h3", expected_version=1)

    assert [event.seq for event in (first, second, third)] == [1, 2, 3]
    assert [event.version for event in (first, second, third)] == [1, 1, 2]
    assert second.prev_hash == first.hash
    assert third.prev_hash == second.hash
    assert len(first.prev_hash) == len(first.hash) == 64
    assert datetime.fromisoformat(first.created_at).utcoffset() == timedelta(0)
    assert store.verify_chain() is None


def test_payload_a_b_a_appends_two_events(tmp_path: Path) -> None:
    store = _store(tmp_path)

    added = [store.record_created([("a", payload)]) for payload in ("A", "B", "A")]

    assert added == [1, 1, 0]
    assert _count(tmp_path / "events.db") == 2


def test_record_created_skips_repeats_within_one_call(tmp_path: Path) -> None:
    store = _store(tmp_path)

    assert store.record_created(iter([("a", "h"), ("a", "h")])) == 1
    assert store.record_created([]) == 0


def test_record_created_is_one_transaction(tmp_path: Path) -> None:
    store = _store(tmp_path)

    # The second item is invalid, so the first must be rolled back with it.
    with pytest.raises(ValueError):
        store.record_created([("a", "h1"), ("b", None)])  # type: ignore[list-item]
    assert _count(tmp_path / "events.db") == 0


def test_append_cannot_record_the_same_creation_twice(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _append(store, "a", "h1")

    with pytest.raises(EventStoreError) as error:
        _append(store, "a", "h1", expected_version=1)

    assert not isinstance(error.value, VersionConflictError)
    assert _count(tmp_path / "events.db") == 1


def test_update_and_delete_are_refused(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _append(store, "a", "h1")
    path = tmp_path / "events.db"

    for statement in ("UPDATE events SET payload_hash = 'x'", "DELETE FROM events"):
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            _sql(path, statement)

    assert store.verify_chain() is None


@pytest.mark.parametrize(
    "collision",
    [
        {"seq": 1},
        {"proposal_id": "a", "version": 1},
        {"proposal_id": "a", "version": 9, "payload_hash": "h1"},
    ],
    ids=["seq", "version", "creation"],
)
def test_insert_or_replace_cannot_remove_an_event(
    tmp_path: Path, collision: dict[str, int | str]
) -> None:
    store, path = _three_events(tmp_path)
    before = _sql(path, "SELECT * FROM events ORDER BY seq")

    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        _insert_hashed(path, "INSERT OR REPLACE", **collision)

    assert _sql(path, "SELECT * FROM events ORDER BY seq") == before
    assert store.verify_chain() is None


@pytest.mark.parametrize(
    "event",
    [
        {"proposal_id": "a", "version": 3, "type": "later", "payload_hash": "h1"},
        {"proposal_id": "c", "payload_hash": "h1"},
    ],
    ids=["another_type", "another_proposal"],
)
def test_a_shared_payload_hash_alone_does_not_block_an_insert(
    tmp_path: Path, event: dict[str, int | str]
) -> None:
    store, path = _three_events(tmp_path)

    _insert_hashed(path, **event)

    assert _count(path) == 4
    assert store.verify_chain() is None


def test_a_creation_can_follow_another_event_with_the_same_payload(tmp_path: Path) -> None:
    store, path = _three_events(tmp_path)
    _insert_hashed(path, proposal_id="c", type="later", payload_hash="h9")

    assert store.record_created([("c", "h9")]) == 1


@pytest.mark.parametrize(
    "statement",
    [
        "DROP TRIGGER events_no_update",
        "DROP TRIGGER events_no_delete",
        "DROP TRIGGER events_no_replace",
        "DROP INDEX events_created_once",
        "DROP TABLE events",
    ],
)
def test_log_with_a_missing_schema_object_is_refused_untouched(
    tmp_path: Path, statement: str
) -> None:
    _, path = _three_events(tmp_path)
    # Not WAL, so switching the journal mode before refusing would change the file.
    _sql(path, statement, "PRAGMA journal_mode=DELETE")
    before = path.read_bytes()

    with pytest.raises(EventStoreError, match=f"missing .*{statement.split()[-1]}"):
        EventStore(path)

    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    ("statement", "broken_seq"),
    [
        ("UPDATE events SET payload_hash = 'x' WHERE seq = 2", 2),
        ("UPDATE events SET type = 'other' WHERE seq = 3", 3),
        ("UPDATE events SET hash = prev_hash WHERE seq = 1", 1),
        ("UPDATE events SET version = 7 WHERE seq = 2", 2),
        ("UPDATE events SET version = 'x' WHERE seq = 2", 2),
        ("UPDATE events SET payload_hash = x'00ff' WHERE seq = 2", 2),
        ("UPDATE events SET proposal_id = CAST(x'ff' AS TEXT) WHERE seq = 3", 3),
        ("UPDATE events SET seq = 9 WHERE seq = 3", 3),
        ("DELETE FROM events WHERE seq = 1", 1),
        ("DELETE FROM events WHERE seq = 2", 2),
        ("ALTER TABLE events RENAME COLUMN hash TO digest", 1),
    ],
)
def test_verify_chain_finds_an_edited_and_a_missing_row(
    tmp_path: Path, statement: str, broken_seq: int
) -> None:
    store, path = _three_events(tmp_path)
    assert store.verify_chain() is None

    _tamper(path, statement)

    assert store.verify_chain() == broken_seq
    assert EventStore(path).verify_chain() == broken_seq


def test_verify_chain_reports_a_table_dropped_after_opening(tmp_path: Path) -> None:
    store, path = _three_events(tmp_path)

    _sql(path, "DROP TABLE events")

    assert store.verify_chain() == 1


def test_verify_chain_finds_a_rehashed_row_that_the_next_one_does_not_link_to(
    tmp_path: Path,
) -> None:
    store, path = _three_events(tmp_path)
    columns = ("seq", "proposal_id", "version", "type", "payload_hash", "created_at", "prev_hash")
    row = _sql(path, f"SELECT {', '.join(columns)} FROM events WHERE seq = 2")[0]
    fields = {**dict(zip(columns, row, strict=True)), "payload_hash": "x"}
    rehashed = energy_advisor.events.store._chain_hash(**fields)

    _tamper(path, f"UPDATE events SET payload_hash = 'x', hash = '{rehashed}' WHERE seq = 2")

    assert store.verify_chain() == 3


def test_verify_chain_finds_a_seq_gap_with_a_valid_chain(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _append(store, "a", "h1")
    # Correctly hashed and linked, but it skips seq 2.
    _insert_hashed(tmp_path / "events.db", seq=3)

    assert store.verify_chain() == 2


def test_verify_chain_finds_a_version_gap_with_a_valid_chain(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _append(store, "a", "h1")
    path = tmp_path / "events.db"
    # A correctly hashed row that skips version 2.
    with closing(sqlite3.connect(path, isolation_level=None)) as connection:
        energy_advisor.events.store._insert(connection, "a", 3, "proposal_created", "h2")

    assert store.verify_chain() == 2


def test_damaged_tail_is_not_extended_with_a_type_error(tmp_path: Path) -> None:
    store, path = _three_events(tmp_path)
    _tamper(path, "UPDATE events SET hash = x'00' WHERE seq = 3")

    with pytest.raises(EventStoreError):
        store.record_created([("c", "h4")])


@pytest.mark.parametrize("content", [b"not a database", b"garbage\n" * 1000])
def test_corrupt_file_is_left_untouched(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "events.db"
    path.write_bytes(content)

    with pytest.raises(EventStoreError):
        EventStore(path)

    assert path.read_bytes() == content
    assert list(tmp_path.iterdir()) == [path]


def test_file_corrupted_after_opening_is_reported_not_recreated(tmp_path: Path) -> None:
    store = _store(tmp_path)
    path = tmp_path / "events.db"
    path.write_bytes(b"garbage\n" * 1000)

    assert store.verify_chain() == 1
    with pytest.raises(EventStoreError):
        _append(store, "a", "h1")

    path.unlink()
    with pytest.raises(EventStoreError):
        _append(store, "a", "h1")
    with pytest.raises(EventStoreError):
        store.verify_chain()
    assert not path.exists()


def test_newer_schema_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "events.db"
    _sql(path, "CREATE TABLE events (seq INTEGER)", "PRAGMA user_version = 2")
    before = path.read_bytes()

    with pytest.raises(EventStoreError, match="schema version 2"):
        EventStore(path)

    assert path.read_bytes() == before


def test_another_sqlite_database_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "other.db"
    _sql(path, "CREATE TABLE something (value TEXT)")
    before = path.read_bytes()

    with pytest.raises(EventStoreError):
        EventStore(path)

    assert path.read_bytes() == before


def test_unopenable_path_is_refused_without_creating_directories(tmp_path: Path) -> None:
    with pytest.raises(EventStoreError):
        EventStore(tmp_path / "missing" / "events.db")
    with pytest.raises(EventStoreError):
        EventStore(tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_path_with_uri_characters_is_used_literally(tmp_path: Path) -> None:
    path = tmp_path / "a ?mode=memory#%41.db"

    EventStore(path).record_created([("a", "h")])

    assert _count(path) == 1


def test_events_imports_nothing_else_from_energy_advisor() -> None:
    package = Path(energy_advisor.events.__file__).parent

    for source in package.glob("*.py"):
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                assert node.level <= 1, source.name
                names = [node.module or ""] if node.level == 0 else []
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                if name.split(".")[0] == "energy_advisor":
                    assert name.startswith("energy_advisor.events"), f"{source.name}: {name}"


# A log as 0.5.0 wrote it: literal schema and rows, so a change to either format shows up.
_V050_LOG = (
    """
    CREATE TABLE events (
        seq INTEGER PRIMARY KEY,
        proposal_id TEXT NOT NULL,
        version INTEGER NOT NULL,
        type TEXT NOT NULL,
        payload_hash TEXT NOT NULL,
        created_at TEXT NOT NULL,
        prev_hash TEXT NOT NULL,
        hash TEXT NOT NULL,
        UNIQUE (proposal_id, version)
    )
    """,
    """
    CREATE UNIQUE INDEX events_created_once ON events (proposal_id, payload_hash)
    WHERE type = 'proposal_created'
    """,
    """
    CREATE TRIGGER events_no_update BEFORE UPDATE ON events
    BEGIN SELECT RAISE(ABORT, 'events are append-only'); END
    """,
    """
    CREATE TRIGGER events_no_delete BEFORE DELETE ON events
    BEGIN SELECT RAISE(ABORT, 'events are append-only'); END
    """,
    """
    CREATE TRIGGER events_no_replace BEFORE INSERT ON events
    WHEN EXISTS (
        SELECT 1 FROM events
        WHERE seq = NEW.seq
        OR (proposal_id = NEW.proposal_id AND version = NEW.version)
        OR (NEW.type = 'proposal_created' AND type = 'proposal_created'
            AND proposal_id = NEW.proposal_id AND payload_hash = NEW.payload_hash)
    )
    BEGIN SELECT RAISE(ABORT, 'events are append-only'); END
    """,
    "PRAGMA user_version = 1",
    "PRAGMA journal_mode = WAL",
)
_V050_ROW = (
    1,
    "a",
    1,
    "proposal_created",
    "h1",
    "2026-01-01T00:00:00+00:00",
    "0" * 64,
    "4db09f232f6830dea7f35b508577afabbe6d7083d17a6266c65cf12a13a19ed5",
)


def _schema(path: Path) -> list[Any]:
    return _sql(path, "SELECT type, name, sql FROM sqlite_master ORDER BY type, name")


def test_new_types_need_no_schema_change(tmp_path: Path) -> None:
    store = _store(tmp_path)
    path = tmp_path / "events.db"
    before = _schema(path)

    for version, event_type in enumerate(get_args(EventType)):
        store.append(proposal_id="a", type=event_type, payload_hash="h", expected_version=version)

    assert [event.type for event in store.events()] == list(get_args(EventType))
    assert _schema(path) == before
    assert _sql(path, "PRAGMA user_version") == [(1,)]
    assert store.verify_chain() is None


def test_existing_v1_log_accepts_new_events(tmp_path: Path) -> None:
    path = tmp_path / "events.db"
    _sql(path, *_V050_LOG)
    with closing(sqlite3.connect(path, isolation_level=None)) as connection:
        connection.execute("INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?)", _V050_ROW)
    before = _schema(path)

    store = EventStore(path)
    assert store.verify_chain() is None
    approved = store.append(
        proposal_id="a", type="proposal_approved", payload_hash="digest", expected_version=1
    )

    assert approved.prev_hash == _V050_ROW[-1]
    assert [event.type for event in store.events("a")] == ["proposal_created", "proposal_approved"]
    assert store.verify_chain() is None
    assert _schema(path) == before


def test_events_are_filtered_and_ordered(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.events() == ()
    appended = [
        _append(store, "b", "h1"),
        _append(store, "a", "h2"),
        store.append(
            proposal_id="b", type="proposal_rejected", payload_hash="h1", expected_version=1
        ),
    ]

    assert store.events() == tuple(appended)
    assert store.events("b") == (appended[0], appended[2])
    assert store.events("a") == (appended[1],)
    assert store.events("missing") == ()


@pytest.mark.parametrize(
    "change",
    [
        "type = 'later'",
        "version = 'x'",
        "payload_hash = x'6831'",
        "payload_hash = CAST(x'ff' AS TEXT)",
    ],
    ids=["unknown_type", "text_version", "blob", "invalid_utf8"],
)
def test_unknown_stored_type_is_a_store_error(tmp_path: Path, change: str) -> None:
    store, path = _three_events(tmp_path)
    _tamper(path, f"UPDATE events SET {change} WHERE seq = 3")

    with pytest.raises(EventStoreError):
        store.events()
    with pytest.raises(EventStoreError):
        store.events("b")
    assert len(store.events("a")) == 2


def test_concurrent_approvals_have_one_winner(tmp_path: Path) -> None:
    store = _store(tmp_path)

    for round_number in range(ROUNDS):
        proposal_id = f"p{round_number}"
        store.record_created([(proposal_id, "content")])
        outcomes = _race(
            lambda index, target=proposal_id: store.append(
                proposal_id=target,
                type="proposal_approved",
                payload_hash=f"digest-{index}",
                expected_version=1,
            )
        )

        losers = [outcome for outcome in outcomes if isinstance(outcome, Exception)]
        assert len(losers) == THREADS - 1, outcomes
        assert all(isinstance(error, VersionConflictError) for error in losers), losers
        assert [event.type for event in store.events(proposal_id)] == [
            "proposal_created",
            "proposal_approved",
        ]

    assert store.verify_chain() is None
