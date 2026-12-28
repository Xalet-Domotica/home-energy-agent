"""SQLite store for proposal events: WAL, ``BEGIN IMMEDIATE`` writes and a hash chain.

The chain has no key. It finds accidental edits and missing rows, but not someone who
rewrites the whole file or removes the last rows.
"""

import hashlib
import json
import sqlite3
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from energy_advisor.events.models import EventType, ProposalEvent

_SCHEMA_VERSION = 1
_TIMEOUT_SECONDS = 5.0
_GENESIS_HASH = "0" * 64  # prev_hash of the first event

_SCHEMA = (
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
    # INSERT OR REPLACE removes the row it collides with without firing the delete
    # trigger, so a collision on any unique key is refused before the insert.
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
    f"PRAGMA user_version = {_SCHEMA_VERSION}",
)
# The (type, name) sqlite_master entries a version 1 log must have. Dropping the table
# drops all of them, so it needs no entry of its own.
_REQUIRED_OBJECTS = frozenset(
    {
        ("index", "events_created_once"),
        ("trigger", "events_no_update"),
        ("trigger", "events_no_delete"),
        ("trigger", "events_no_replace"),
    }
)

_BUSY_CODES = frozenset({sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED})
# Errors that mean the stored data or schema is wrong, not that it is momentarily unreadable.
_DAMAGE_CODES = frozenset({sqlite3.SQLITE_ERROR, sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB})


class EventStoreError(RuntimeError):
    """The event log cannot be opened, read or written."""


class VersionConflictError(EventStoreError):
    """The proposal has moved past the version the caller read."""

    def __init__(self, *, expected: int, actual: int) -> None:
        super().__init__(f"expected version {expected}, found {actual}")
        self.expected = expected
        self.actual = actual


class EventStore:
    """Append-only event log in one SQLite file, safe to share between threads.

    Every operation uses its own connection. The parent directory must already exist.
    A file that cannot be used is reported, never deleted, renamed or recreated.
    """

    def __init__(self, path: Path) -> None:
        self._uri = path.absolute().as_uri()
        deadline = time.monotonic() + _TIMEOUT_SECONDS
        while True:
            try:
                self._initialize()
                return
            except sqlite3.Error as error:
                # SQLite can report "locked" without waiting while another opener
                # switches a new file to WAL, so the busy timeout is not enough.
                if _primary_code(error) not in _BUSY_CODES or time.monotonic() >= deadline:
                    raise EventStoreError(f"cannot open the event log: {error}") from error
                time.sleep(0.01)

    def append(
        self, *, proposal_id: str, type: EventType, payload_hash: str, expected_version: int
    ) -> ProposalEvent:
        """Add one event if the proposal is still at ``expected_version`` (0: no events).

        ``payload_hash`` is the proposal's content hash for ``proposal_created`` and
        ``proposal_rejected``, and the approval digest for every other type. It is empty
        when an automation without a logged approval is removed.
        """
        with self._write() as connection:
            actual = _current_version(connection, proposal_id)
            if actual != expected_version:
                raise VersionConflictError(expected=expected_version, actual=actual)
            return _insert(connection, proposal_id, actual + 1, type, payload_hash)

    def record_created(self, items: Iterable[tuple[str, str]]) -> int:
        """Record ``proposal_created`` once per ``(proposal_id, payload_hash)``.

        All items share one transaction. Returns the number of rows added.
        """
        pairs = list(items)  # never run the caller's iterator while holding the write lock
        added = 0
        with self._write() as connection:
            for proposal_id, payload_hash in pairs:
                recorded = connection.execute(
                    "SELECT 1 FROM events WHERE proposal_id = ? AND payload_hash = ?"
                    " AND type = 'proposal_created'",
                    (proposal_id, payload_hash),
                ).fetchone()
                if recorded:
                    continue
                version = _current_version(connection, proposal_id) + 1
                _insert(connection, proposal_id, version, "proposal_created", payload_hash)
                added += 1
        return added

    def events(self, proposal_id: str | None = None) -> tuple[ProposalEvent, ...]:
        """Events in ``seq`` order, of one proposal or (``None``) of the whole log.

        A row that is not a valid event, such as one with an unknown type, raises
        :class:`EventStoreError`. The hash chain is not checked: see :meth:`verify_chain`.
        """
        where, parameters = "", ()
        if proposal_id is not None:
            where, parameters = " WHERE proposal_id = ?", (proposal_id,)
        with self._connect() as connection:
            cursor = connection.execute(
                "SELECT seq, proposal_id, version, type, payload_hash, created_at,"
                f" prev_hash, hash FROM events{where} ORDER BY seq",
                parameters,
            )
            names = [column[0] for column in cursor.description]
            try:
                return tuple(
                    ProposalEvent.model_validate(dict(zip(names, row, strict=True)), strict=True)
                    for row in cursor
                )
            except ValidationError as error:
                raise EventStoreError("the event log holds a row that is not an event") from error

    def verify_chain(self) -> int | None:
        """Return the first ``seq`` at which the log is broken, or ``None`` if intact.

        A row that was removed is reported by its own ``seq``. Raises
        :class:`EventStoreError` only when the log cannot be read at all right now.
        """
        expected = 1
        prev_hash = _GENESIS_HASH
        versions: dict[str, int] = {}
        with self._connect() as connection:
            # Text edited into invalid UTF-8 must fail the hash, not the read.
            connection.text_factory = lambda raw: raw.decode("utf-8", "surrogateescape")
            try:
                rows = connection.execute(
                    "SELECT seq, proposal_id, version, type, payload_hash, created_at,"
                    " prev_hash, hash FROM events ORDER BY seq"
                )
                for row in rows:
                    seq, proposal_id, version, *texts = row
                    if not (
                        type(seq) is int
                        and type(version) is int
                        and all(type(text) is str for text in (proposal_id, *texts))
                    ):
                        return expected
                    event_type, payload_hash, created_at, stored_prev, stored_hash = texts
                    if (
                        seq != expected
                        or version != versions.get(proposal_id, 0) + 1
                        or stored_prev != prev_hash
                        or stored_hash
                        != _chain_hash(
                            seq=seq,
                            proposal_id=proposal_id,
                            version=version,
                            type=event_type,
                            payload_hash=payload_hash,
                            created_at=created_at,
                            prev_hash=stored_prev,
                        )
                    ):
                        return expected
                    versions[proposal_id] = version
                    prev_hash = stored_hash
                    expected += 1
            except sqlite3.Error as error:
                if _primary_code(error) in _DAMAGE_CODES:
                    return expected
                raise
        return None

    def _initialize(self) -> None:
        connection = _open(f"{self._uri}?mode=rwc")
        try:
            # Check before any write, so a file that is refused is left as it was.
            if _schema_version(connection) == _SCHEMA_VERSION:
                _enable_wal(connection)
                return
            _enable_wal(connection)
            connection.execute("BEGIN IMMEDIATE")
            if _schema_version(connection) == 0:  # another opener may have won
                for statement in _SCHEMA:
                    connection.execute(statement)
            connection.execute("COMMIT")
        finally:
            connection.close()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """A connection to the existing file, with SQLite errors wrapped."""
        try:
            connection = _open(f"{self._uri}?mode=rw")  # never recreate a removed file
            try:
                yield connection
            finally:
                connection.close()  # rolls back anything not committed
        except sqlite3.Error as error:
            raise EventStoreError(f"event log failed: {error}") from error

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """One write transaction, holding the write lock before anything is read."""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.execute("COMMIT")


def _open(uri: str) -> sqlite3.Connection:
    return sqlite3.connect(uri, uri=True, timeout=_TIMEOUT_SECONDS, isolation_level=None)


def _primary_code(error: sqlite3.Error) -> int:
    # Errors raised by the Python module itself carry no SQLite code.
    return getattr(error, "sqlite_errorcode", sqlite3.SQLITE_ERROR) & 0xFF


def _schema_version(connection: sqlite3.Connection) -> int:
    """0 for an empty database or the current version. Anything else is refused.

    A current version file that lacks the index or a trigger is refused too.
    """
    # One statement, so the version and the objects come from the same snapshot.
    rows = connection.execute(
        "SELECT user_version, type, name FROM pragma_user_version LEFT JOIN sqlite_master"
    ).fetchall()
    version = rows[0][0]
    objects = {(kind, name) for _, kind, name in rows if name is not None}
    if version == 0 and not objects:
        return version
    if version != _SCHEMA_VERSION:
        raise EventStoreError(f"not an event log this version can use (schema version {version})")
    missing = _REQUIRED_OBJECTS - objects
    if missing:
        names = ", ".join(sorted(name for _, name in missing))
        raise EventStoreError(f"the event log is damaged: missing {names}")
    return version


def _enable_wal(connection: sqlite3.Connection) -> None:
    mode = connection.execute("PRAGMA journal_mode=WAL").fetchone()[0]
    if mode != "wal":
        raise EventStoreError(f"the event log needs WAL, but SQLite kept {mode!r}")


def _current_version(connection: sqlite3.Connection, proposal_id: str) -> int:
    version = connection.execute(
        "SELECT COALESCE(MAX(version), 0) FROM events WHERE proposal_id = ?", (proposal_id,)
    ).fetchone()[0]
    if type(version) is not int:
        raise EventStoreError("the event log is damaged: a version is not an integer")
    return version


def _insert(
    connection: sqlite3.Connection,
    proposal_id: str,
    version: int,
    type: EventType,
    payload_hash: str,
) -> ProposalEvent:
    """Chain one event onto the last one. The caller holds the write lock."""
    last = connection.execute("SELECT seq, hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
    last_seq, prev_hash = last or (0, _GENESIS_HASH)
    if not isinstance(prev_hash, str):
        raise EventStoreError("the event log is damaged: a hash is not text")
    fields = {
        "seq": last_seq + 1,
        "proposal_id": proposal_id,
        "version": version,
        "type": type,
        "payload_hash": payload_hash,
        "created_at": datetime.now(UTC).isoformat(),
        "prev_hash": prev_hash,
    }
    event = ProposalEvent(**fields, hash=_chain_hash(**fields))  # validates before the insert
    connection.execute(
        "INSERT INTO events (seq, proposal_id, version, type, payload_hash, created_at,"
        " prev_hash, hash) VALUES (:seq, :proposal_id, :version, :type, :payload_hash,"
        " :created_at, :prev_hash, :hash)",
        event.model_dump(),
    )
    return event


def _chain_hash(**fields: int | str) -> str:
    """SHA-256 of the canonical JSON of every field but ``hash``."""
    canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()
