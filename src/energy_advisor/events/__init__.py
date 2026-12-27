"""Append-only event log with optimistic concurrency and a hash-chained audit trail.

This package imports nothing else from ``energy_advisor``.
"""

from energy_advisor.events.models import EventType, ProposalEvent
from energy_advisor.events.store import EventStore, EventStoreError, VersionConflictError

__all__ = [
    "EventStore",
    "EventStoreError",
    "EventType",
    "ProposalEvent",
    "VersionConflictError",
]
