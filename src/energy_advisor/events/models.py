"""Typed rows of the event log. Ids, hashes and times only: never names or payloads."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

EventType = Literal["proposal_created"]  # PR 3 adds the others with their callers


class ProposalEvent(BaseModel):
    """One stored event. ``hash`` covers every other field, including ``prev_hash``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seq: int  # global, 1..n
    proposal_id: str
    version: int  # per proposal, 1..n
    type: EventType
    payload_hash: str
    created_at: str  # UTC, ISO 8601
    prev_hash: str
    hash: str
