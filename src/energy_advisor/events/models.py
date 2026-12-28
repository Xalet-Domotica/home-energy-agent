"""Typed rows of the event log. Ids, hashes and times only: never names or payloads."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

EventType = Literal[
    "proposal_created",
    "proposal_approved",
    "proposal_rejected",
    "automation_applied",
    "automation_apply_failed",
    "automation_rollback_failed",
    "automation_disabled",
    "automation_removed",
]


class ProposalEvent(BaseModel):
    """One stored event. ``hash`` covers every other field, including ``prev_hash``.

    What ``payload_hash`` holds depends on ``type``: the proposal's content hash for
    ``proposal_created`` and ``proposal_rejected``, the approval digest for every other type.
    It is empty when an automation without a logged approval is removed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    seq: int  # global, 1..n
    proposal_id: str
    version: int  # per proposal, 1..n
    type: EventType
    payload_hash: str
    created_at: str  # UTC, ISO 8601
    prev_hash: str
    hash: str
