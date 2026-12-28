"""The action gateway: the only code that changes automations in Home Assistant.

An approval is checked against the log, the policy, the constraints and the digest,
then claimed in the log before anything is written. An apply that fails is rolled
back. One that cannot be logged, or is cut off, reads as ``interrupted``.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from energy_advisor.constraints.engine import run_constraints
from energy_advisor.engine.proposals import AutomationProposal, payload_hash
from energy_advisor.events import (
    EventStore,
    EventStoreError,
    EventType,
    ProposalEvent,
    VersionConflictError,
)
from energy_advisor.gateway.digest import (
    AutomationWrite,
    approval_digest,
    config_ids,
    planned_writes,
)
from energy_advisor.ha_client import (
    AutomationWriter,
    HomeAssistantError,
    HomeAssistantWriteError,
)
from energy_advisor.inventory.models import HomeInventory
from energy_advisor.policy import Policy, evaluate

_LOGGER = logging.getLogger(__name__)

ProposalState = Literal[
    "pending",
    "rejected",
    "applying",
    "interrupted",
    "applied",
    "disabled",
    "failed",
    "cleanup_needed",
    "removed",
]

_STATE_AFTER: dict[EventType, ProposalState] = {
    "automation_applied": "applied",
    "automation_disabled": "disabled",
    "automation_apply_failed": "failed",
    "automation_rollback_failed": "cleanup_needed",
    "automation_removed": "removed",
}
_APPROVABLE: frozenset[ProposalState] = frozenset({"pending", "rejected", "failed", "removed"})

_POLL_SECONDS = 0.1
# A proxy answering for Home Assistant: the request may still be carried out. A plain
# 500 is Home Assistant's own answer, so it counts as a known failure.
_PROXY_ERRORS = frozenset({502, 503, 504})
_APPEND_ATTEMPTS = 5

# One approval at a time in this process, and the proposals being applied right now.
_LOCK = threading.Lock()
_IN_FLIGHT: set[str] = set()


class GatewayRefused(RuntimeError):
    """The gateway did not start the action: nothing was created or claimed."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.code = code


class _UnknownWrite(Exception):
    """A ``POST`` failed without an answer from Home Assistant, which may still carry it out."""

    def __init__(self, config_id: str) -> None:
        super().__init__(config_id)
        self.config_id = config_id


class GatewayResult(BaseModel):
    """Where a proposal stands after an action that was started.

    ``enabled`` is ``False`` when a new automation is loaded but off.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    state: ProposalState
    version: int
    code: str
    enabled: bool | None = None


def proposal_state(
    events: Sequence[ProposalEvent], *, payload_hash: str | None, in_flight: bool
) -> ProposalState:
    """The state of one proposal from its events, in log order.

    ``payload_hash`` is the current content hash, or ``None`` without a current
    proposal. A rejection holds only while the hash is unchanged.
    """
    last = next((item for item in reversed(events) if item.type != "proposal_created"), None)
    if last is None:
        return "pending"
    if last.type == "proposal_rejected":
        return "rejected" if last.payload_hash == payload_hash else "pending"
    if last.type == "proposal_approved":
        return "applying" if in_flight else "interrupted"
    return _STATE_AFTER[last.type]


class ActionGateway:
    """Applies approved proposals. ``writer_factory`` is called once per action."""

    def __init__(
        self,
        store: EventStore,
        policy: Policy,
        *,
        writer_factory: Callable[[], AutomationWriter] = AutomationWriter.from_env,
        confirm_timeout: float = 5.0,
    ) -> None:
        self._store = store
        self._policy = policy
        self._writer_factory = writer_factory
        self._confirm_timeout = confirm_timeout

    def in_flight(self, proposal_id: str) -> bool:
        """Whether this process is applying the proposal now."""
        return proposal_id in _IN_FLIGHT

    def approve(
        self,
        proposal: AutomationProposal,
        *,
        digest: str,
        expected_version: int,
        inventory: HomeInventory | None,
        related: Mapping[str, tuple[str, ...]],
    ) -> GatewayResult:
        """Create the automations of ``proposal`` exactly as ``digest`` describes them.

        Raises :class:`GatewayRefused` when nothing was started. After the claim,
        failures are reported in the result.
        """
        with _LOCK:
            self._check_log(proposal, expected_version)
            writes = self._check_proposal(proposal, digest, inventory, related)
            try:
                writer = self._writer_factory()
            except ValueError as error:
                raise GatewayRefused("ha_unavailable") from error
            try:
                self._preflight(writer, proposal.id)
                _IN_FLIGHT.add(proposal.id)
                try:
                    claim = self._claim(proposal.id, digest, expected_version)
                    return self._apply(writer, proposal.id, writes, claim)
                finally:
                    _IN_FLIGHT.discard(proposal.id)
            finally:
                writer.close()

    def _check_log(self, proposal: AutomationProposal, expected_version: int) -> None:
        try:
            if self._store.verify_chain() is not None:
                raise GatewayRefused("log_broken")
            events = self._store.events(proposal.id)
        except EventStoreError as error:
            raise GatewayRefused("log_unavailable") from error
        state = proposal_state(events, payload_hash=payload_hash(proposal), in_flight=False)
        if state not in _APPROVABLE:
            raise GatewayRefused("state_not_allowed", f"cannot approve while {state}")
        if (events[-1].version if events else 0) != expected_version:
            raise GatewayRefused("stale_version")

    def _check_proposal(
        self,
        proposal: AutomationProposal,
        digest: str,
        inventory: HomeInventory | None,
        related: Mapping[str, tuple[str, ...]],
    ) -> tuple[AutomationWrite, ...]:
        if evaluate(proposal, self._policy).outcome != "approval_required":
            raise GatewayRefused("policy_refused")
        verdict = run_constraints(proposal, inventory=inventory, related=related).verdict
        if verdict != "allowed":
            raise GatewayRefused(f"constraints_{verdict}")
        try:
            writes = planned_writes(proposal)
        except ValueError as error:
            raise GatewayRefused("too_many_automations") from error
        if approval_digest(writes) != digest:
            raise GatewayRefused("digest_mismatch")
        return writes

    def _preflight(self, writer: AutomationWriter, proposal_id: str) -> None:
        """Require every slot to be free and Home Assistant to allow a rollback."""
        slots = config_ids(proposal_id)
        try:
            if any(writer.read_config(config_id) is not None for config_id in slots):
                raise GatewayRefused("automation_exists")
        except HomeAssistantError as error:
            raise GatewayRefused("ha_unavailable") from error
        # Deleting an absent id shows whether DELETE works, before there is anything to undo.
        try:
            writer.delete_config(slots[0])
        except HomeAssistantWriteError as error:
            if error.status in (400, 404):
                return
            raise GatewayRefused("rollback_unavailable") from error
        except HomeAssistantError as error:
            raise GatewayRefused("rollback_unavailable") from error
        raise GatewayRefused("rollback_unavailable")

    def _claim(self, proposal_id: str, digest: str, expected_version: int) -> ProposalEvent:
        try:
            return self._store.append(
                proposal_id=proposal_id,
                type="proposal_approved",
                payload_hash=digest,
                expected_version=expected_version,
            )
        except VersionConflictError as error:
            raise GatewayRefused("stale_version") from error
        except EventStoreError as error:
            raise GatewayRefused("log_unavailable") from error

    def _apply(
        self,
        writer: AutomationWriter,
        proposal_id: str,
        writes: Sequence[AutomationWrite],
        claim: ProposalEvent,
    ) -> GatewayResult:
        enabled: bool | None = None
        try:
            enabled = self._create(writer, writes)
        except Exception as error:  # anything at all must lead to the cleanup
            unknown = error.config_id if isinstance(error, _UnknownWrite) else None
            cause = error if unknown is None else error.__cause__
            _LOGGER.warning("apply failed: %s", type(cause).__name__)
            # A write that may still land is never reported as cleaned up.
            if _clean_up(writer, proposal_id, unknown) and unknown is None:
                outcome: EventType = "automation_apply_failed"
                code = "apply_failed"
            else:
                outcome, code = "automation_rollback_failed", "rollback_failed"
        else:
            outcome, code = "automation_applied", "applied"

        logged = self._log_outcome(outcome, claim)
        if logged is None:
            return GatewayResult(
                state="interrupted",
                version=claim.version,
                code="outcome_not_logged",
                enabled=enabled,
            )
        return GatewayResult(
            state=_STATE_AFTER[outcome], version=logged.version, code=code, enabled=enabled
        )

    def _create(self, writer: AutomationWriter, writes: Sequence[AutomationWrite]) -> bool:
        """Write last first and wait for each to load. ``False`` if any is off."""
        enabled = True
        for write in reversed(writes):
            try:
                writer.write_config(write.config_id, write.config)
            except HomeAssistantWriteError as error:
                if error.status is None or error.status in _PROXY_ERRORS:
                    raise _UnknownWrite(write.config_id) from error
                raise
            except Exception as error:
                raise _UnknownWrite(write.config_id) from error
            deadline = time.monotonic() + self._confirm_timeout
            while (found := writer.find_automation(write.config_id)) is None:
                if time.monotonic() >= deadline:
                    raise HomeAssistantError("the new automation did not load")
                time.sleep(_POLL_SECONDS)
            enabled = enabled and found.enabled
        return enabled

    def _log_outcome(self, outcome: EventType, claim: ProposalEvent) -> ProposalEvent | None:
        """Append the outcome after the claim, or ``None`` if that is not possible.

        An analysis may add ``proposal_created`` meanwhile. Only such rows are skipped over.
        """
        expected = claim.version
        try:
            for _ in range(_APPEND_ATTEMPTS):
                try:
                    return self._store.append(
                        proposal_id=claim.proposal_id,
                        type=outcome,
                        payload_hash=claim.payload_hash,
                        expected_version=expected,
                    )
                except VersionConflictError:
                    events = self._store.events(claim.proposal_id)
                    if any(
                        item.version > claim.version and item.type != "proposal_created"
                        for item in events
                    ):
                        break
                    expected = events[-1].version
        except Exception as error:
            _LOGGER.warning("outcome not logged: %s", type(error).__name__)
        return None


def _clean_up(writer: AutomationWriter, proposal_id: str, unknown: str | None) -> bool:
    """Delete the slots first to last. ``True`` only if all are then confirmed absent.

    The last slot is the safe half. Deletion stops at the first slot that is not
    confirmed absent, so the safe half is never removed while a risky one may remain.
    ``unknown`` is a slot whose ``POST`` may still land: finding nothing to delete
    there confirms nothing.
    """
    for config_id in config_ids(proposal_id):
        deleted = False
        try:
            writer.delete_config(config_id)
            deleted = True
        except Exception as error:  # an absent slot fails too; the read below decides
            _LOGGER.debug("cleanup delete failed: %s", type(error).__name__)
        try:
            absent = writer.read_config(config_id) is None
        except Exception as error:
            _LOGGER.warning("cleanup not confirmed: %s", type(error).__name__)
            return False
        if not absent or (config_id == unknown and not deleted):
            return False
    return True
