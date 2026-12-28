"""The action gateway: the only code that changes automations in Home Assistant.

An approval is checked against the log, the policy, the constraints and the digest,
then claimed in the log before anything is written. An apply that fails is rolled
back. One that cannot be logged, or is cut off, reads as ``interrupted``.

Disable and remove need only the proposal id and work with applying turned off. They
write first and log only what Home Assistant confirms, so a failure changes no state.
They are the way out of trouble, so a broken hash chain does not block them, and remove
deletes even when the log cannot be read.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Literal, get_args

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

ProposalAction = Literal["approve", "reject", "disable", "remove"]

_STATE_AFTER: dict[EventType, ProposalState] = {
    "automation_applied": "applied",
    "automation_disabled": "disabled",
    "automation_apply_failed": "failed",
    "automation_rollback_failed": "cleanup_needed",
    "automation_removed": "removed",
}
_APPROVABLE: frozenset[ProposalState] = frozenset({"pending", "rejected", "failed", "removed"})
_REJECTABLE: frozenset[ProposalState] = frozenset({"pending", "failed", "removed"})
_DISABLABLE: frozenset[ProposalState] = frozenset({"applied"})
_REMOVABLE: frozenset[ProposalState] = frozenset(
    {"interrupted", "applied", "disabled", "cleanup_needed"}
)
# Wider than what a card offers: an orphan, left by a lost log or a late write, must
# always be removable.
_REMOVE_ACCEPTED: frozenset[ProposalState] = frozenset(get_args(ProposalState)) - {"applying"}

_ALLOWED_IN: tuple[tuple[ProposalAction, frozenset[ProposalState]], ...] = (
    ("approve", _APPROVABLE),
    ("reject", _REJECTABLE),
    ("disable", _DISABLABLE),
    ("remove", _REMOVABLE),
)

_POLL_SECONDS = 0.1
# The only answers to a POST that show Home Assistant did not carry it out. After any
# other, such as a proxy's, the write may still land.
_DEFINITE_FAILURES = frozenset({400, 401, 403, 404, 405, 500})
_APPEND_ATTEMPTS = 5

# One approval at a time in this process, and the proposals being applied right now.
_LOCK = threading.Lock()
_IN_FLIGHT: set[str] = set()


class GatewayRefused(RuntimeError):
    """The action was not done and nothing was logged.

    ``approve`` and ``reject`` raise it before changing anything. ``disable`` and
    ``remove`` also raise it when Home Assistant fails part way.
    """

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.code = code


class _UnknownWrite(Exception):
    """A ``POST`` failed without a definite answer, so it may still be carried out."""

    def __init__(self, config_id: str) -> None:
        super().__init__(config_id)
        self.config_id = config_id


class _LoadedDisabled(Exception):
    """A new automation loaded off while others were still to be written."""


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


def allowed_actions(state: ProposalState) -> tuple[ProposalAction, ...]:
    """What a card offers in ``state``.

    ``approve`` also has to pass the policy, the constraints and the digest.
    :meth:`ActionGateway.remove` accepts more: every state but ``applying``.
    """
    return tuple(action for action, states in _ALLOWED_IN if state in states)


class ActionGateway:
    """Carries out decisions on proposals. ``writer_factory`` is called once per action."""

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
            self._check_log(proposal.id, expected_version, _APPROVABLE, payload_hash(proposal))
            writes = self._check_proposal(proposal, digest, inventory, related)
            writer = self._open_writer()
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

    def reject(self, proposal: AutomationProposal, *, expected_version: int) -> GatewayResult:
        """Log that ``proposal``, as it is now, is not wanted. Home Assistant is not touched."""
        with _LOCK:
            current = payload_hash(proposal)
            self._check_log(proposal.id, expected_version, _REJECTABLE, current)
            try:
                event = self._store.append(
                    proposal_id=proposal.id,
                    type="proposal_rejected",
                    payload_hash=current,
                    expected_version=expected_version,
                )
            except VersionConflictError as error:
                raise GatewayRefused("stale_version") from error
            except EventStoreError as error:
                raise GatewayRefused("log_unavailable") from error
            return GatewayResult(state="rejected", version=event.version, code="rejected")

    def disable(self, proposal_id: str, *, expected_version: int) -> GatewayResult:
        """Turn off the applied automations, first to last, and confirm each one.

        Raises :class:`GatewayRefused` with ``automation_not_found`` when none is
        loaded, which leaves ``remove`` to clear the proposal.
        """
        with _LOCK:
            state, events = self._check_log(
                proposal_id, expected_version, _DISABLABLE, require_chain=False
            )
            writer = self._open_writer()
            try:
                self._turn_off_all(writer, proposal_id)
            except GatewayRefused:
                raise
            except Exception as error:
                _LOGGER.warning("disable failed: %s", type(error).__name__)
                raise GatewayRefused("disable_failed") from error
            finally:
                writer.close()
            return self._finish("automation_disabled", proposal_id, events, state, expected_version)

    def remove(self, proposal_id: str, *, expected_version: int) -> GatewayResult:
        """Delete the automations. Ones that are already gone count as removed.

        Accepted in every state but ``applying``. If the log cannot be read, the state
        and version go unchecked and the result says ``outcome_not_logged``.
        """
        with _LOCK:
            events: tuple[ProposalEvent, ...] | None = None
            try:
                state, events = self._check_log(
                    proposal_id, expected_version, _REMOVE_ACCEPTED, require_chain=False
                )
            except GatewayRefused as error:
                if error.code != "log_unavailable":
                    raise
            writer = self._open_writer()
            try:
                if not _clean_up(writer, proposal_id, None, self._confirm_timeout):
                    raise GatewayRefused("remove_failed")
            finally:
                writer.close()
            if events is None:
                return GatewayResult(
                    state="removed", version=expected_version, code="outcome_not_logged"
                )
            return self._finish("automation_removed", proposal_id, events, state, expected_version)

    def _check_log(
        self,
        proposal_id: str,
        expected_version: int,
        allowed: frozenset[ProposalState],
        current_hash: str | None = None,
        *,
        require_chain: bool = True,
    ) -> tuple[ProposalState, tuple[ProposalEvent, ...]]:
        """Require a readable log, an allowed state and the version the caller read.

        ``require_chain`` also requires an intact hash chain.
        """
        try:
            if require_chain and self._store.verify_chain() is not None:
                raise GatewayRefused("log_broken")
            events = self._store.events(proposal_id)
        except EventStoreError as error:
            raise GatewayRefused("log_unavailable") from error
        # Only called under the lock, so nothing is in flight.
        state = proposal_state(events, payload_hash=current_hash, in_flight=False)
        if state not in allowed:
            raise GatewayRefused("state_not_allowed", f"not allowed while {state}")
        if (events[-1].version if events else 0) != expected_version:
            raise GatewayRefused("stale_version")
        return state, events

    def _open_writer(self) -> AutomationWriter:
        try:
            return self._writer_factory()
        except ValueError as error:
            raise GatewayRefused("ha_unavailable") from error

    def _turn_off_all(self, writer: AutomationWriter, proposal_id: str) -> None:
        """Turn off slot by slot, so a later one never goes off while an earlier one is on."""
        slots = config_ids(proposal_id)
        loaded = [writer.find_automation(config_id) is not None for config_id in slots]
        if not any(loaded):
            if any(writer.read_config(config_id) is not None for config_id in slots):
                raise HomeAssistantError("a stored automation is not loaded")
            raise GatewayRefused("automation_not_found")
        for config_id, found in zip(slots, loaded, strict=True):
            if not found:
                # A stored automation without a readable state cannot be confirmed off.
                if writer.read_config(config_id) is not None:
                    raise HomeAssistantError("a stored automation is not loaded")
                continue
            writer.turn_off(config_id)
            deadline = time.monotonic() + self._confirm_timeout
            while (now := writer.find_automation(config_id)) is None or now.enabled:
                if time.monotonic() >= deadline:
                    raise HomeAssistantError("the automation did not turn off")
                time.sleep(_POLL_SECONDS)

    def _finish(
        self,
        outcome: EventType,
        proposal_id: str,
        events: Sequence[ProposalEvent],
        state: ProposalState,
        version: int,
    ) -> GatewayResult:
        """Log a confirmed rollback. If that fails, the state stays and it can be repeated."""
        # The approval digest, or nothing for an orphan that was never approved here.
        digest = next(
            (
                item.payload_hash
                for item in reversed(events)
                if item.type not in ("proposal_created", "proposal_rejected")
            ),
            "",
        )
        logged = self._log_outcome(outcome, proposal_id, digest, version)
        if logged is None:
            return GatewayResult(state=state, version=version, code="outcome_not_logged")
        done = _STATE_AFTER[outcome]
        return GatewayResult(state=done, version=logged.version, code=done)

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
            disabled = isinstance(error, _LoadedDisabled)
            unknown = error.config_id if isinstance(error, _UnknownWrite) else None
            cause = error if unknown is None else error.__cause__
            _LOGGER.warning("apply failed: %s", type(cause).__name__)
            # A write that may still land is never reported as cleaned up.
            if _clean_up(writer, proposal_id, unknown, self._confirm_timeout) and unknown is None:
                outcome: EventType = "automation_apply_failed"
                code = "loaded_disabled" if disabled else "apply_failed"
            else:
                outcome, code = "automation_rollback_failed", "rollback_failed"
        else:
            outcome, code = "automation_applied", "applied"

        logged = self._log_outcome(outcome, proposal_id, claim.payload_hash, claim.version)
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
        """Write last first and wait for each to load.

        One that loads off stops the apply, unless it was the last to be written:
        then the result is ``False``.
        """
        enabled = True
        for position, write in enumerate(reversed(writes), start=1):
            try:
                writer.write_config(write.config_id, write.config)
            except HomeAssistantWriteError as error:
                if error.status not in _DEFINITE_FAILURES:
                    raise _UnknownWrite(write.config_id) from error
                raise
            except Exception as error:
                raise _UnknownWrite(write.config_id) from error
            deadline = time.monotonic() + self._confirm_timeout
            while (found := writer.find_automation(write.config_id)) is None:
                if time.monotonic() >= deadline:
                    raise HomeAssistantError("the new automation did not load")
                time.sleep(_POLL_SECONDS)
            if not found.enabled and position < len(writes):
                raise _LoadedDisabled
            enabled = found.enabled
        return enabled

    def _log_outcome(
        self, outcome: EventType, proposal_id: str, digest: str, version: int
    ) -> ProposalEvent | None:
        """Append the outcome of what started at ``version``, or ``None`` if that is not possible.

        An analysis may add ``proposal_created`` meanwhile. Only such rows are skipped over.
        """
        expected = version
        try:
            for _ in range(_APPEND_ATTEMPTS):
                try:
                    return self._store.append(
                        proposal_id=proposal_id,
                        type=outcome,
                        payload_hash=digest,
                        expected_version=expected,
                    )
                except VersionConflictError:
                    events = self._store.events(proposal_id)
                    if any(
                        item.version > version and item.type != "proposal_created"
                        for item in events
                    ):
                        break
                    expected = events[-1].version
        except Exception as error:
            _LOGGER.warning("outcome not logged: %s", type(error).__name__)
        return None


def _clean_up(
    writer: AutomationWriter, proposal_id: str, unknown: str | None, timeout: float
) -> bool:
    """Delete the slots first to last. ``True`` only if all are then confirmed absent.

    Absent means no stored config and no loaded automation, within ``timeout`` per slot.
    The last slot is the safe half. Deletion stops at the first slot that is not
    confirmed absent, so the safe half is never removed while a risky one may remain.
    ``unknown`` is a slot whose ``POST`` may still land: finding nothing to delete
    there confirms nothing.
    """
    for config_id in config_ids(proposal_id):
        try:
            deleted = _delete(writer, config_id)
            deadline = time.monotonic() + timeout
            while (
                writer.read_config(config_id) is not None
                or writer.find_automation(config_id) is not None
            ):
                if time.monotonic() >= deadline:
                    return False
                time.sleep(_POLL_SECONDS)
        except Exception as error:
            _LOGGER.warning("cleanup not confirmed: %s", type(error).__name__)
            return False
        if config_id == unknown and not deleted:
            return False
    return True


def _delete(writer: AutomationWriter, config_id: str) -> bool:
    """``False`` if Home Assistant says there was nothing to delete. Other failures raise."""
    try:
        writer.delete_config(config_id)
    except HomeAssistantWriteError as error:
        if error.status not in (400, 404):
            raise
        return False
    return True
