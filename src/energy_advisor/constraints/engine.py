"""Deterministic safety and comfort limits. No network I/O and no model calls.

:func:`run_constraints` is the only way to run the checks, so none can be skipped.

No result reports what cannot be verified as ``pass``: it is ``unknown`` or ``fail``.
The verdict is ``blocked`` on any ``fail``, else ``unverified`` on any ``unknown``,
else ``allowed``. A caller that applies anything must require ``allowed``, and must
call :func:`run_constraints` itself.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, computed_field

if TYPE_CHECKING:
    # Type hints only: ``inventory`` loads ``ha_client``, and ``engine.proposals``
    # imports this module.
    from energy_advisor.engine.proposals import AutomationAction, Proposal
    from energy_advisor.inventory.models import HomeInventory, InventoryEntity

# Accepted climate setpoints, edges included. This also rejects Fahrenheit homes.
SAFE_SETPOINT_MIN = 16.0
SAFE_SETPOINT_MAX = 28.0


class ConstraintResult(BaseModel):
    """What one check found for one entity.

    ``not_in_inventory`` does not mean Home Assistant lacks the entity: the privacy
    filter and the classifier both leave entities out.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    check: Literal["entity_available", "setpoint_bounds", "automation_conflict"]
    status: Literal["pass", "warn", "fail", "unknown"]
    code: Literal[
        "ok",
        "inventory_unavailable",
        "not_in_inventory",
        "not_reporting",
        "setpoint_out_of_range",
        "none_found",
        "related_automations",
        "related_unavailable",
    ]
    entity_id: str
    # Related automations that are in the inventory. ``related_total`` counts all of them.
    related: tuple[str, ...] = ()
    related_total: int = 0


class ConstraintReport(BaseModel):
    """All results for one proposal. The verdict follows from them and cannot be set."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    results: tuple[ConstraintResult, ...] = ()

    @computed_field
    @property
    def verdict(self) -> Literal["allowed", "blocked", "unverified"]:
        """``blocked`` if a check failed, else ``unverified`` if one could not be made.

        ``allowed`` means no check on the report failed or was unknown. Warnings
        are allowed. A report with no results, as for a manual proposal, had
        nothing to check.
        """
        statuses = {item.status for item in self.results}
        if "fail" in statuses:
            return "blocked"
        return "unverified" if "unknown" in statuses else "allowed"


def run_constraints(
    proposal: Proposal,
    *,
    inventory: HomeInventory | None,
    related: Mapping[str, tuple[str, ...]],
) -> ConstraintReport:
    """Run every check on what the automations of ``proposal`` refer to.

    ``inventory=None`` means the home was not scanned. In ``related``, a missing
    entity was not searched and ``()`` means no related automation was found.

    Results are ordered by check, then by entity id: availability of each condition
    and action entity, then setpoints and related automations of action targets.
    A manual proposal has no results. An automation proposal with no automations
    raises ``ValueError``, because an empty report would allow it.
    """
    specs = proposal.automations
    if not specs:
        if proposal.kind != "manual":
            raise ValueError("an automation proposal without automations cannot be checked")
        return ConstraintReport()

    actions = tuple(item for spec in specs for item in spec.actions)
    targets = sorted({item.entity_id for item in actions})
    referenced = sorted({*targets, *(item.entity_id for spec in specs for item in spec.conditions)})
    entities = None if inventory is None else {item.entity_id: item for item in inventory.entities}
    return ConstraintReport(
        results=(
            *(_check_available(entity_id, entities) for entity_id in referenced),
            *_check_setpoints(actions),
            *(_check_conflicts(entity_id, related, entities) for entity_id in targets),
        )
    )


def _check_available(
    entity_id: str, entities: Mapping[str, InventoryEntity] | None
) -> ConstraintResult:
    if entities is None:
        status, code = "unknown", "inventory_unavailable"
    elif entity_id not in entities:
        status, code = "fail", "not_in_inventory"
    elif not entities[entity_id].available:
        status, code = "fail", "not_reporting"
    else:
        status, code = "pass", "ok"
    return ConstraintResult(check="entity_available", status=status, code=code, entity_id=entity_id)


def _check_setpoints(actions: Sequence[AutomationAction]) -> tuple[ConstraintResult, ...]:
    """One result per entity with a setpoint. Every one of its temperatures must be safe."""
    safe: dict[str, bool] = {}
    for item in actions:
        value = item.temperature
        if value is None and item.action != "climate.set_temperature":
            continue
        # A missing or NaN temperature is not within the bounds.
        within = value is not None and SAFE_SETPOINT_MIN <= value <= SAFE_SETPOINT_MAX
        safe[item.entity_id] = safe.get(item.entity_id, True) and within
    return tuple(
        ConstraintResult(
            check="setpoint_bounds",
            status="pass" if within else "fail",
            code="ok" if within else "setpoint_out_of_range",
            entity_id=entity_id,
        )
        for entity_id, within in sorted(safe.items())
    )


def _check_conflicts(
    entity_id: str,
    related: Mapping[str, tuple[str, ...]],
    entities: Mapping[str, InventoryEntity] | None,
) -> ConstraintResult:
    found = related.get(entity_id)
    if found is None:
        return ConstraintResult(
            check="automation_conflict",
            status="unknown",
            code="related_unavailable",
            entity_id=entity_id,
        )
    ids = sorted(set(found))
    if not ids:
        return ConstraintResult(
            check="automation_conflict", status="pass", code="none_found", entity_id=entity_id
        )
    # Only ids that passed the privacy filter are named. An automation that is not
    # reporting is named too: it can come back.
    known = entities or {}
    return ConstraintResult(
        check="automation_conflict",
        status="warn",
        code="related_automations",
        entity_id=entity_id,
        related=tuple(item for item in ids if item in known and known[item].domain == "automation"),
        related_total=len(ids),
    )
