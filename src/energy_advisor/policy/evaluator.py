"""Pure authorization check of one proposal against a :class:`Policy`.

Domain invariants, such as safe setpoints and live entities, belong to
``energy_advisor.constraints``.
"""

from __future__ import annotations

from fnmatch import fnmatchcase
from typing import TYPE_CHECKING

from energy_advisor.policy.schema import Policy, PolicyDecision, PolicyReason

if TYPE_CHECKING:
    # Type hints only: importing this module must not load the engine.
    from energy_advisor.engine.proposals import Proposal


def evaluate(proposal: Proposal, policy: Policy) -> PolicyDecision:
    """Decide what may happen with ``proposal``.

    One disallowed action blocks the whole proposal. Reasons are listed once
    each, in the order of the proposal's actions.
    """
    if proposal.kind == "manual":
        return PolicyDecision(outcome="read_only")

    reasons: list[PolicyReason] = []
    for spec in proposal.automations:
        for item in spec.actions:
            if item.action not in policy.allowed_actions:
                reasons.append(PolicyReason(code="action_not_allowed", subject=item.action))
            if _is_protected(item.entity_id, policy.protected_entities):
                reasons.append(PolicyReason(code="entity_protected", subject=item.entity_id))
    if reasons:
        return PolicyDecision(outcome="blocked", reasons=tuple(dict.fromkeys(reasons)))
    if policy.allow_automation_apply:
        return PolicyDecision(outcome="approval_required")
    return PolicyDecision(
        outcome="proposal_only",
        reasons=(PolicyReason(code="automation_apply_disabled"),),
    )


def _is_protected(entity_id: str, patterns: tuple[str, ...]) -> bool:
    # fnmatchcase, not fnmatch: fnmatch folds case on some platforms.
    return any(fnmatchcase(entity_id, pattern) for pattern in patterns)
