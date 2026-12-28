"""What an approval would send to Home Assistant, and the digest that binds it.

Pure and deterministic: no I/O. The digest is a plain SHA-256 with no key, so it
detects a change between what was shown and what would be sent. It does not
prove who approved anything.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import NamedTuple

from energy_advisor.engine.proposals import AutomationProposal

# Slots per proposal. It may grow later, never shrink: cleanup and removal visit
# every slot, so a smaller value would leave earlier automations behind. Ids end
# in one digit, so 9 is the ceiling.
MAX_AUTOMATIONS = 2


class AutomationWrite(NamedTuple):
    """One automation config and the id it is stored under."""

    config_id: str
    config: dict[str, object]


def config_ids(proposal_id: str) -> tuple[str, ...]:
    """The config id of every slot of ``proposal_id``, used or not."""
    prefix = hashlib.sha256(proposal_id.encode("utf-8")).hexdigest()[:16]
    return tuple(f"xalet_energy_{prefix}_{slot}" for slot in range(1, MAX_AUTOMATIONS + 1))


def planned_writes(proposal: AutomationProposal) -> tuple[AutomationWrite, ...]:
    """The exact configs for ``proposal``, in the order of its automations.

    Raises ``ValueError`` when there are more automations than slots.
    """
    count = len(proposal.automations)
    if count > MAX_AUTOMATIONS:
        raise ValueError(f"{count} automations, at most {MAX_AUTOMATIONS} are allowed")
    return tuple(
        AutomationWrite(config_id, spec.to_ha_dict())
        for config_id, spec in zip(config_ids(proposal.id), proposal.automations, strict=False)
    )


def approval_digest(writes: Sequence[AutomationWrite]) -> str:
    """SHA-256 hex digest of the ids and full configs, wording included, in order."""
    canonical = json.dumps(
        [{"config_id": item.config_id, "config": item.config} for item in writes],
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
