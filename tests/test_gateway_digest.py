"""Planned Home Assistant writes and the approval digest."""

import hashlib
import re
from typing import Any

import pytest
import yaml

from energy_advisor.engine.proposals import (
    AutomationAction,
    AutomationProposal,
    AutomationSpec,
    AutomationTrigger,
    payload_hash,
    render_yaml,
)
from energy_advisor.gateway.digest import (
    MAX_AUTOMATIONS,
    approval_digest,
    config_ids,
    planned_writes,
)

_CLIMATE = "climate.living_room"


def _spec(
    alias: str = "Lower heating",
    description: str = "Overnight setback",
    temperature: float = 20.0,
    at: str = "23:00:00",
) -> AutomationSpec:
    return AutomationSpec(
        alias=alias,
        description=description,
        triggers=(AutomationTrigger(at=at),),
        actions=(
            AutomationAction(
                action="climate.set_temperature", entity_id=_CLIMATE, temperature=temperature
            ),
        ),
    )


def _proposal(*specs: AutomationSpec, **changes: Any) -> AutomationProposal:
    fields: dict[str, Any] = {
        "id": f"inventory:climate_night_setback:{_CLIMATE}",
        "source": "inventory",
        "code": "climate_night_setback",
        "title": "Night setback",
        "summary": "Lower the heating overnight.",
        "affected_entities": (_CLIMATE,),
        "automations": specs or (_spec(), _spec(alias="Restore", temperature=21.0, at="07:00:00")),
    }
    return AutomationProposal(**(fields | changes))


def _digest(proposal: AutomationProposal) -> str:
    return approval_digest(planned_writes(proposal))


@pytest.mark.parametrize(
    "changed",
    [
        _spec(alias="Lower the heating"),
        _spec(description="Another description"),
        _spec(temperature=19.5),
    ],
    ids=["alias", "description", "setpoint"],
)
def test_digest_changes_with_alias_description_and_setpoint(changed: AutomationSpec) -> None:
    original = _digest(_proposal(_spec()))

    assert re.fullmatch(r"[0-9a-f]{64}", original)
    assert _digest(_proposal(_spec())) == original
    assert _digest(_proposal(changed)) != original


def test_digest_covers_config_ids_and_order() -> None:
    writes = planned_writes(_proposal())

    assert _digest(_proposal(id="another")) != approval_digest(writes)
    assert approval_digest(writes[::-1]) != approval_digest(writes)


def test_digest_differs_from_payload_hash() -> None:
    proposal = _proposal()
    reworded = _proposal(
        *(spec.model_copy(update={"alias": "Reworded"}) for spec in proposal.automations)
    )

    assert _digest(proposal) != payload_hash(proposal)
    assert payload_hash(reworded) == payload_hash(proposal)
    assert _digest(reworded) != _digest(proposal)


def test_config_ids_are_stable_safe_and_distinct() -> None:
    proposal_id = "inventory:climate_night_setback:climate.living_room"
    ids = config_ids(proposal_id)
    prefix = hashlib.sha256(proposal_id.encode()).hexdigest()[:16]

    assert ids == tuple(f"xalet_energy_{prefix}_{slot}" for slot in (1, 2))
    assert len(set(ids)) == len(ids) == MAX_AUTOMATIONS
    hostile = config_ids("../../api/services?x=1 \u00e9")
    assert all(re.fullmatch(r"xalet_energy_[0-9a-f]{16}_[1-9]", item) for item in (*ids, *hostile))
    assert not set(ids) & set(hostile)
    assert [item.config_id for item in planned_writes(_proposal(_spec()))] == [
        config_ids(_proposal().id)[0]
    ]


@pytest.mark.parametrize("name", ["Living room", "yes: {no} # 'q' \"d\"", "a\u2028b\x85c \u00e9"])
def test_displayed_yaml_equals_planned_configs(name: str) -> None:
    proposal = _proposal(
        _spec(alias=name, description=f"10:30:00 {name}\nnext"),
        _spec(alias="on", description="", temperature=20.5, at="07:00:00"),
    )

    configs = [item.config for item in planned_writes(proposal)]

    assert yaml.safe_load(render_yaml(proposal.automations)) == configs
    assert configs == [spec.to_ha_dict() for spec in proposal.automations]


def test_too_many_automations_is_refused() -> None:
    proposal = _proposal(*(_spec() for _ in range(MAX_AUTOMATIONS + 1)))

    with pytest.raises(ValueError, match="at most"):
        planned_writes(proposal)
