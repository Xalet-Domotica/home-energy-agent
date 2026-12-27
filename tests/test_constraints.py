"""Constraint checks in ``energy_advisor.constraints.engine``."""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from energy_advisor.constraints import engine
from energy_advisor.constraints.engine import (
    ConstraintReport,
    ConstraintResult,
    run_constraints,
)
from energy_advisor.engine.proposals import (
    AutomationAction,
    AutomationCondition,
    AutomationProposal,
    AutomationSpec,
    AutomationTrigger,
    Proposal,
)
from energy_advisor.inventory.models import HomeInventory, InventoryEntity

_ROOT = Path(__file__).resolve().parents[1]
_PROBE = """
import sys
from types import SimpleNamespace

before = set(sys.modules)

from energy_advisor.constraints.engine import run_constraints

run_constraints(SimpleNamespace(kind="manual", automations=()), inventory=None, related={})

banned = (
    "anthropic",
    "energy_advisor.agent",
    "energy_advisor.engine",
    "energy_advisor.ha_client",
    "energy_advisor.inventory",
    "httpx",
    "openai",
    "pydantic_ai",
    "websockets",
)
loaded = sorted(
    name
    for name in set(sys.modules) - before
    if any(name == root or name.startswith(root + ".") for root in banned)
)
print("\\n".join(loaded))
"""


def _entity(entity_id: str, state: str = "on") -> InventoryEntity:
    domain = entity_id.partition(".")[0]
    capability = {"climate": "climate", "automation": "automation"}.get(domain, "plug")
    return InventoryEntity(entity_id=entity_id, domain=domain, state=state, capability=capability)


def _home(*entity_ids: str, **states: str) -> HomeInventory:
    """An inventory of ``entity_ids``. ``states`` is keyed by object id."""
    return HomeInventory(
        tuple(_entity(item, states.get(item.partition(".")[2], "on")) for item in entity_ids)
    )


def _action(entity_id: str, temperature: float | None = None) -> AutomationAction:
    action = "switch.turn_on" if temperature is None else "climate.set_temperature"
    return AutomationAction(action=action, entity_id=entity_id, temperature=temperature)


def _spec(*actions: AutomationAction, conditions: tuple[str, ...] = ()) -> AutomationSpec:
    return AutomationSpec(
        alias="alias",
        description="description",
        triggers=(AutomationTrigger(at="23:00:00"),),
        conditions=tuple(AutomationCondition(entity_id=item, state="on") for item in conditions),
        actions=actions,
    )


def _proposal(*specs: AutomationSpec) -> AutomationProposal:
    used = dict.fromkeys(
        item.entity_id for spec in specs for item in (*spec.conditions, *spec.actions)
    )
    return AutomationProposal(
        id="inventory:test",
        source="inventory",
        code="test",
        title="title",
        summary="summary",
        affected_entities=tuple(used),
        automations=specs,
    )


def _switch_proposal(entity_id: str = "switch.ev_charger") -> AutomationProposal:
    return _proposal(_spec(_action(entity_id)))


def _result(report: ConstraintReport, check: str, entity_id: str) -> ConstraintResult:
    (found,) = [
        item for item in report.results if (item.check, item.entity_id) == (check, entity_id)
    ]
    return found


def _outcomes(report: ConstraintReport) -> list[tuple[str, str, str, str]]:
    return [(item.check, item.entity_id, item.status, item.code) for item in report.results]


def test_available_target_passes() -> None:
    report = run_constraints(
        _switch_proposal(),
        inventory=_home("switch.ev_charger"),
        related={"switch.ev_charger": ()},
    )

    assert _outcomes(report) == [
        ("entity_available", "switch.ev_charger", "pass", "ok"),
        ("automation_conflict", "switch.ev_charger", "pass", "none_found"),
    ]
    assert report.verdict == "allowed"


def test_target_outside_inventory_fails() -> None:
    report = run_constraints(
        _switch_proposal(), inventory=HomeInventory(), related={"switch.ev_charger": ()}
    )

    result = _result(report, "entity_available", "switch.ev_charger")
    assert (result.status, result.code) == ("fail", "not_in_inventory")
    assert report.verdict == "blocked"


@pytest.mark.parametrize("state", ["unavailable", "unknown", "", " None "])
def test_unavailable_target_fails(state: str) -> None:
    report = run_constraints(
        _switch_proposal(),
        inventory=_home("switch.ev_charger", ev_charger=state),
        related={},
    )

    result = _result(report, "entity_available", "switch.ev_charger")
    assert (result.status, result.code) == ("fail", "not_reporting")
    assert report.verdict == "blocked"


def test_condition_only_entity_is_checked_for_availability_only() -> None:
    proposal = _proposal(
        _spec(_action("switch.ev_charger"), conditions=("switch.gone", "switch.quiet"))
    )

    report = run_constraints(
        proposal,
        inventory=_home("switch.ev_charger", "switch.quiet", quiet="unavailable"),
        related={"switch.ev_charger": (), "switch.quiet": ("automation.other",)},
    )

    assert _outcomes(report) == [
        ("entity_available", "switch.ev_charger", "pass", "ok"),
        ("entity_available", "switch.gone", "fail", "not_in_inventory"),
        ("entity_available", "switch.quiet", "fail", "not_reporting"),
        ("automation_conflict", "switch.ev_charger", "pass", "none_found"),
    ]


def test_missing_inventory_is_unknown() -> None:
    report = run_constraints(
        _switch_proposal(),
        inventory=None,
        related={"switch.ev_charger": ("automation.night",)},
    )

    result = _result(report, "entity_available", "switch.ev_charger")
    assert (result.status, result.code) == ("unknown", "inventory_unavailable")
    conflict = _result(report, "automation_conflict", "switch.ev_charger")
    assert (conflict.status, conflict.related, conflict.related_total) == ("warn", (), 1)
    assert report.verdict == "unverified"


@pytest.mark.parametrize(
    ("temperature", "status"), [(16.0, "pass"), (28.0, "pass"), (15.9, "fail"), (28.1, "fail")]
)
def test_setpoint_edges_pass_and_outside_fails(temperature: float, status: str) -> None:
    report = run_constraints(
        _proposal(_spec(_action("climate.living_room", temperature))),
        inventory=_home("climate.living_room"),
        related={"climate.living_room": ()},
    )

    result = _result(report, "setpoint_bounds", "climate.living_room")
    code = "ok" if status == "pass" else "setpoint_out_of_range"
    assert (result.status, result.code) == (status, code)
    assert report.verdict == ("allowed" if status == "pass" else "blocked")


@pytest.mark.parametrize("temperatures", [(30.0, 20.0, 21.0), (20.0, 10.0, 21.0), (20, 21, 66)])
@pytest.mark.parametrize("separate_automations", [False, True])
def test_one_unsafe_temperature_among_several_fails(
    temperatures: tuple[float, ...], separate_automations: bool
) -> None:
    actions = [_action("climate.living_room", float(value)) for value in temperatures]
    specs = [_spec(item) for item in actions] if separate_automations else [_spec(*actions)]

    report = run_constraints(_proposal(*specs), inventory=_home("climate.living_room"), related={})

    result = _result(report, "setpoint_bounds", "climate.living_room")
    assert (result.status, result.code) == ("fail", "setpoint_out_of_range")


@pytest.mark.parametrize("temperature", [None, float("nan"), float("inf")])
def test_setpoint_that_cannot_be_verified_never_passes(temperature: float | None) -> None:
    # ``model_copy`` skips validation, so the proposal model cannot be relied on.
    action = _action("climate.living_room", 20.0).model_copy(update={"temperature": temperature})
    spec = _spec(_action("climate.living_room", 20.0)).model_copy(update={"actions": (action,)})
    proposal = _proposal(_spec(_action("climate.living_room", 20.0))).model_copy(
        update={"automations": (spec,)}
    )

    report = run_constraints(proposal, inventory=_home("climate.living_room"), related={})

    assert _result(report, "setpoint_bounds", "climate.living_room").status == "fail"
    assert report.verdict == "blocked"


def test_related_automation_warns() -> None:
    report = run_constraints(
        _switch_proposal(),
        inventory=_home("switch.ev_charger", "automation.night", "automation.day"),
        related={"switch.ev_charger": ("automation.night", "automation.day", "automation.night")},
    )

    assert _result(report, "automation_conflict", "switch.ev_charger") == ConstraintResult(
        check="automation_conflict",
        status="warn",
        code="related_automations",
        entity_id="switch.ev_charger",
        related=("automation.day", "automation.night"),
        related_total=2,
    )


@pytest.mark.parametrize("state", ["off", "unavailable", "unknown"])
def test_related_automation_that_is_off_or_unavailable_still_warns(state: str) -> None:
    report = run_constraints(
        _switch_proposal(),
        inventory=_home("switch.ev_charger", "automation.night", night=state),
        related={"switch.ev_charger": ("automation.night",)},
    )

    result = _result(report, "automation_conflict", "switch.ev_charger")
    assert (result.status, result.related) == ("warn", ("automation.night",))


def test_checked_without_related_is_none_found() -> None:
    report = run_constraints(
        _switch_proposal(),
        inventory=_home("switch.ev_charger"),
        related={"switch.ev_charger": ()},
    )

    result = _result(report, "automation_conflict", "switch.ev_charger")
    assert (result.status, result.code, result.related_total) == ("pass", "none_found", 0)


def test_unchecked_entity_is_unknown_not_none_found() -> None:
    report = run_constraints(
        _switch_proposal(),
        inventory=_home("switch.ev_charger"),
        related={"switch.other": ()},
    )

    result = _result(report, "automation_conflict", "switch.ev_charger")
    assert (result.status, result.code) == ("unknown", "related_unavailable")


def test_filtered_automation_is_counted_not_named() -> None:
    report = run_constraints(
        _switch_proposal(),
        # ``switch.bedroom`` is in the inventory but is not an automation.
        inventory=_home("switch.ev_charger", "switch.bedroom", "automation.night"),
        related={
            "switch.ev_charger": (
                "automation.night",
                "automation.ana_leaves_home",
                "switch.bedroom",
            )
        },
    )

    result = _result(report, "automation_conflict", "switch.ev_charger")
    assert (result.related, result.related_total) == (("automation.night",), 3)
    assert "ana_leaves_home" not in report.model_dump_json()


def test_results_are_in_a_fixed_order() -> None:
    specs = (
        _spec(_action("switch.b"), conditions=("switch.d", "switch.a")),
        _spec(_action("climate.z", 20.0), _action("climate.c", 20.0)),
    )
    ids = ("switch.a", "switch.b", "switch.d", "climate.c", "climate.z")
    related = {"switch.b": ("automation.y", "automation.x"), "climate.c": ()}

    report = run_constraints(_proposal(*specs), inventory=_home(*ids), related=related)
    reordered = run_constraints(
        _proposal(*reversed(specs)),
        inventory=_home(*reversed(ids)),
        related={key: tuple(reversed(value)) for key, value in reversed(related.items())},
    )

    assert reordered == report
    assert [(item.check, item.entity_id) for item in report.results] == [
        ("entity_available", "climate.c"),
        ("entity_available", "climate.z"),
        ("entity_available", "switch.a"),
        ("entity_available", "switch.b"),
        ("entity_available", "switch.d"),
        ("setpoint_bounds", "climate.c"),
        ("setpoint_bounds", "climate.z"),
        ("automation_conflict", "climate.c"),
        ("automation_conflict", "climate.z"),
        ("automation_conflict", "switch.b"),
    ]


def test_manual_proposal_has_no_results_and_is_allowed() -> None:
    proposal = Proposal(
        id="finding:test",
        source="finding",
        code="test",
        title="title",
        summary="summary",
        affected_entities=("switch.gone",),
    )

    report = run_constraints(proposal, inventory=None, related={})

    assert report == ConstraintReport()
    assert report.verdict == "allowed"


def test_automations_are_checked_whatever_the_kind_says() -> None:
    proposal = _switch_proposal().model_copy(update={"kind": "manual"})

    report = run_constraints(proposal, inventory=HomeInventory(), related={})

    assert report.verdict == "blocked"


def test_automation_proposal_without_automations_is_not_allowed() -> None:
    proposal = _switch_proposal().model_copy(update={"automations": ()})

    with pytest.raises(ValueError, match="cannot be checked"):
        run_constraints(proposal, inventory=HomeInventory(), related={})


def test_any_failed_check_blocks() -> None:
    proposal = _proposal(_spec(_action("switch.ev_charger"), _action("climate.living_room", 30.0)))

    report = run_constraints(
        proposal,
        inventory=_home("switch.ev_charger", "climate.living_room"),
        related={"switch.ev_charger": (), "climate.living_room": ()},
    )

    assert [item.check for item in report.results if item.status == "fail"] == ["setpoint_bounds"]
    assert report.verdict == "blocked"


def test_warnings_are_allowed_and_unknowns_are_unverified() -> None:
    proposal = _proposal(_spec(_action("switch.a"), _action("switch.b")))
    home = _home("switch.a", "switch.b")

    warned = run_constraints(
        proposal,
        inventory=home,
        related={"switch.a": ("automation.night",), "switch.b": ()},
    )
    unsearched = run_constraints(
        proposal, inventory=home, related={"switch.a": ("automation.night",)}
    )

    assert {item.status for item in warned.results} == {"pass", "warn"}
    assert warned.verdict == "allowed"
    assert {item.status for item in unsearched.results} == {"pass", "warn", "unknown"}
    assert unsearched.verdict == "unverified"


def test_a_failed_check_outranks_an_unknown_one() -> None:
    report = run_constraints(_switch_proposal(), inventory=HomeInventory(), related={})

    assert {item.status for item in report.results} == {"fail", "unknown"}
    assert report.verdict == "blocked"


def test_verdict_cannot_be_set_by_the_caller() -> None:
    blocked = run_constraints(_switch_proposal(), inventory=HomeInventory(), related={})

    with pytest.raises(ValidationError):
        ConstraintReport(results=blocked.results, verdict="allowed")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        ConstraintReport.model_validate({"results": blocked.results, "verdict": "allowed"})
    with pytest.raises(ValidationError):
        blocked.verdict = "allowed"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        blocked.results = ()  # type: ignore[misc]

    for forged in (
        blocked.model_copy(update={"verdict": "allowed"}),
        ConstraintReport.model_construct(results=blocked.results, verdict="allowed"),
    ):
        assert forged.verdict == "blocked"
        assert forged.model_dump()["verdict"] == "blocked"
        assert '"verdict":"blocked"' in forged.model_dump_json()


def test_run_constraints_is_the_only_public_function() -> None:
    public = {
        name
        for name, value in vars(engine).items()
        if inspect.isfunction(value)
        and value.__module__ == engine.__name__
        and not name.startswith("_")
    }

    assert public == {"run_constraints"}


def test_importing_constraints_loads_no_ha_or_model_modules() -> None:
    env = {**os.environ, "PYTHONPATH": str(_ROOT / "src")}
    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""
