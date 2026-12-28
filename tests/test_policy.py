"""Authorization policy in ``energy_advisor.policy``."""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import get_args

import pytest
import yaml
from pydantic import ValidationError

from energy_advisor.cli import main
from energy_advisor.engine.proposals import (
    AutomationAction,
    AutomationProposal,
    AutomationSpec,
    AutomationTrigger,
    Proposal,
)
from energy_advisor.policy import (
    Policy,
    PolicyDecision,
    PolicyReason,
    evaluate,
    load_default_policy,
)
from energy_advisor.policy.evaluator import _is_protected
from energy_advisor.policy.schema import _load_policy

_ROOT = Path(__file__).resolve().parents[1]
_PROBE = """
import sys

before = set(sys.modules)

from energy_advisor.policy import load_default_policy

load_default_policy()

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
_VALID_YAML = """\
allowed_actions: [switch.turn_on]
protected_entities: ["*.*fridge*"]
"""


def _proposal(*targets: tuple[str, str]) -> AutomationProposal:
    """An automation proposal with one automation per ``(action, entity_id)``."""
    specs = tuple(
        AutomationSpec(
            alias="alias",
            description="description",
            triggers=(AutomationTrigger(at="23:00:00"),),
            actions=(
                AutomationAction(
                    action=action,
                    entity_id=entity_id,
                    temperature=19.0 if action == "climate.set_temperature" else None,
                ),
            ),
        )
        for action, entity_id in targets
    )
    return AutomationProposal(
        id="inventory:test",
        source="inventory",
        code="test",
        title="title",
        summary="summary",
        affected_entities=tuple(dict.fromkeys(entity_id for _, entity_id in targets)),
        automations=specs,
    )


def test_default_policy_allows_exactly_the_template_actions() -> None:
    policy = load_default_policy()

    assert policy.allow_automation_apply is False
    assert policy.allowed_actions == (
        "climate.set_temperature",
        "switch.turn_on",
        "switch.turn_off",
    )
    assert set(policy.allowed_actions) == set(
        get_args(AutomationAction.model_fields["action"].annotation)
    )
    assert policy.protected_entities == (
        "*.*fridge*",
        "*.*freez*",
        "*.*frigo*",
        "*.*nevera*",
        "*.*congelador*",
        "*.*router*",
        "*.*modem*",
        "*.*antifreeze*",
        "*.*anti_freeze*",
        "*.*anticongel*",
        "*.*refrigerad*",
        "*.*refrigerator*",
        "*.*frost*",
        "*.*antihielo*",
        "*.*anti_hielo*",
        "*.*antihelada*",
        "*.*anti_helada*",
        "*.*enrutador*",
    )


@pytest.mark.parametrize("apply_allowed", [False, True])
def test_unlisted_action_is_blocked(apply_allowed: bool) -> None:
    policy = Policy(
        allow_automation_apply=apply_allowed,
        allowed_actions=("switch.turn_on",),
        protected_entities=(),
    )
    proposal = _proposal(
        ("switch.turn_on", "switch.ev_charger"),
        ("switch.turn_off", "switch.ev_charger"),
    )

    assert evaluate(proposal, policy) == PolicyDecision(
        outcome="blocked",
        reasons=(PolicyReason(code="action_not_allowed", subject="switch.turn_off"),),
    )


@pytest.mark.parametrize(
    "entity_id",
    [
        "switch.kitchen_fridge",
        "switch.garage_freezer",
        "switch.frigorifico",
        "switch.nevera",
        "switch.congelador_2",
        "switch.router_plug",
        "switch.modem",
        "switch.pool_antifreeze",
        "switch.pool_anti_freeze",
        "switch.piscina_anticongelante",
        "switch.refrigerator",
        "switch.refrigerador",
        "switch.antihielo",
        "switch.anti_hielo",
        "switch.antiheladas",
        "switch.anti_helada",
        "switch.anti_frost",
        "switch.frost_protection",
        "switch.enrutador",
    ],
)
def test_protected_entity_blocks_even_when_apply_is_allowed(entity_id: str) -> None:
    proposal = _proposal(
        ("switch.turn_on", "switch.ev_charger"),
        ("switch.turn_on", entity_id),
        ("switch.turn_off", entity_id),
    )

    decision = evaluate(proposal, load_default_policy(allow_automation_apply=True))

    assert decision == PolicyDecision(
        outcome="blocked",
        reasons=(PolicyReason(code="entity_protected", subject=entity_id),),
    )


def test_ev_switch_and_climate_are_not_protected() -> None:
    proposal = _proposal(
        ("switch.turn_on", "switch.ev_charger"),
        ("climate.set_temperature", "climate.living_room"),
        ("climate.set_temperature", "climate.refrigeracion_salon"),  # Spanish for cooling
    )

    decision = evaluate(proposal, load_default_policy(allow_automation_apply=True))

    assert decision.outcome == "approval_required"


def test_protected_match_is_case_sensitive_on_every_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # What Windows does to ``fnmatch.fnmatch``.
    monkeypatch.setattr(os.path, "normcase", str.lower)

    assert _is_protected("switch.fridge", ("*.*fridge*",))
    assert not _is_protected("switch.FRIDGE", ("*.*fridge*",))


def test_flag_off_is_proposal_only_and_on_is_approval_required() -> None:
    proposal = _proposal(("switch.turn_on", "switch.ev_charger"))

    assert evaluate(proposal, load_default_policy()) == PolicyDecision(
        outcome="proposal_only",
        reasons=(PolicyReason(code="automation_apply_disabled"),),
    )
    assert evaluate(proposal, load_default_policy(allow_automation_apply=True)) == (
        PolicyDecision(outcome="approval_required")
    )


@pytest.mark.parametrize("apply_allowed", [False, True])
def test_manual_proposal_is_read_only(apply_allowed: bool) -> None:
    proposal = Proposal(
        id="finding:test",
        source="finding",
        code="test",
        title="title",
        summary="summary",
        affected_entities=("switch.kitchen_fridge",),
    )

    decision = evaluate(proposal, load_default_policy(allow_automation_apply=apply_allowed))

    assert decision == PolicyDecision(outcome="read_only")


@pytest.mark.parametrize("flag", ["true", "false", 1, 0, None])
def test_non_boolean_flag_is_rejected(flag: object) -> None:
    with pytest.raises(ValidationError):
        load_default_policy(allow_automation_apply=flag)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "content",
    [
        "",
        "# only a comment\n",
        "null\n",
        "{}\n",
        "- switch.turn_on\n",
        "allowed_actions: [switch.turn_on]\n",
        'protected_entities: ["*.*fridge*"]\n',
        _VALID_YAML + "extra: 1\n",
        _VALID_YAML + "allow_automation_apply: true\n",
        _VALID_YAML + "protected_entities: [switch.other]\n",
        'allowed_actions: []\nprotected_entities: ["*.*fridge*"]\n',
        "allowed_actions: [switch.turn_on]\nprotected_entities: []\n",
        "allowed_actions: [switch.turn_on]\nprotected_entities:\n",
        'allowed_actions: switch.turn_on\nprotected_entities: ["*.*fridge*"]\n',
        'allowed_actions: [1]\nprotected_entities: ["*.*fridge*"]\n',
        'allowed_actions: ["switch.*"]\nprotected_entities: ["*.*fridge*"]\n',
        'allowed_actions: [switch.turn_on]\nprotected_entities: ["*.*Fridge*"]\n',
        'allowed_actions: [switch.turn_on]\nprotected_entities: ["*fridge*"]\n',
        "allowed_actions: [switch.turn_on\n",
        _VALID_YAML + "---\n" + _VALID_YAML,
    ],
)
def test_invalid_policy_file_raises(tmp_path: Path, content: str) -> None:
    path = tmp_path / "policy.yaml"
    path.write_text(content, encoding="utf-8")

    with pytest.raises((ValueError, yaml.YAMLError)):
        _load_policy(path, allow_automation_apply=False)


def test_unreadable_policy_file_raises(tmp_path: Path) -> None:
    binary = tmp_path / "binary.yaml"
    binary.write_bytes(b"\xff\xfe\x00")

    with pytest.raises(OSError):
        _load_policy(tmp_path / "missing.yaml", allow_automation_apply=False)
    with pytest.raises(OSError):
        _load_policy(tmp_path, allow_automation_apply=False)
    with pytest.raises(UnicodeDecodeError):
        _load_policy(binary, allow_automation_apply=False)


def test_policy_yaml_is_declared_as_package_data() -> None:
    project = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    package_data = project["tool"]["setuptools"]["package-data"]

    assert package_data["energy_advisor.policy"] == ["default_policy.yaml"]
    assert (_ROOT / "src" / "energy_advisor" / "policy" / "default_policy.yaml").is_file()


def test_importing_policy_loads_no_ha_or_model_modules() -> None:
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


def test_user_globs_are_added_to_defaults() -> None:
    defaults = load_default_policy().protected_entities

    policy = load_default_policy(
        allow_automation_apply=True,
        extra_protected=["switch.*pump*", "*.*fridge*", "switch.*pump*"],
    )

    assert policy.protected_entities == (*defaults, "switch.*pump*")
    assert policy.allow_automation_apply is True
    proposal = _proposal(("switch.turn_on", "switch.pool_pump"))
    assert evaluate(proposal, policy) == PolicyDecision(
        outcome="blocked",
        reasons=(PolicyReason(code="entity_protected", subject="switch.pool_pump"),),
    )


def test_user_globs_cannot_remove_a_default() -> None:
    defaults = load_default_policy().protected_entities

    policy = load_default_policy(extra_protected=("switch.pool_pump",))

    assert policy.protected_entities[: len(defaults)] == defaults
    for pattern in defaults:
        entity_id = pattern.replace("*.*", "switch.").replace("*", "")
        proposal = _proposal(("switch.turn_on", entity_id))
        assert evaluate(proposal, policy).outcome == "blocked", entity_id


@pytest.mark.parametrize(
    "glob",
    ["", " ", "switch.Pump", "switch_pump", "*pump*", "switch.pump_[12]", "switch.pump\n"],
)
def test_invalid_glob_stops_startup(glob: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(ValueError, match="protected_entities item 2"):
        load_default_policy(extra_protected=("switch.ok", glob))

    # ``serve`` exits before it binds a port.
    args = ["serve", "--demo", "--protected-entity=switch.ok", f"--protected-entity={glob}"]
    assert main(args) == 1
    error = capsys.readouterr().err
    assert f"protected_entities item 2 ({glob!r})" in error
    assert "validation error for" not in error
    assert "errors.pydantic.dev" not in error
