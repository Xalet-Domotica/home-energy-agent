"""Contracts, YAML rendering and generation in ``energy_advisor.engine.proposals``."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel, ValidationError

from energy_advisor.config import TariffConfig, TariffPeriod
from energy_advisor.demo_data import (
    DEMO_END,
    DEMO_ENTITIES,
    DEMO_START,
    DEMO_TARIFF,
    DemoDataSource,
    demo_home_inventory,
)
from energy_advisor.engine.detectors import Finding, detect_findings
from energy_advisor.engine.proposals import (
    AutomationAction,
    AutomationCondition,
    AutomationProposal,
    AutomationSpec,
    AutomationTrigger,
    Proposal,
    build_proposals,
    payload_hash,
    render_yaml,
)
from energy_advisor.inventory.classifier import classify_states
from energy_advisor.inventory.models import HomeInventory, InventoryEntity
from energy_advisor.inventory.privacy import sanitize_states
from energy_advisor.policy import evaluate, load_default_policy

_SRC = Path(__file__).resolve().parents[1] / "src"
_PROBE = """
import sys

before = set(sys.modules)

import energy_advisor.engine.proposals

banned = (
    "anthropic",
    "energy_advisor.agent",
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

_CLIMATE = "climate.living_room"
_CHARGER = "switch.ev_charger"

_HOSTILE = [
    "Salon \"quoted\" and 'single'",
    "line one\nline two\n\n  indented",
    "trailing newline\n",
    "key: value # comment",
    "- leading dash",
    "{{ states('person.someone') }}",
    "{% if true %}x{% endif %}",
    "!secret wifi_password",
    "!include other.yaml",
    "&anchor *alias",
    "Calefacci\u00f3n \u2014 \u6696\u623f \U0001f525",
    "next\u0085line\u2028separator\u2029end",
    "tab\there \\ backslash \x00 null \x1b",
    "  padded  ",
    "on",
    "23:00:00",
    "null",
    "word " * 60,
]


def _spec(**changes: Any) -> AutomationSpec:
    fields: dict[str, Any] = {
        "alias": "Night setback",
        "description": "Lower the setpoint at night.",
        "triggers": (AutomationTrigger(at="23:00:00"),),
        "conditions": (AutomationCondition(entity_id=_CLIMATE, state="heat"),),
        "actions": (
            AutomationAction(
                action="climate.set_temperature", entity_id=_CLIMATE, temperature=19.0
            ),
        ),
    }
    return AutomationSpec(**{**fields, **changes})


def _manual(**changes: Any) -> Proposal:
    fields: dict[str, Any] = {
        "id": "close_window_1",
        "source": "inventory",
        "code": "close_window",
        "title": "Close the window",
        "summary": "A window is open while the heating runs.",
    }
    return Proposal(**{**fields, **changes})


def _automation(**changes: Any) -> AutomationProposal:
    fields: dict[str, Any] = {
        "id": "night_setback_1",
        "source": "inventory",
        "code": "night_setback",
        "title": "Night setback",
        "summary": "Lower the heating overnight.",
        "affected_entities": (_CLIMATE,),
        "automations": (_spec(),),
    }
    return AutomationProposal(**{**fields, **changes})


def test_kinds_follow_the_class() -> None:
    assert _manual().kind == "manual"
    assert _manual().automations == ()
    assert _automation().kind == "automation"


@pytest.mark.parametrize(
    "changes",
    [
        {"automations": (_spec(),), "affected_entities": (_CLIMATE,)},
        {"kind": "automation"},
        {"kind": "automation", "automations": (_spec(),), "affected_entities": (_CLIMATE,)},
    ],
)
def test_plain_proposal_is_manual_and_has_no_automations(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _manual(**changes)


@pytest.mark.parametrize("changes", [{"automations": ()}, {"kind": "manual"}])
def test_automation_proposal_needs_automations_and_its_kind(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _automation(**changes)


def test_automation_proposal_without_automations_is_rejected() -> None:
    fields = _automation().model_dump()
    del fields["automations"]
    with pytest.raises(ValidationError):
        AutomationProposal(**fields)


@pytest.mark.parametrize(
    "spec",
    [
        _spec(conditions=()),
        _spec(actions=(AutomationAction(action="switch.turn_on", entity_id=_CHARGER),)),
    ],
)
def test_every_automation_entity_must_be_affected(spec: AutomationSpec) -> None:
    with pytest.raises(ValidationError, match="affected_entities"):
        _automation(affected_entities=(), automations=(spec,))


def test_condition_only_entity_must_be_affected() -> None:
    spec = _spec(conditions=(AutomationCondition(entity_id="switch.other", state="on"),))
    with pytest.raises(ValidationError, match="switch.other"):
        _automation(automations=(spec,))


@pytest.mark.parametrize("field", ["status", "approved", "decided_at", "digest", "ha_entity_id"])
def test_no_approval_or_home_assistant_fields(field: str) -> None:
    with pytest.raises(ValidationError):
        _manual(**{field: "x"})
    with pytest.raises(ValidationError):
        _automation(**{field: "x"})


def test_models_are_frozen() -> None:
    with pytest.raises(ValidationError):
        _manual().title = "other"
    with pytest.raises(ValidationError):
        _spec().alias = "other"


@pytest.mark.parametrize("kind", ["extra_cost", "potential_savings"])
def test_impact_is_kept_unchanged(kind: str) -> None:
    proposal = _manual(impact_eur=0.1235, impact_kind=kind)
    assert proposal.impact_eur == 0.1235
    assert proposal.impact_kind == kind


@pytest.mark.parametrize(
    "changes",
    [
        {"impact_eur": 1.0},
        {"impact_kind": "extra_cost"},
        {"impact_eur": float("nan"), "impact_kind": "extra_cost"},
        {"impact_eur": float("inf"), "impact_kind": "potential_savings"},
        {"impact_eur": 1.0, "impact_kind": "savings"},
    ],
)
def test_bad_impact_is_rejected(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _manual(**changes)


@pytest.mark.parametrize(
    "at", ["24:00:00", "23:60:00", "23:00:60", "7:00:00", "23:00", "23:00:00\n", "{{ now() }}"]
)
def test_bad_trigger_time_is_rejected(at: str) -> None:
    with pytest.raises(ValidationError):
        AutomationTrigger(at=at)


@pytest.mark.parametrize(
    "entity_id", ["climate", "Climate.Room", "climate.a b", "climate.a.b", "climate.a\n", ""]
)
def test_bad_entity_id_is_rejected(entity_id: str) -> None:
    with pytest.raises(ValidationError):
        AutomationCondition(entity_id=entity_id, state="heat")
    with pytest.raises(ValidationError):
        AutomationAction(action="climate.set_temperature", entity_id=entity_id, temperature=19.0)


def test_templated_condition_state_is_rejected() -> None:
    with pytest.raises(ValidationError):
        AutomationCondition(entity_id=_CLIMATE, state="{{ 'heat' }}")


@pytest.mark.parametrize(
    "fields",
    [
        {"action": "water_heater.turn_off", "entity_id": "water_heater.tank"},
        {"action": "switch.toggle", "entity_id": _CHARGER},
        {"action": "switch.turn_on", "entity_id": _CLIMATE},
        {"action": "climate.set_temperature", "entity_id": _CHARGER, "temperature": 19.0},
        {"action": "switch.turn_on", "entity_id": _CHARGER, "temperature": 19.0},
        {"action": "switch.turn_off", "entity_id": _CHARGER, "data": {"x": 1}},
        {"action": "climate.set_temperature", "entity_id": _CLIMATE},
        *(
            {"action": "climate.set_temperature", "entity_id": _CLIMATE, "temperature": value}
            for value in (float("nan"), float("inf"), "19", True, "{{ 19 }}")
        ),
    ],
)
def test_bad_action_is_rejected(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        AutomationAction(**fields)


@pytest.mark.parametrize("changes", [{"triggers": ()}, {"actions": ()}, {"alias": ""}])
def test_empty_automation_parts_are_rejected(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _spec(**changes)


def test_ha_dict_uses_the_modern_shape() -> None:
    assert _spec().to_ha_dict() == {
        "alias": "Night setback",
        "description": "Lower the setpoint at night.",
        "triggers": [{"trigger": "time", "at": "23:00:00"}],
        "conditions": [{"condition": "state", "entity_id": _CLIMATE, "state": "heat"}],
        "actions": [
            {
                "action": "climate.set_temperature",
                "target": {"entity_id": _CLIMATE},
                "data": {"temperature": 19.0},
            }
        ],
        "mode": "single",
    }


def test_yaml_is_a_list_without_ids_and_keeps_strings() -> None:
    start = _spec(
        triggers=(AutomationTrigger(at="01:00:00"),),
        conditions=(AutomationCondition(entity_id=_CHARGER, state="off"),),
        actions=(AutomationAction(action="switch.turn_on", entity_id=_CHARGER),),
    )
    stop = _spec(
        triggers=(AutomationTrigger(at="23:00:00"),),
        conditions=(AutomationCondition(entity_id=_CHARGER, state="on"),),
        actions=(AutomationAction(action="switch.turn_off", entity_id=_CHARGER),),
    )
    loaded = yaml.safe_load(render_yaml((start, stop)))

    assert loaded == [start.to_ha_dict(), stop.to_ha_dict()]
    assert all("id" not in item for item in loaded)
    assert [item["triggers"][0]["at"] for item in loaded] == ["01:00:00", "23:00:00"]
    assert [item["conditions"][0]["state"] for item in loaded] == ["off", "on"]
    assert "data" not in loaded[0]["actions"][0]


@pytest.mark.parametrize("name", _HOSTILE)
def test_yaml_round_trips_a_hostile_device_name(name: str) -> None:
    spec = _spec(alias=name, description=f"{name}\nTurns {name} down.")
    loaded = yaml.safe_load(render_yaml((spec,)))

    assert loaded == [spec.to_ha_dict()]
    assert loaded[0]["alias"] == name


def test_yaml_quotes_every_trigger_time() -> None:
    times = ("07:00:00", "00:00:00", "23:00:00", "10:30:00")
    spec = _spec(triggers=tuple(AutomationTrigger(at=at) for at in times))
    rendered = render_yaml((spec,))

    for at in times:
        assert f"at: '{at}'" in rendered
    assert yaml.safe_load(rendered) == [spec.to_ha_dict()]


class _Response(BaseModel):
    proposals: tuple[Proposal, ...]


class _UnionResponse(BaseModel):
    proposals: tuple[AutomationProposal | Proposal, ...]


def test_base_typed_field_keeps_automations() -> None:
    items = (_manual(), _automation())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        response = _Response(proposals=items)
        dumped = response.model_dump(mode="json")
        from_json = json.loads(response.model_dump_json())

    assert dumped == from_json
    assert dumped["proposals"] == [item.model_dump(mode="json") for item in items]
    assert dumped["proposals"][0]["automations"] == []
    assert dumped["proposals"][1]["automations"][0]["actions"][0]["temperature"] == 19.0


def test_union_typed_field_round_trips_both_kinds() -> None:
    response = _UnionResponse(
        proposals=(_manual(impact_eur=2.0, impact_kind="extra_cost"), _automation())
    )
    restored = _UnionResponse.model_validate_json(response.model_dump_json())

    assert restored == response
    assert [type(item) for item in restored.proposals] == [Proposal, AutomationProposal]


def test_base_typed_field_rejects_an_automation_dict() -> None:
    with pytest.raises(ValidationError):
        _Response.model_validate({"proposals": [_automation().model_dump()]})


def test_importing_proposals_loads_no_model_or_network_modules() -> None:
    env = {**os.environ, "PYTHONPATH": str(_SRC)}
    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""


_WINDOW_ID = "inventory:window_open_while_heating"
_SETBACK_ID = f"inventory:climate_night_setback:{_CLIMATE}"
_EV_ID = f"inventory:ev_off_peak_charging:{_CHARGER}"


def _tou(*rates: tuple[int, int, float]) -> TariffConfig:
    return TariffConfig(
        kind="tou",
        periods=[
            TariffPeriod(start_hour=a, end_hour=b, import_rate_eur_per_kwh=rate)
            for a, b, rate in rates
        ],
    )


_NIGHT_TOU = _tou((0, 5, 0.08), (6, 21, 0.2), (22, 23, 0.08))


def _entity(entity_id: str, capability: str, state: str, **fields: Any) -> InventoryEntity:
    return InventoryEntity(
        entity_id=entity_id,
        domain=entity_id.partition(".")[0],
        state=state,
        capability=capability,  # type: ignore[arg-type]
        **fields,
    )


def _climate(state: str = "heat", temperature: float | None = 21.0, **fields: Any):
    return _entity(_CLIMATE, "climate", state, temperature=temperature, **fields)


def _charger(entity_id: str = _CHARGER, state: str = "off", **fields: Any) -> InventoryEntity:
    return _entity(entity_id, "ev_control", state, **fields)


def _window(state: str = "on", device_class: str = "window") -> InventoryEntity:
    return _entity("binary_sensor.window", "opening", state, device_class=device_class)


def _build(
    *entities: InventoryEntity,
    findings: tuple[Finding, ...] = (),
    tariff: TariffConfig = _NIGHT_TOU,
    language: str = "en",
) -> tuple[Proposal, ...]:
    return build_proposals(
        HomeInventory(entities=entities),
        findings,
        tariff,
        language=language,  # type: ignore[arg-type]
    )


def _demo_findings() -> list[Finding]:
    source = DemoDataSource()
    return detect_findings(
        source.fetch_hourly_points(DEMO_START, DEMO_END, DEMO_ENTITIES),
        DEMO_TARIFF,
        source.fetch_entity_statuses(DEMO_ENTITIES),
    )


def _finding(code: str, impact: float | None = None, **evidence: Any) -> Finding:
    return Finding(
        code=code,
        severity="info",
        title="English title",
        evidence=evidence,
        estimated_impact_eur=impact,
    )


def _times(proposal: Proposal) -> list[str]:
    return [spec.triggers[0].at for spec in proposal.automations]


def _visible(proposal: Proposal) -> str:
    parts = [proposal.title, proposal.summary, *proposal.steps]
    for spec in proposal.automations:
        parts += [spec.alias, spec.description]
    return "\n".join(parts)


def test_demo_home_gives_exactly_the_expected_proposals() -> None:
    findings = _demo_findings()
    proposals = build_proposals(demo_home_inventory(), findings, DEMO_TARIFF, language="en")

    assert [item.id for item in proposals] == [
        "finding:sensor_unavailable:sensor.battery_soc",
        "finding:import_data_gaps",
        "finding:high_overnight_baseload:2026-06-18",
        "finding:ev_charging_vs_surplus",
        _WINDOW_ID,
        _SETBACK_ID,
    ]
    assert [item.kind for item in proposals] == ["manual"] * 5 + ["automation"]
    for finding, proposal in zip(findings, proposals, strict=False):
        assert proposal.source == "finding"
        assert proposal.evidence == finding.evidence
        assert proposal.impact_eur == finding.estimated_impact_eur
    assert [item.impact_kind for item in proposals] == [
        None,
        None,
        "extra_cost",
        "potential_savings",
        None,
        None,
    ]
    assert proposals[0].affected_entities == ("sensor.battery_soc",)
    assert _times(proposals[-1]) == ["23:00:00", "07:00:00"]


def test_inventory_none_still_gives_finding_proposals() -> None:
    findings = _demo_findings()
    proposals = build_proposals(None, findings, _NIGHT_TOU, language="en")

    assert len(proposals) == len(findings)
    assert {item.source for item in proposals} == {"finding"}


def test_demo_with_tou_tariff_adds_the_ev_pair() -> None:
    proposals = build_proposals(demo_home_inventory(), (), _NIGHT_TOU, language="en")

    assert [item.id for item in proposals] == [
        _WINDOW_ID,
        _SETBACK_ID,
        "inventory:ev_off_peak_charging:switch.wallbox_charging",
    ]
    ev = proposals[-1]
    assert ev.impact_eur is None
    assert _times(ev) == ["22:00:00", "06:00:00"]
    assert [spec.actions[0].action for spec in ev.automations] == [
        "switch.turn_on",
        "switch.turn_off",
    ]
    assert "not fully charged" in _visible(ev)
    assert "really starts and stops charging" in _visible(ev)
    assert len(yaml.safe_load(render_yaml(ev.automations))) == 2


@pytest.mark.parametrize(
    ("tariff", "times"),
    [
        (_tou((0, 5, 0.08), (6, 21, 0.2), (22, 23, 0.08)), ["22:00:00", "06:00:00"]),
        (_tou((0, 17, 0.2), (18, 23, 0.08)), ["18:00:00", "00:00:00"]),
        (_tou((0, 5, 0.08), (6, 23, 0.2)), ["00:00:00", "06:00:00"]),
        (
            _tou((0, 1, 0.3), (2, 3, 0.1), (4, 5, 0.1), (6, 23, 0.3)),
            ["02:00:00", "06:00:00"],
        ),
    ],
)
def test_cheapest_window_times(tariff: TariffConfig, times: list[str]) -> None:
    (proposal,) = _build(_charger(), tariff=tariff)
    assert _times(proposal) == times


@pytest.mark.parametrize(
    "tariff",
    [
        DEMO_TARIFF,
        TariffConfig(kind="sensor", import_price_entity="sensor.price"),
        _tou((0, 11, 0.2), (12, 23, 0.2)),
        _tou((0, 3, 0.1), (4, 11, 0.2), (12, 15, 0.1), (16, 23, 0.2)),
    ],
    ids=["flat", "sensor", "equal", "split"],
)
def test_no_ev_automation_without_one_cheap_window(tariff: TariffConfig) -> None:
    assert _build(_charger(), tariff=tariff) == ()


@pytest.mark.parametrize(
    "chargers",
    [
        (),
        (_charger(), _charger("switch.other", "unavailable")),
        (_charger(), _charger("switch.other")),
        (_charger(state="unavailable"),),
        (_entity("switch.wallbox_pause", "ev_other", "off"),),
        (_charger(), _entity("switch.wallbox_pause", "ev_other", "off")),
    ],
)
def test_no_ev_automation_without_one_available_charger(
    chargers: tuple[InventoryEntity, ...],
) -> None:
    assert _build(*chargers) == ()


def test_setback_lowers_by_one_degree_and_restores() -> None:
    (proposal,) = _build(_climate(temperature=20.3))

    assert [spec.actions[0].temperature for spec in proposal.automations] == [19.3, 20.3]
    assert _times(proposal) == ["23:00:00", "07:00:00"]
    for spec in proposal.automations:
        assert spec.conditions == (AutomationCondition(entity_id=_CLIMATE, state="heat"),)
    assert proposal.impact_eur is None
    assert "template defaults" in proposal.summary
    assert "seen at scan time" in proposal.summary


@pytest.mark.parametrize("temperature", [17.0, 28.0])
def test_setback_accepts_the_range_edges(temperature: float) -> None:
    assert [item.id for item in _build(_climate(temperature=temperature))] == [_SETBACK_ID]


@pytest.mark.parametrize(
    "climate",
    [
        _climate(temperature=70.0),
        _climate(temperature=16.0),
        _climate(temperature=28.5),
        _climate(temperature=None),
        _climate(temperature=float("nan")),
        _climate("cool"),
        _climate("cool", hvac_action="cooling"),
        _climate("auto"),
        _climate("heat_cool"),
        _climate("off"),
        _climate("unavailable"),
    ],
    ids=lambda item: f"{item.state}-{item.temperature}",
)
def test_no_setback_for_unsuitable_climate(climate: InventoryEntity) -> None:
    assert _build(climate) == ()


@pytest.mark.parametrize("action", ["heating", "preheating"])
def test_open_windows_are_listed_in_one_proposal(action: str) -> None:
    other = _entity("binary_sensor.attic", "opening", "on", device_class="window")
    proposal = _build(_window(), other, _climate("auto", hvac_action=action))[0]

    assert proposal.id == _WINDOW_ID
    assert proposal.kind == "manual"
    assert proposal.impact_eur is None
    assert proposal.affected_entities == (other.entity_id, "binary_sensor.window", _CLIMATE)
    assert len(proposal.steps) == 2
    assert "cannot tell whether the window is in the heated room" in proposal.summary


@pytest.mark.parametrize(
    ("window", "climate"),
    [
        (_window("off"), _climate("auto", hvac_action="heating")),
        (_window("unavailable"), _climate("auto", hvac_action="heating")),
        (_window(device_class="door"), _climate("auto", hvac_action="heating")),
        (_window(), _climate("auto", hvac_action="idle")),
        (_window(), _climate("cool", hvac_action="cooling")),
        (_window(), _climate("unavailable", hvac_action="heating")),
    ],
)
def test_no_window_proposal(window: InventoryEntity, climate: InventoryEntity) -> None:
    assert _build(window, climate) == ()


def _from_raw(*states: tuple[str, str, str | None]) -> tuple[Proposal, ...]:
    """Proposals for ``(entity_id, name, device_class)`` states, through the real pipeline."""
    raw = [
        {
            "entity_id": entity_id,
            "state": "on",
            "attributes": {"friendly_name": name, "device_class": device_class},
        }
        for entity_id, name, device_class in states
    ]
    registry = [{"entity_id": item["entity_id"], "platform": "demo"} for item in raw]
    inventory = classify_states(sanitize_states(raw, registry))
    return build_proposals(inventory, (), _NIGHT_TOU, language="en")


@pytest.mark.parametrize(
    ("entity_id", "name", "device_class"),
    [
        ("switch.zappi_boost", "Zappi boost", None),
        ("switch.wallbox_pause", "Wallbox pause", None),
        ("switch.wallbox_resume", "Wallbox resume", None),
        ("switch.openevse_solar_divert", "OpenEVSE solar divert", None),
        ("switch.easee_smart_charging", "Easee smart charging", None),
        ("switch.wallbox_eco_smart", "Wallbox eco smart", None),
        ("switch.openevse_sleep_mode", "OpenEVSE sleep mode", None),
        ("switch.openevse_manual_override", "m", None),
        ("switch.evse_disable", "d", None),
        ("switch.wallbox_bloqueo", "Wallbox bloqueo", None),
        ("switch.easee_permanent_cable_lock", "x", None),
        ("switch.keba_authentication", "k", None),
        ("switch.ohme_max_charge", "Max charge", None),
        ("switch.ohme_require_approval", "r", None),
        ("switch.ohme_price_cap", "p", None),
        ("switch.wallbox_child_lock", "c", None),
        ("switch.wallbox_luz", "Luz wallbox", None),
        ("switch.zappi_fan", "f", None),
        ("switch.garage_ev_charger_plug", "EV charger plug", None),
        ("switch.wall_connector_heater", "h", None),
        ("switch.wallbox_debug_logging", "dbg", None),
        ("switch.wallbox_notifications", "n", None),
        ("switch.router_next_to_wallbox", "Router next to wallbox", None),
        ("switch.garage_freezer", "Freezer by the wallbox", "outlet"),
        ("switch.garage_freezer", "Freezer by the wallbox", None),
        ("switch.wallbox_stop", "Wallbox stop", None),
        ("switch.wallbox_charge_schedule", "Wallbox charge schedule", None),
        ("switch.plug", "Plug", "outlet"),
        ("switch.boiler_boost", "Boiler boost", None),
    ],
)
def test_no_plug_boiler_or_boost_automations(
    entity_id: str, name: str, device_class: str | None
) -> None:
    proposals = _from_raw((entity_id, name, device_class))
    assert [item for item in proposals if item.kind == "automation"] == []


def test_a_legitimate_charger_switch_does_get_an_automation() -> None:
    (proposal,) = _from_raw(("switch.wallbox_charging", "Wallbox", None))
    assert proposal.code == "ev_off_peak_charging"
    assert proposal.affected_entities == ("switch.wallbox_charging",)


@pytest.mark.parametrize(
    ("language", "expected"), [("en", "usual daytime setpoint"), ("es", "consigna diurna")]
)
def test_setback_asks_to_check_the_scanned_setpoint(language: str, expected: str) -> None:
    (proposal,) = _build(_climate(temperature=20.0), language=language)
    (step,) = [step for step in proposal.steps if expected in step]
    assert "20 \u00b0C" in step


def test_overnight_ev_and_unknown_findings_give_nothing() -> None:
    findings = (
        _finding("overnight_ev_charging", date="2026-06-18"),
        _finding("something_new", 5.0),
    )
    assert _build(findings=findings) == ()


@pytest.mark.parametrize(
    ("code", "kind"),
    [
        ("high_overnight_baseload", "extra_cost"),
        ("ev_charging_expensive_hours", "potential_savings"),
        ("ev_charging_vs_surplus", "potential_savings"),
    ],
)
def test_impact_is_copied_and_labelled(code: str, kind: str) -> None:
    (proposal,) = _build(findings=(_finding(code, 0.4321, date="2026-06-18"),))
    assert (proposal.impact_eur, proposal.impact_kind) == (0.4321, kind)

    (without,) = _build(findings=(_finding(code, date="2026-06-18"),))
    assert (without.impact_eur, without.impact_kind) == (None, None)


def test_ids_are_unique_for_repeated_codes() -> None:
    findings = (
        _finding("high_overnight_baseload", 1.0, date="2026-06-18"),
        _finding("high_overnight_baseload", 2.0, date="2026-06-19"),
        _finding("sensor_unavailable", entity_id="sensor.a"),
        _finding("sensor_unavailable", entity_id="sensor.b"),
    )
    ids = [item.id for item in _build(findings=findings)]
    assert len(set(ids)) == 4


@pytest.mark.parametrize("entity", ["price sensor", "tibber:energy"])
def test_implausible_entity_is_not_listed_as_affected(entity: str) -> None:
    (proposal,) = _build(findings=(_finding("price_data_gaps", entity_id=entity),))
    assert proposal.affected_entities == ()


@pytest.mark.parametrize(
    ("note", "mentions_ev_excluded"),
    [("The EV charger does not explain the remaining overnight cost.", True), ("x", False)],
)
def test_baseload_wording(note: str, mentions_ev_excluded: bool) -> None:
    finding = _finding("high_overnight_baseload", 1.0, date="2026-06-18", note=note)
    (english,) = _build(findings=(finding,))
    (spanish,) = _build(findings=(finding,), language="es")

    assert "extra electricity cost, not savings" in english.summary
    assert "coste extra de electricidad, no un ahorro" in spanish.summary
    assert ("does not explain" in english.steps[0]) is mentions_ev_excluded
    assert ("no explica" in spanish.steps[0]) is mentions_ev_excluded


def test_languages_differ_only_in_text() -> None:
    findings = [*_demo_findings(), _finding("ev_charging_expensive_hours", 1.0)]
    findings.append(_finding("price_data_gaps", missing_hours=2, entity_id="sensor.price"))
    inventory = demo_home_inventory()
    english = build_proposals(inventory, findings, _NIGHT_TOU, language="en")
    spanish = build_proposals(inventory, findings, _NIGHT_TOU, language="es")

    text_fields = {"title", "summary", "steps", "automations"}
    for en, es in zip(english, spanish, strict=True):
        assert en.model_dump(exclude=text_fields) == es.model_dump(exclude=text_fields)
        assert [(s.triggers, s.conditions, s.actions) for s in en.automations] == [
            (s.triggers, s.conditions, s.actions) for s in es.automations
        ]
        assert en.title != es.title
        assert en.summary != es.summary
        assert set(en.steps).isdisjoint(es.steps)
        for note in (finding.evidence.get("note") for finding in findings):
            assert note is None or str(note) not in _visible(es)


@pytest.mark.parametrize("name", [None, "", "  ", "Charger [REDACTED]"])
def test_unusable_name_falls_back_to_entity_id(name: str | None) -> None:
    (proposal,) = _build(_charger(friendly_name=name))
    assert f"turn {_CHARGER} on" in proposal.summary
    assert "REDACTED" not in _visible(proposal)


def test_hostile_name_is_one_plain_line_and_ids_ignore_it() -> None:
    name = "{name} {{ states('x') }}\n# <b>\x00"
    (proposal,) = _build(_climate(friendly_name=name))
    (plain,) = _build(_climate(temperature=19.0))

    assert proposal.id == plain.id
    assert proposal.automations[0].alias == (
        f"Night setback: {{name}} {{{{ states('x') }}}} # <b> ({_CLIMATE})"
    )
    assert yaml.safe_load(render_yaml(proposal.automations))


def test_result_is_independent_of_entity_order() -> None:
    entities = demo_home_inventory().entities
    findings = tuple(_demo_findings())

    assert _build(*entities, findings=findings) == _build(*reversed(entities), findings=findings)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (("switch.easee_charging", "Easee charging"), ("switch.wallbox_pulsar_plus", "Pulsar")),
        (("switch.garage_wallbox", "Garage wallbox"), ("switch.wallbox_ana", "Wallbox Ana")),
        (("switch.wallbox_charging", "Wallbox"), ("switch.wallbox_pause", "Wallbox pause")),
        (("switch.wallbox_charging", "Wallbox"), ("switch.wallbox_lock", "Wallbox lock")),
        (("switch.zappi_charging", "Zappi"), ("switch.zappi_boost", "Zappi boost")),
        (("switch.wallbox_charging", "Wallbox"), ("switch.go_e_charger", "Garage")),
        (("switch.wallbox_charging", "Wallbox"), ("switch.go_e_charger", "go e charger")),
        (("switch.wallbox_charging", "Wallbox"), ("switch.relay_2", "EV-Charger")),
        (("switch.wallbox_charging", "Wallbox"), ("switch.relay_2", "Wall-Connector")),
        (("switch.wallbox_charging", "Wallbox"), ("switch.cargador_coche", "Cargador coche")),
        (("switch.wallbox_charging", "Wallbox"), ("switch.relay_2", "Cargador del coche")),
        (("switch.wallbox_charging", "Wallbox"), ("switch.relay_2", "Cargador VE")),
        (("switch.wallbox_charging", "Wallbox"), ("switch.relay_2", "Cargador del veh\u00edculo")),
    ],
)
def test_every_charger_switch_counts_towards_ambiguity(
    first: tuple[str, str], second: tuple[str, str]
) -> None:
    assert _from_raw((*first, None), (*second, None)) == ()


@pytest.mark.parametrize(
    "name",
    [
        "Wallbox circuit also feeds the freezer " * 4,
        "Wallbox \U0001f512",
        "Wallbox \u2298",
        "Wallbox \u20ac",
        "Wallbox \U0001fae9",
        "Wallbox \u0378",
        "Wallbox \ue000",
    ],
)
def test_unreadable_names_block_the_charger_automation(name: str) -> None:
    assert _from_raw(("switch.wallbox", name, None)) == ()


@pytest.mark.parametrize("key", ["name", "original_name"])
@pytest.mark.parametrize("value", ["Child lock", "Wallbox " * 20, "Wallbox \u0378"])
def test_registry_names_block_the_charger_automation(key: str, value: str) -> None:
    raw = [{"entity_id": "switch.wallbox", "state": "on", "attributes": {}}]
    registry = [{"entity_id": "switch.wallbox", key: value}]
    inventory = classify_states(sanitize_states(raw, registry))
    assert inventory.counts() == {"ev_other": 1}
    assert build_proposals(inventory, (), _NIGHT_TOU, language="en") == ()


_LOST_NAMES = ["Easee " + "x" * 130, "Easee@garage"]


@pytest.mark.parametrize("key", ["friendly_name", "name", "original_name"])
@pytest.mark.parametrize("value", _LOST_NAMES)
def test_charger_with_a_lost_name_blocks_the_automation(key: str, value: str) -> None:
    raw = [
        {"entity_id": "switch.wallbox_charging", "state": "off", "attributes": {}},
        {"entity_id": "switch.relay_2", "state": "off", "attributes": {}},
    ]
    registry = []
    if key == "friendly_name":
        raw[1]["attributes"] = {key: value}
    else:
        registry = [{"entity_id": "switch.relay_2", key: value}]
    inventory = classify_states(sanitize_states(raw, registry))
    assert inventory.counts() == {"ev_control": 1, "ev_other": 1}
    assert build_proposals(inventory, (), _NIGHT_TOU, language="en") == ()


def test_charger_named_only_by_entity_id_counts_despite_an_excluded_lost_name() -> None:
    raw = [
        {
            "entity_id": "switch.wallbox",
            "state": "off",
            "attributes": {"friendly_name": "Phone a@b"},
        }
    ]
    inventory = classify_states(sanitize_states(raw))
    assert inventory.counts() == {"ev_other": 1}
    assert build_proposals(inventory, (), _NIGHT_TOU, language="en") == ()


@pytest.mark.parametrize("name", ["Pump " + "x" * 130, "Pump@garage", "Relay 2"])
def test_other_switch_does_not_block_the_automation(name: str) -> None:
    proposals = _from_raw(
        ("switch.wallbox_charging", "Wallbox", None), ("switch.relay_2", name, None)
    )
    assert [item.affected_entities for item in proposals] == [("switch.wallbox_charging",)]


@pytest.mark.parametrize(
    ("entity_id", "name"),
    [
        ("switch.relay_2", "EV 2 charger"),
        ("switch.ev_2_charger", None),
        ("switch.relay_2", "EV2 charger"),
        ("switch.relay_2", "Car 2 charger"),
        ("switch.relay_2", "Cargador 2 del coche"),
    ],
)
def test_numbered_charger_counts_but_is_not_automated(entity_id: str, name: str | None) -> None:
    assert _from_raw(("switch.wallbox_charging", "Wallbox", None), (entity_id, name, None)) == ()
    assert _from_raw((entity_id, name, None)) == ()


@pytest.mark.parametrize("key", ["name", "original_name"])
def test_charger_named_only_in_the_registry_counts(key: str) -> None:
    raw = [
        {"entity_id": "switch.wallbox_charging", "state": "off", "attributes": {}},
        {
            "entity_id": "switch.relay_2",
            "state": "off",
            "attributes": {"friendly_name": "Garage left"},
        },
    ]
    registry = [{"entity_id": "switch.relay_2", "name": "Garage left", key: "Easee"}]
    inventory = classify_states(sanitize_states(raw, registry))
    assert inventory.counts() == {"ev_control": 1, "ev_other": 1}
    assert build_proposals(inventory, (), _NIGHT_TOU, language="en") == ()


def test_every_registry_only_charger_is_counted() -> None:
    raw = [
        {"entity_id": f"switch.relay_{number}", "state": "off", "attributes": {}}
        for number in (1, 2)
    ]
    registry = [
        {"entity_id": "switch.relay_1", "name": "Easee"},
        {"entity_id": "switch.relay_2", "original_name": "Zaptec"},
    ]
    inventory = classify_states(sanitize_states(raw, registry))
    assert inventory.counts() == {"ev_other": 2}
    assert build_proposals(inventory, (), _NIGHT_TOU, language="en") == ()


_UNREADABLE = [
    "Wallbox \u203c",
    "Wallbox \u3030",
    "Wallbox 1\ufe0f\u20e3",
    "Wallbox \ud800",
    "Wallbox 1\u0301",
]


@pytest.mark.parametrize("key", ["friendly_name", "name", "original_name"])
@pytest.mark.parametrize("value", _UNREADABLE)
def test_unreadable_characters_block_the_charger_automation(key: str, value: str) -> None:
    attributes = {key: value} if key == "friendly_name" else {}
    raw = [{"entity_id": "switch.wallbox", "state": "on", "attributes": attributes}]
    registry = [] if key == "friendly_name" else [{"entity_id": "switch.wallbox", key: value}]
    inventory = classify_states(sanitize_states(raw, registry))
    assert inventory.counts() == {"ev_other": 1}
    assert build_proposals(inventory, (), _NIGHT_TOU, language="en") == ()


@pytest.mark.parametrize(
    "name",
    [
        "Wallbox 1",
        "Cargador coche",
        "Easee garage",
        "Wallbox-garage",
        "Wallbox_1",
        "Easee.garage",
        "Garage: wallbox",
        "Wallbox/EV",
        "Wallbox 'garage'",
        "Cargador vehi\u0301culo",
    ],
)
def test_readable_charger_names_still_get_an_automation(name: str) -> None:
    (proposal,) = _from_raw(("switch.wallbox", name, None))
    assert proposal.affected_entities == ("switch.wallbox",)


def test_payload_hash_ignores_language_and_friendly_name() -> None:
    inventory = demo_home_inventory()
    renamed = HomeInventory(
        entities=tuple(replace(item, friendly_name="Renamed") for item in inventory.entities)
    )
    findings = _demo_findings()
    english, spanish, other_names = (
        build_proposals(home, findings, _NIGHT_TOU, language=language)
        for home, language in ((inventory, "en"), (inventory, "es"), (renamed, "en"))
    )

    assert {item.kind for item in english} == {"manual", "automation"}
    hashes = [payload_hash(item) for item in english]
    assert [payload_hash(item) for item in spanish] == hashes
    assert [payload_hash(item) for item in other_names] == hashes


def _switch_hash(action: str) -> str:
    spec = _spec(conditions=(), actions=(AutomationAction(action=action, entity_id=_CHARGER),))
    return payload_hash(_automation(affected_entities=(_CHARGER,), automations=(spec,)))


def test_payload_hash_changes_with_setpoint_time_action_and_condition() -> None:
    setpoint = AutomationAction(
        action="climate.set_temperature", entity_id=_CLIMATE, temperature=18.5
    )
    specs = (
        _spec(),
        _spec(actions=(setpoint,)),
        _spec(triggers=(AutomationTrigger(at="22:00:00"),)),
        _spec(conditions=(AutomationCondition(entity_id=_CLIMATE, state="off"),)),
        _spec(conditions=()),
    )
    hashes = [payload_hash(_automation(automations=(spec,))) for spec in specs]

    assert len(set(hashes)) == len(specs)
    assert _switch_hash("switch.turn_on") != _switch_hash("switch.turn_off")


def test_payload_hash_ignores_evidence_and_impact() -> None:
    plain = _automation(affected_entities=(_CLIMATE, _CHARGER))
    other = _automation(
        id="another",
        source="finding",
        title="Other title",
        summary="Other summary",
        steps=("Other step",),
        affected_entities=(_CHARGER, _CLIMATE),
        evidence={"date": "2026-06-18"},
        impact_eur=1.5,
        impact_kind="extra_cost",
        automations=(_spec(alias="Other alias", description="Other description"),),
    )

    assert payload_hash(plain) == payload_hash(other)


def test_payload_hash_covers_every_non_text_spec_field() -> None:
    changed: dict[str, Any] = {
        "triggers": (AutomationTrigger(at="22:00:00"),),
        "conditions": (),
        "actions": (
            AutomationAction(
                action="climate.set_temperature", entity_id=_CLIMATE, temperature=18.5
            ),
        ),
    }
    # A new spec field fails here until it is shown to change the hash.
    assert set(AutomationSpec.model_fields) == {"alias", "description", *changed}
    base = payload_hash(_automation())
    for name, value in changed.items():
        assert payload_hash(_automation(automations=(_spec(**{name: value}),))) != base, name

    # The exact hashed bytes, including the fixed ``mode`` of the rendered automation.
    canonical = (
        '{"affected_entities":["climate.living_room"],"automations":[{'
        '"actions":[{"action":"climate.set_temperature","data":{"temperature":19.0},'
        '"target":{"entity_id":"climate.living_room"}}],'
        '"conditions":[{"condition":"state","entity_id":"climate.living_room","state":"heat"}],'
        '"mode":"single","triggers":[{"at":"23:00:00","trigger":"time"}]}],'
        '"code":"night_setback","kind":"automation"}'
    )
    assert base == hashlib.sha256(canonical.encode()).hexdigest()


def test_payload_hash_includes_a_later_ha_key_by_default() -> None:
    class _WithExtra(AutomationSpec):
        def to_ha_dict(self) -> dict[str, object]:
            return {**super().to_ha_dict(), "max_exceeded": "silent"}

    later = _WithExtra(**_spec().model_dump())

    assert payload_hash(_automation(automations=(later,))) != payload_hash(_automation())


def test_payload_hash_depends_on_kind_code_and_entities() -> None:
    hashes = {
        payload_hash(item)
        for item in (
            _manual(),
            _manual(code="other"),
            _manual(affected_entities=(_CLIMATE,)),
            _automation(code="close_window"),
        )
    }

    assert len(hashes) == 4


def test_payload_hash_refuses_a_non_finite_number() -> None:
    action = AutomationAction.model_construct(
        action="climate.set_temperature", entity_id=_CLIMATE, temperature=float("nan")
    )
    with pytest.raises(ValueError, match="JSON"):
        payload_hash(_automation(automations=(_spec(actions=(action,)),)))


def _night(entity_id: str = _CLIMATE, **evidence: Any) -> Finding:
    values: dict[str, Any] = {
        "heating_nights": 4,
        "known_nights": 6,
        "median_day_setpoint_c": 21.0,
        "median_night_setpoint_c": 20.5,
        "median_evening_setpoint_c": 21.0,
        # Permissive limits; the veto has its own tests in test_setback_veto.py.
        "min_setpoint_23_07_c": 28.0,
        "min_setpoint_07_c": 28.0,
    }
    values = {k: v for k, v in (values | evidence).items() if v is not None}
    return _finding("overnight_heating", entity_id=entity_id, **values)


def _day(entity_id: str = _CLIMATE, **evidence: Any) -> Finding:
    values: dict[str, Any] = {
        "high_days": 4,
        "known_days": 7,
        "median_setpoint_c": 22.0,
        "action_known_days": 7,
        "median_evening_setpoint_c": 22.0,
        "min_setpoint_09_17_c": 28.0,
        "min_setpoint_17_23_c": 28.0,
    }
    values = {k: v for k, v in (values | evidence).items() if v is not None}
    return _finding("high_daytime_setpoint", entity_id=entity_id, **values)


def _temperatures(proposal: Proposal) -> list[float | None]:
    return [spec.actions[0].temperature for spec in proposal.automations]


@pytest.mark.parametrize("state", ["heat", "off", "auto"])
def test_history_setback_is_one_card_with_the_snapshot_id(state: str) -> None:
    (proposal,) = _build(_climate(state, temperature=18.0), findings=(_night(), _night()))

    assert proposal.id == _SETBACK_ID
    assert proposal.kind == "automation"
    assert _times(proposal) == ["23:00:00", "07:00:00"]
    assert _temperatures(proposal) == [20.0, 21.0]
    assert proposal.impact_eur is None
    for spec in proposal.automations:
        assert spec.conditions == (AutomationCondition(entity_id=_CLIMATE, state="heat"),)


@pytest.mark.parametrize(
    ("evening", "night", "expected"),
    [
        (21.0, 17.0, [17.0, 21.0]),
        (21.2, 21.0, [20.0, 21.0]),
        (20.8, 19.3, [19.0, 20.5]),
        # Rounded down: 17.5 would raise a home that is at 17.25 overnight.
        (21.75, 17.25, [17.0, 21.5]),
    ],
)
def test_history_setback_never_raises_and_rounds_to_half_degrees(
    evening: float, night: float, expected: list[float]
) -> None:
    finding = _night(median_evening_setpoint_c=evening, median_night_setpoint_c=night)

    (proposal,) = _build(_climate("off"), findings=(finding,))

    assert _temperatures(proposal) == expected


def test_day_reduction() -> None:
    proposals = {item.code: item for item in _build(_climate("off"), findings=(_day(),))}

    proposal = proposals["climate_day_setback"]
    assert proposal.id == f"inventory:climate_day_setback:{_CLIMATE}"
    assert _times(proposal) == ["09:00:00", "17:00:00"]
    assert _temperatures(proposal) == [21.0, 22.0]
    for spec in proposal.automations:
        assert spec.conditions == (AutomationCondition(entity_id=_CLIMATE, state="heat"),)


def test_night_and_day_cards_do_not_share_an_id() -> None:
    proposals = _build(_climate(), findings=(_day(), _night()))

    assert [item.id for item in proposals] == [
        _SETBACK_ID,
        f"inventory:climate_day_setback:{_CLIMATE}",
    ]


@pytest.mark.parametrize(
    ("finding", "expected"),
    [
        (_night(median_evening_setpoint_c=17.0, median_night_setpoint_c=17.0), [16.0, 17.0]),
        (_night(median_evening_setpoint_c=28.0, median_night_setpoint_c=16.0), [16.0, 28.0]),
        (_day(median_evening_setpoint_c=28.0), [27.0, 28.0]),
    ],
)
def test_history_automation_accepts_the_bounds(finding: Finding, expected: list[float]) -> None:
    proposals = _build(_climate("off"), findings=(finding,))

    assert _temperatures(proposals[0]) == expected


@pytest.mark.parametrize(
    "finding",
    [
        _night(median_evening_setpoint_c=None),
        _night(median_night_setpoint_c=None),
        _night(median_evening_setpoint_c=16.5),
        _night(median_evening_setpoint_c=28.5),
        _night(median_night_setpoint_c=15.5),
        _night(median_night_setpoint_c=28.5),
        _day(median_evening_setpoint_c=None),
        _day(median_evening_setpoint_c=28.5),
        _day(median_evening_setpoint_c=21.0),  # not high in the evening
        _day(action_known_days=0),
    ],
)
def test_unusable_history_gives_only_a_manual_card(finding: Finding) -> None:
    proposals = _build(_climate("off"), findings=(finding,))

    (proposal,) = proposals
    assert proposal.kind == "manual"
    assert proposal.id == f"finding:{finding.code}:{_CLIMATE}"
    assert proposal.affected_entities == (_CLIMATE,)


@pytest.mark.parametrize("finding", [_night(), _day()], ids=["night", "day"])
@pytest.mark.parametrize(
    "entities",
    [
        (),
        (_climate("unavailable"),),
        (_climate("off", temperature=68.0),),
        (_climate("off", unit_of_measurement="\u00b0F"),),
    ],
    ids=["missing", "unavailable", "fahrenheit_value", "fahrenheit_unit"],
)
def test_no_history_automation_for_an_unsuitable_climate(
    entities: tuple[InventoryEntity, ...], finding: Finding
) -> None:
    (proposal,) = _build(*entities, findings=(finding,))

    assert proposal.kind == "manual"


def test_thermal_findings_without_inventory_are_manual_cards() -> None:
    proposals = build_proposals(None, (_night(), _day()), _NIGHT_TOU, language="en")

    assert [(item.kind, item.code) for item in proposals] == [
        ("manual", "overnight_heating"),
        ("manual", "high_daytime_setpoint"),
    ]


@pytest.mark.parametrize("finding", [_night(), _day()], ids=["night", "day"])
def test_history_automation_is_blocked_for_a_protected_entity(finding: Finding) -> None:
    entity_id = "climate.frost_guard"
    climate = _entity(entity_id, "climate", "off")
    evidence = finding.evidence | {"entity_id": entity_id}

    (proposal,) = _build(climate, findings=(finding.model_copy(update={"evidence": evidence}),))

    assert proposal.kind == "automation"
    decision = evaluate(proposal, load_default_policy(allow_automation_apply=True))
    assert decision.outcome == "blocked"


def test_history_ids_and_hashes_are_stable() -> None:
    first = _build(_climate("off"), findings=(_night(), _day()))
    second = _build(
        _climate("heat", temperature=19.0, friendly_name="Salon"),
        findings=(
            _night(heating_nights=5, median_evening_setpoint_c=21.1),
            _day(high_days=6, median_evening_setpoint_c=22.3),
        ),
        language="es",
    )

    assert [(item.id, payload_hash(item)) for item in first] == [
        (item.id, payload_hash(item)) for item in second
    ]


@pytest.mark.parametrize(
    "findings", [(_night(), _day()), (_night(median_evening_setpoint_c=None),)]
)
@pytest.mark.parametrize(
    ("language", "label"),
    [
        ("en", "Total gas in the last 7 days, not only heating: 12.3 m\u00b3."),
        ("es", "Gas total de los \u00faltimos 7 d\u00edas, no solo calefacci\u00f3n: 12.3 "
         "m\u00b3."),
    ],
)
def test_total_gas_is_shown_and_changes_no_id_or_hash(
    findings: tuple[Finding, ...], language: str, label: str
) -> None:
    home = HomeInventory(entities=(_climate("off"),))

    def build(gas: float | None) -> tuple[Proposal, ...]:
        return build_proposals(
            home,
            findings,
            _NIGHT_TOU,
            language=language,  # type: ignore[arg-type]
            total_gas_m3=gas,
        )

    plain, with_gas = build(None), build(12.34)

    for before, after in zip(plain, with_gas, strict=True):
        assert "m\u00b3" not in _visible(before)
        assert "total_gas_m3" not in before.evidence
        assert label in after.summary
        assert after.evidence["total_gas_m3"] == 12.34
        assert after.automations == before.automations
        assert (after.id, payload_hash(after)) == (before.id, payload_hash(before))


@pytest.mark.parametrize("gas", [float("nan"), float("inf"), -1.0])
def test_unusable_gas_figure_is_ignored(gas: float) -> None:
    home = HomeInventory(entities=(_climate("off"),))

    (proposal,) = build_proposals(home, (_night(),), _NIGHT_TOU, language="en", total_gas_m3=gas)

    assert "total_gas_m3" not in proposal.evidence


@pytest.mark.parametrize(
    ("findings", "en", "es"),
    [
        ((_night(),), "heated on 4 of 6 nights", "Calent\u00f3 4 de 6 noches"),
        ((_day(),), "set high on 4 of 7 days", "consigna alta 4 de 7 d\u00edas"),
        (
            (_night(median_evening_setpoint_c=None),),
            "No automation is offered",
            "No se ofrece automatizaci\u00f3n",
        ),
        (
            (_day(action_known_days=0),),
            "No automation is offered",
            "No se ofrece automatizaci\u00f3n",
        ),
    ],
    ids=["night", "day", "manual_night", "manual_day"],
)
def test_heating_cards_in_both_languages(
    findings: tuple[Finding, ...], en: str, es: str
) -> None:
    climate = _climate("off", friendly_name="Salon")
    (english,) = _build(climate, findings=findings)
    (spanish,) = _build(climate, findings=findings, language="es")

    assert en in english.summary and es in spanish.summary
    assert "Salon (climate.living_room)" in english.title
    for proposal in (english, spanish):
        assert "kWh" not in _visible(proposal) and "\u20ac" not in _visible(proposal)
        assert "{" not in _visible(proposal)
    assert payload_hash(english) == payload_hash(spanish)
