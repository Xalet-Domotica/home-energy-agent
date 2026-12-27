"""Read-only proposal contracts and their Home Assistant YAML rendering.

A proposal is a preview for a person to read. Nothing here writes to Home
Assistant, records a decision or calls a model. The automation models accept
only time triggers, state conditions and three actions, with no templates and
no free-form service data.

Rendered automations carry no ``id``, so a pasted copy is never taken for one
this add-on created.

:func:`build_proposals` is pure and deterministic. It returns, in this order:

1. one manual proposal per known finding, in the order of ``findings``;
2. at most one "window open while heating" manual proposal;
3. one night setback per eligible climate, by entity id;
4. at most one EV off-peak charging proposal.

Ids are built from codes, dates and entity ids only, so they do not change with
the language, the entity order, friendly names or current readings.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from decimal import Decimal
from typing import TYPE_CHECKING, Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from energy_advisor.constraints.engine import SAFE_SETPOINT_MAX, SAFE_SETPOINT_MIN
from energy_advisor.engine.proposal_text import Language, text

if TYPE_CHECKING:
    # Type hints only: these modules must not be loaded by importing this one.
    from energy_advisor.config import TariffConfig
    from energy_advisor.engine.detectors import Finding
    from energy_advisor.inventory.models import HomeInventory, InventoryEntity

# Night setback template defaults.
SETBACK_DEGREES = 1.0
SETBACK_AT = "23:00:00"
RESTORE_AT = "07:00:00"

_ENTITY_ID_PATTERN = r"[a-z0-9_]+\.[a-z0-9_]+"
_HEATING_ACTIONS = frozenset({"heating", "preheating"})
_DATA_FINDINGS = frozenset({"sensor_unavailable", "import_data_gaps", "price_data_gaps"})
_IMPACT_KINDS: dict[str, Literal["extra_cost", "potential_savings"]] = {
    "high_overnight_baseload": "extra_cost",
    "ev_charging_expensive_hours": "potential_savings",
    "ev_charging_vs_surplus": "potential_savings",
}

# HH:MM:SS on a 24-hour clock.
TimeOfDay = Annotated[str, Field(pattern=r"^([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]$")]
EntityId = Annotated[str, Field(pattern=f"^{_ENTITY_ID_PATTERN}$")]


class AutomationTrigger(BaseModel):
    """Fire at a fixed local time."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trigger: Literal["time"] = "time"
    at: TimeOfDay


class AutomationCondition(BaseModel):
    """Continue only while an entity is in one plain state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    condition: Literal["state"] = "state"
    entity_id: EntityId
    state: str = Field(pattern=r"^[a-z0-9_]+$")


class AutomationAction(BaseModel):
    """One allowed service call on one entity of the same domain."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: Literal["climate.set_temperature", "switch.turn_on", "switch.turn_off"]
    entity_id: EntityId
    # The only service data there is: the setpoint for climate.set_temperature.
    temperature: float | None = Field(default=None, strict=True, allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_shape(self) -> Self:
        if self.action.partition(".")[0] != self.entity_id.partition(".")[0]:
            raise ValueError(f"{self.action} cannot target {self.entity_id}")
        if (self.action == "climate.set_temperature") != (self.temperature is not None):
            raise ValueError("climate.set_temperature, and only it, takes a temperature")
        return self


class AutomationSpec(BaseModel):
    """One Home Assistant automation, always in ``single`` mode."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    alias: str = Field(min_length=1)
    description: str
    triggers: tuple[AutomationTrigger, ...] = Field(min_length=1)
    conditions: tuple[AutomationCondition, ...] = ()
    actions: tuple[AutomationAction, ...] = Field(min_length=1)

    def to_ha_dict(self) -> dict[str, object]:
        """Return the automation in Home Assistant's current configuration shape."""
        actions: list[dict[str, object]] = []
        for item in self.actions:
            step: dict[str, object] = {
                "action": item.action,
                "target": {"entity_id": item.entity_id},
            }
            if item.temperature is not None:
                step["data"] = {"temperature": item.temperature}
            actions.append(step)
        return {
            "alias": self.alias,
            "description": self.description,
            "triggers": [item.model_dump() for item in self.triggers],
            "conditions": [item.model_dump() for item in self.conditions],
            "actions": actions,
            "mode": "single",
        }


class Proposal(BaseModel):
    """Something a person can do by hand.

    ``automations`` is declared here, and kept empty, so that serialising an
    :class:`AutomationProposal` through a ``Proposal``-typed field keeps them.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    kind: Literal["manual", "automation"] = "manual"
    source: Literal["finding", "inventory"]
    code: str = Field(min_length=1)
    title: str
    summary: str
    steps: tuple[str, ...] = ()
    affected_entities: tuple[str, ...] = ()
    evidence: dict[str, float | int | str] = Field(default_factory=dict)
    # Copied unchanged from ``Finding.estimated_impact_eur``, never calculated here.
    impact_eur: float | None = Field(default=None, allow_inf_nan=False)
    impact_kind: Literal["extra_cost", "potential_savings"] | None = None
    automations: tuple[AutomationSpec, ...] = ()

    @model_validator(mode="after")
    def _check_contract(self) -> Self:
        automated = isinstance(self, AutomationProposal)
        if (self.kind == "automation") != automated:
            raise ValueError("kind 'automation' is for AutomationProposal, and only for it")
        if self.automations and not automated:
            raise ValueError("a manual proposal cannot carry automations")
        if (self.impact_eur is None) != (self.impact_kind is None):
            raise ValueError("impact_eur and impact_kind are set together or not at all")
        used = {
            item.entity_id
            for spec in self.automations
            for item in (*spec.conditions, *spec.actions)
        }
        if unlisted := used.difference(self.affected_entities):
            raise ValueError(f"entities missing from affected_entities: {sorted(unlisted)}")
        return self


class AutomationProposal(Proposal):
    """Automations reviewed as one unit, such as a start and stop pair."""

    kind: Literal["automation"] = "automation"
    automations: tuple[AutomationSpec, ...] = Field(min_length=1)


class _Dumper(yaml.SafeDumper):
    """``SafeDumper`` that also round-trips Unicode line separators."""


def _represent_str(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
    # PyYAML changes these in its plain and single-quoted styles. Double quotes escape them.
    style = '"' if any(char in value for char in "\x85\u2028\u2029") else None
    # Times are always quoted: a plain 10:30:00 typed over one loads as a base-60 integer.
    if re.fullmatch(r"[0-9]{2}:[0-9]{2}:[0-9]{2}", value):
        style = "'"
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_Dumper.add_representer(str, _represent_str)


def render_yaml(automations: Sequence[AutomationSpec]) -> str:
    """Render ``automations`` as list items for ``automations.yaml``."""
    return yaml.dump(
        [spec.to_ha_dict() for spec in automations],
        Dumper=_Dumper,
        sort_keys=False,
        allow_unicode=True,
    )


def payload_hash(proposal: Proposal) -> str:
    """SHA-256 hex digest of what ``proposal`` would do, ignoring its wording.

    It covers ``kind``, ``code``, the affected entities and each automation
    without ``alias`` and ``description``, so it does not change with the
    language, friendly names or the analysis window. It does not identify a
    proposal: two manual cards about different dates can share a hash.

    This is not the PR 3 approval digest, which must cover the exact spec sent
    to Home Assistant, text included.
    """
    automations: list[dict[str, object]] = []
    for spec in proposal.automations:
        config = spec.to_ha_dict()
        del config["alias"], config["description"]
        automations.append(config)
    canonical = json.dumps(
        {
            "kind": proposal.kind,
            "code": proposal.code,
            "affected_entities": sorted(proposal.affected_entities),
            "automations": automations,
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_proposals(
    inventory: HomeInventory | None,
    findings: Sequence[Finding],
    tariff: TariffConfig,
    *,
    language: Language,
) -> tuple[Proposal, ...]:
    """Turn findings and the home inventory into read-only proposals.

    ``inventory=None`` yields the finding proposals only. Euro figures are
    copied from findings and never calculated. An ambiguous or unsuitable
    device yields no proposal.
    """
    proposals: dict[str, Proposal] = {}
    for finding in findings:
        proposal = _finding_proposal(finding, language)
        if proposal is not None:
            proposals.setdefault(proposal.id, proposal)
    built = list(proposals.values())
    if inventory is None:
        return tuple(built)

    entities = sorted(inventory.entities, key=lambda item: item.entity_id)
    window = _open_window(entities, language)
    if window is not None:
        built.append(window)
    for entity in entities:
        setback = _night_setback(entity, language)
        if setback is not None:
            built.append(setback)
    charging = _off_peak_charging(entities, tariff, language)
    if charging is not None:
        built.append(charging)
    return tuple(built)


def _finding_proposal(finding: Finding, language: Language) -> Proposal | None:
    """One manual card, or ``None`` for informational and unknown codes."""
    code = finding.code
    impact_kind = _IMPACT_KINDS.get(code)
    if impact_kind is None and code not in _DATA_FINDINGS:
        return None
    evidence = dict(finding.evidence)
    date = str(evidence.get("date", ""))
    entity = str(evidence.get("entity_id", ""))
    values = {"date": date, "entity": entity, "hours": evidence.get("missing_hours", "?")}

    if code == "high_overnight_baseload":
        # The detector's note says so when EV charging was already subtracted.
        subtracted = "does not explain" in str(evidence.get("note", ""))
        keys = ("check_without_ev" if subtracted else "check", "act")
    else:
        keys = ("step",)
    impact = finding.estimated_impact_eur if impact_kind else None
    return Proposal(
        id=":".join(part for part in ("finding", code, date, entity) if part),
        source="finding",
        code=code,
        title=text(f"{code}.title", language, **values),
        summary=text(f"{code}.summary", language, **values),
        steps=tuple(text(f"{code}.{key}", language, **values) for key in keys),
        affected_entities=(entity,) if re.fullmatch(_ENTITY_ID_PATTERN, entity) else (),
        evidence=evidence,
        impact_eur=impact,
        impact_kind=impact_kind if impact is not None else None,
    )


def _label(entity: InventoryEntity) -> str:
    """``Name (entity_id)`` as one line of plain text, or just the id."""
    printable = "".join(c if c.isprintable() else " " for c in entity.friendly_name or "")
    name = " ".join(printable.split())
    if not name or "[REDACTED]" in name:
        return entity.entity_id
    return f"{name} ({entity.entity_id})"


def _open_window(entities: Sequence[InventoryEntity], language: Language) -> Proposal | None:
    # Windows only: a "door" sensor may well be the fridge.
    windows = [
        item
        for item in entities
        if item.domain == "binary_sensor"
        and item.device_class == "window"
        and item.available
        and item.state == "on"
    ]
    heating = [
        item
        for item in entities
        if item.domain == "climate" and item.available and item.hvac_action in _HEATING_ACTIONS
    ]
    if not windows or not heating:
        return None
    code = "window_open_while_heating"
    return Proposal(
        id=f"inventory:{code}",
        source="inventory",
        code=code,
        title=text(f"{code}.title", language),
        summary=text(f"{code}.summary", language),
        steps=tuple(text(f"{code}.step", language, name=_label(item)) for item in windows),
        affected_entities=tuple(item.entity_id for item in (*windows, *heating)),
    )


def _night_setback(entity: InventoryEntity, language: Language) -> AutomationProposal | None:
    """Lower a heating climate overnight and restore its scanned setpoint."""
    current = entity.temperature
    if entity.domain != "climate" or not entity.available or entity.state != "heat":
        return None
    if current is None or not math.isfinite(current):
        return None
    target = float(Decimal(str(current)) - Decimal(str(SETBACK_DEGREES)))
    if not all(SAFE_SETPOINT_MIN <= value <= SAFE_SETPOINT_MAX for value in (current, target)):
        return None

    code = "climate_night_setback"
    values = {
        "name": _label(entity),
        "current": f"{current:g}",
        "target": f"{target:g}",
        "delta": f"{SETBACK_DEGREES:g}",
        "night": SETBACK_AT[:5],
        "morning": RESTORE_AT[:5],
    }
    specs = tuple(
        AutomationSpec(
            alias=text(f"{code}.{part}_alias", language, **values),
            description=text(f"{code}.{part}_description", language, **values),
            triggers=(AutomationTrigger(at=at),),
            conditions=(AutomationCondition(entity_id=entity.entity_id, state="heat"),),
            actions=(
                AutomationAction(
                    action="climate.set_temperature",
                    entity_id=entity.entity_id,
                    temperature=temperature,
                ),
            ),
        )
        for part, at, temperature in (
            ("lower", SETBACK_AT, target),
            ("restore", RESTORE_AT, float(current)),
        )
    )
    return AutomationProposal(
        id=f"inventory:{code}:{entity.entity_id}",
        source="inventory",
        code=code,
        title=text(f"{code}.title", language, **values),
        summary=text(f"{code}.summary", language, **values),
        steps=tuple(
            text(f"{code}.{key}", language, **values)
            for key in ("step_setpoint", "step_review", "step_conflicts", "step_paste")
        ),
        affected_entities=(entity.entity_id,),
        automations=specs,
    )


def _cheapest_window(tariff: TariffConfig) -> tuple[int, int] | None:
    """``(start, stop)`` hours of the single cheapest window of a TOU tariff.

    The window is circular, so it may cross midnight; ``stop`` is the first
    hour after it. ``None`` when every hour costs the same or the cheapest
    hours are split into several windows.
    """
    if tariff.kind != "tou":
        return None
    rates = [tariff.import_rate_for_hour(hour) for hour in range(24)]
    lowest = min(rates)
    cheap = {hour for hour, rate in enumerate(rates) if rate == lowest}
    starts = [hour for hour in sorted(cheap) if (hour - 1) % 24 not in cheap]
    if len(starts) != 1:
        return None
    return starts[0], (starts[0] + len(cheap)) % 24


def _off_peak_charging(
    entities: Sequence[InventoryEntity],
    tariff: TariffConfig,
    language: Language,
) -> AutomationProposal | None:
    window = _cheapest_window(tariff)
    # Unavailable and non-automatable charger switches still count: with two of
    # them the target is ambiguous.
    chargers = [item for item in entities if item.capability in ("ev_control", "ev_other")]
    if window is None or len(chargers) != 1:
        return None
    charger = chargers[0]
    if charger.capability != "ev_control" or charger.domain != "switch" or not charger.available:
        return None

    code = "ev_off_peak_charging"
    start, stop = (f"{hour:02d}:00" for hour in window)
    values = {"name": _label(charger), "start": start, "stop": stop}
    specs = tuple(
        AutomationSpec(
            alias=text(f"{code}.{part}_alias", language, **values),
            description=text(f"{code}.{part}_description", language, **values),
            triggers=(AutomationTrigger(at=f"{at}:00"),),
            actions=(AutomationAction(action=action, entity_id=charger.entity_id),),
        )
        for part, at, action in (
            ("start", start, "switch.turn_on"),
            ("stop", stop, "switch.turn_off"),
        )
    )
    return AutomationProposal(
        id=f"inventory:{code}:{charger.entity_id}",
        source="inventory",
        code=code,
        title=text(f"{code}.title", language),
        summary=text(f"{code}.summary", language, **values),
        steps=tuple(
            text(f"{code}.{key}", language, **values)
            for key in ("step_switch", "step_partial", "step_paste")
        ),
        affected_entities=(charger.entity_id,),
        automations=specs,
    )
