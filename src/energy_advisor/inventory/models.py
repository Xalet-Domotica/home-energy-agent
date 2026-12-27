"""Public result and error types for Home Assistant discovery."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from energy_advisor.config import AdvisorConfig
from energy_advisor.ha_client import HomeAssistantError


class DiscoveryError(HomeAssistantError):
    """Energy Dashboard discovery failed, or the prefs cannot form a config."""


@dataclass(frozen=True, slots=True)
class DiscoveryResult:
    """Mapped advisor config plus diagnostics that YAML cannot hold.

    ``inventory`` is ``None`` when the home was not scanned, and an empty
    :class:`HomeInventory` when it was and nothing relevant was found.
    """

    config: AdvisorConfig | None
    warnings: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    yaml_text: str = ""
    raw_prefs: Mapping[str, Any] = field(default_factory=dict)
    inventory: HomeInventory | None = None


# State strings that mean there is no reading.
UNAVAILABLE_STATES = frozenset({"", "unavailable", "unknown", "none", "null"})

Capability = Literal[
    "automation",  # any automation
    "battery",  # battery charge sensor, in percent
    "climate",  # any climate device
    "energy",  # energy meter sensor
    "ev_control",  # switch that controls an EV charger
    # Any other switch of an EV charger (pause, lock, unrecognized name). It counts
    # as a charger, so the target is ambiguous, and is never automated.
    "ev_other",
    "gas",  # gas meter sensor
    "opening",  # window, door or opening binary sensor
    "plug",  # switchable plug or socket
    "power",  # instantaneous power sensor
    "price",  # electricity price sensor, EUR per kWh
    "setpoint",  # temperature number
    "temperature",  # temperature sensor
    "water",  # water meter sensor
    "water_heater",  # any water heater
]


@dataclass(frozen=True, slots=True)
class InventoryEntity:
    """A privacy-safe entity and the one energy capability it offers."""

    entity_id: str
    domain: str
    state: str
    capability: Capability
    device_class: str | None = None
    unit_of_measurement: str | None = None
    state_class: str | None = None
    friendly_name: str | None = None
    temperature: float | None = None  # target temperature, in the device's own unit
    hvac_action: str | None = None

    @property
    def available(self) -> bool:
        """Whether the entity is reporting a state."""
        return self.state.strip().lower() not in UNAVAILABLE_STATES


@dataclass(frozen=True, slots=True)
class HomeInventory:
    """Energy-relevant entities, sorted by entity id.

    Entities that are not reporting are included, also by :meth:`by_capability`
    and :meth:`counts`. Check ``available`` before proposing an action on one,
    and count unavailable devices when deciding whether a target is ambiguous.
    """

    entities: tuple[InventoryEntity, ...] = ()

    def by_capability(self, capability: Capability) -> tuple[InventoryEntity, ...]:
        return tuple(entity for entity in self.entities if entity.capability == capability)

    def counts(self) -> dict[str, int]:
        """Entities per capability, keys in alphabetical order, zero counts omitted."""
        counted = Counter(entity.capability for entity in self.entities)
        return {capability: counted[capability] for capability in sorted(counted)}
