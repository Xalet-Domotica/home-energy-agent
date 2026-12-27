"""Read-only Home Assistant Energy Dashboard discovery.

Orchestrates discovery and enriches the result with battery percent and EV
charger sensors. The Home Assistant reads and secret redaction live in
``energy_advisor.inventory.transport``, the preference mapping in
``energy_advisor.inventory.energy_prefs``, and the sensor detection heuristics
in ``energy_advisor.inventory.classifier``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import httpx

from energy_advisor.ha_env import resolve_home_assistant_auth
from energy_advisor.inventory.classifier import (
    _detect_battery_soc,
    _detect_ev_charger,
    _index_devices,
    _index_entities,
    _index_states,
)
from energy_advisor.inventory.energy_prefs import (
    _text,
    config_to_yaml,
    map_energy_prefs,
)
from energy_advisor.inventory.models import DiscoveryResult
from energy_advisor.inventory.transport import (
    SocketFactory,
    StatesFetcher,
    _load_states,
    _optional_skip_note,
    fetch_discovery_snapshot,
)


def discover_from_env(
    *,
    socket_factory: SocketFactory | None = None,
    timeout: float = 15.0,
    states_fetcher: StatesFetcher | None = None,
    http_transport: httpx.BaseTransport | None = None,
) -> DiscoveryResult:
    """Discover Energy Dashboard prefs using the environment credentials.

    Standalone installs use ``HA_URL`` and ``HA_TOKEN``. When those are unset
    and ``SUPERVISOR_TOKEN`` is present, discovery talks to the Supervisor
    Core proxy.
    """
    url, token = resolve_home_assistant_auth()
    return discover_energy_dashboard(
        url,
        token,
        socket_factory=socket_factory,
        timeout=timeout,
        states_fetcher=states_fetcher,
        http_transport=http_transport,
    )


def discover_energy_dashboard(
    base_url: str,
    token: str,
    *,
    socket_factory: SocketFactory | None = None,
    timeout: float = 15.0,
    states_fetcher: StatesFetcher | None = None,
    http_transport: httpx.BaseTransport | None = None,
) -> DiscoveryResult:
    """Authenticate, read Energy Dashboard prefs, and enrich optional sensors."""
    cleaned_token = token.strip()
    if not cleaned_token:
        raise ValueError("token is required")
    snapshot = fetch_discovery_snapshot(
        base_url,
        cleaned_token,
        socket_factory=socket_factory,
        timeout=timeout,
    )
    states_read = _load_states(
        base_url,
        cleaned_token,
        timeout=timeout,
        states_fetcher=states_fetcher,
        http_transport=http_transport,
    )
    mapped = map_energy_prefs(snapshot.prefs)
    enriched = enrich_discovery(
        mapped,
        entity_registry=snapshot.entities,
        device_registry=snapshot.devices,
        states=states_read.items,
    )
    extra_notes = list(snapshot.notes)
    if states_read.reason:
        extra_notes.append(
            _optional_skip_note("Home Assistant current states", states_read.reason)
        )
    return _with_extra_notes(enriched, extra_notes)


def enrich_discovery(
    result: DiscoveryResult,
    *,
    entity_registry: Sequence[Mapping[str, Any]] | None,
    device_registry: Sequence[Mapping[str, Any]] | None,
    states: Sequence[Mapping[str, Any]] | None,
) -> DiscoveryResult:
    """Fill ``battery_soc`` and ``ev_charger`` from registries and current states.

    Missing registries or states leave the Energy Dashboard mapping unchanged.
    Ambiguous EV charger matches stay unset and are listed in the notes.
    """
    if result.config is None:
        return result
    notes = list(result.notes)
    entities = result.config.entities
    battery_soc = entities.battery_soc
    ev_charger = entities.ev_charger
    state_map = _index_states(states)
    entity_map = _index_entities(entity_registry)
    device_map = _index_devices(device_registry)

    if battery_soc is None and entity_map and state_map:
        detected_soc = _detect_battery_soc(result.raw_prefs, entity_map, state_map)
        if detected_soc:
            battery_soc = detected_soc
            notes = _drop_notes(notes, "battery_soc_entity", "measure energy in kWh")
            notes.append(f"Auto-detected battery charge percent sensor: {detected_soc}.")

    if ev_charger is None and entity_map and state_map:
        chosen, candidates = _detect_ev_charger(
            result.raw_prefs,
            entity_map,
            device_map,
            state_map,
        )
        if chosen:
            ev_charger = chosen
            notes = _drop_notes(notes, "EV charger", "ev_charger_entity")
            notes.append(f"Auto-detected EV charger energy meter: {chosen}.")
        elif candidates:
            notes = _drop_notes(notes, "EV charger", "ev_charger_entity")
            listed = ", ".join(candidates)
            notes.append(
                "Multiple EV charger energy meters were found: "
                + listed
                + ". Set ev_charger_entity in Add-on Options to the meter you want. "
                "Auto-discovery stays on."
            )

    if (
        battery_soc == entities.battery_soc
        and ev_charger == entities.ev_charger
        and notes == list(result.notes)
    ):
        return result

    config = result.config.model_copy(
        update={
            "entities": entities.model_copy(
                update={"battery_soc": battery_soc, "ev_charger": ev_charger}
            )
        }
    )
    return replace(
        result,
        config=config,
        notes=tuple(notes),
        yaml_text=config_to_yaml(config, warnings=result.warnings, notes=notes),
    )


def notes_after_entity_overrides(
    notes: Sequence[str],
    *,
    ev_charger_entity: str | None = None,
    battery_soc_entity: str | None = None,
) -> tuple[str, ...]:
    """Rewrite discovery notes so they name the sensors actually in use."""
    rewritten = list(notes)
    charger = _text(ev_charger_entity)
    battery = _text(battery_soc_entity)
    if battery:
        rewritten = _drop_notes(
            rewritten,
            "battery_soc_entity",
            "measure energy in kWh",
            "Auto-detected battery charge percent sensor",
            "Battery charge percent is taken from",
        )
        rewritten.append(f"Battery charge percent is taken from {battery}.")
    if charger:
        rewritten = _drop_notes(
            rewritten,
            "EV charger",
            "ev_charger_entity",
            "Auto-detected EV charger energy meter",
            "Multiple EV charger energy meters",
        )
        rewritten.append(f"EV charger energy meter is taken from {charger}.")
    return tuple(rewritten)


def _drop_notes(notes: Sequence[str], *needles: str) -> list[str]:
    kept: list[str] = []
    for note in notes:
        if any(needle in note for needle in needles):
            continue
        kept.append(note)
    return kept


def _with_extra_notes(result: DiscoveryResult, extra: Sequence[str]) -> DiscoveryResult:
    if not extra:
        return result
    notes = tuple([*result.notes, *extra])
    yaml_text = result.yaml_text
    if result.config is not None:
        yaml_text = config_to_yaml(result.config, warnings=result.warnings, notes=notes)
    return replace(result, notes=notes, yaml_text=yaml_text)
