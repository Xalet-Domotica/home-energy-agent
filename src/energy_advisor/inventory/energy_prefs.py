"""Map Energy Dashboard preferences onto advisor config and YAML.

Home Assistant has two grid layouts:

- Legacy (through 2026.2): ``flow_from`` / ``flow_to`` lists on a grid source.
- Flat (2026.3+): one import/export pair on the grid source itself, with
  ``entity_energy_price_export`` for a dynamic export price.

Both layouts are accepted.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import yaml

from energy_advisor.config import AdvisorConfig, EntityMapping, TariffConfig
from energy_advisor.inventory.models import DiscoveryError, DiscoveryResult
from energy_advisor.inventory.privacy import is_private_entity_id

_BATTERY_ENERGY_KEYS = (
    "stat_energy_from",
    "stat_energy_to",
    "stat_energy_from_grid",
    "stat_energy_from_solar",
    "stat_energy_to_home",
    "stat_energy_to_grid",
)


def map_energy_prefs(prefs: Mapping[str, Any]) -> DiscoveryResult:
    """Map Energy Dashboard prefs onto ``EntityMapping`` and ``TariffConfig``."""
    warnings: list[str] = []
    notes: list[str] = []
    sources = prefs.get("energy_sources")
    if sources is None:
        sources = []
    if not isinstance(sources, list):
        raise DiscoveryError("energy_sources must be a list")

    grids = [item for item in sources if isinstance(item, dict) and item.get("type") == "grid"]
    solars = [item for item in sources if isinstance(item, dict) and item.get("type") == "solar"]
    batteries = [
        item for item in sources if isinstance(item, dict) and item.get("type") == "battery"
    ]
    others = [
        str(item.get("type"))
        for item in sources
        if isinstance(item, dict) and item.get("type") not in {"grid", "solar", "battery"}
    ]
    if others:
        notes.append(
            "These Energy Dashboard sources are skipped because this advisor only "
            "reads electricity: " + ", ".join(sorted(set(others))) + "."
        )

    grid_import, import_price_entity, import_static, import_notes = _map_grid_import(grids)
    warnings.extend(import_notes)
    grid_export, export_price_entity, export_static, export_notes = _map_grid_export(grids)
    warnings.extend(export_notes)

    solar = _first_stat(solars, "stat_energy_from")
    if len(solars) > 1:
        warnings.append(
            f"Energy Dashboard has {len(solars)} solar sources; "
            f"using {solar!r} and ignoring the rest."
        )
    if solar is None:
        notes.append("No solar production sensor is set on the Energy Dashboard.")

    battery_soc, battery_notes = _map_battery(batteries)
    notes.extend(battery_notes)

    devices = prefs.get("device_consumption") or []
    if isinstance(devices, list) and devices:
        notes.append(
            "Device meters on the Energy Dashboard are not treated as an EV charger. "
            "If one of those meters is your car charger, set ev_charger_entity in "
            "Add-on Options to that cumulative kWh sensor. Auto-discovery stays on."
        )
    else:
        notes.append(
            "The Energy Dashboard does not list an EV charger. "
            "If you have one, set ev_charger_entity in Add-on Options to the "
            "cumulative kWh sensor. Auto-discovery stays on."
        )

    _warn_external_statistics(
        [grid_import, grid_export, solar, battery_soc, import_price_entity, export_price_entity],
        warnings,
    )

    if grid_import is None:
        warnings.append(
            "Energy Dashboard has no grid import meter (flow_from / stat_energy_from). "
            "A config cannot be built without entities.grid_import."
        )
        return DiscoveryResult(
            config=None,
            warnings=tuple(warnings),
            notes=tuple(notes),
            raw_prefs=dict(prefs),
        )

    # The config models reject these ids, so stop here with a readable warning.
    private_roles = [
        role
        for role, entity_id in (
            ("grid_import", grid_import),
            ("grid_export", grid_export),
            ("solar_production", solar),
            ("battery_soc", battery_soc),
            ("import_price_entity", import_price_entity),
            ("export_price_entity", export_price_entity),
        )
        if entity_id and is_private_entity_id(entity_id)
    ]
    if private_roles:
        warnings.append(
            "Energy Dashboard uses an entity from a private domain (such as person, "
            "device_tracker, zone, camera or calendar) for "
            + ", ".join(private_roles)
            + ". A config cannot be built with it."
        )
        return DiscoveryResult(
            config=None,
            warnings=tuple(warnings),
            notes=tuple(notes),
            raw_prefs=dict(prefs),
        )

    tariff = _tariff_from_prices(
        import_price_entity,
        import_static,
        export_price_entity,
        export_static,
        warnings,
    )
    if tariff is None:
        return DiscoveryResult(
            config=None,
            warnings=tuple(warnings),
            notes=tuple(notes),
            raw_prefs=dict(prefs),
        )

    config = AdvisorConfig(
        entities=EntityMapping(
            grid_import=grid_import,
            grid_export=grid_export,
            solar_production=solar,
            battery_soc=battery_soc,
        ),
        tariff=tariff,
    )
    return DiscoveryResult(
        config=config,
        warnings=tuple(warnings),
        notes=tuple(notes),
        yaml_text=config_to_yaml(config, warnings=warnings, notes=notes),
        raw_prefs=dict(prefs),
    )


def config_to_yaml(
    config: AdvisorConfig,
    *,
    warnings: Sequence[str] = (),
    notes: Sequence[str] = (),
) -> str:
    """Render a ready-to-use advisor YAML document. Contains no secrets."""
    entities = {
        key: value
        for key, value in config.entities.model_dump().items()
        if value is not None
    }
    tariff: dict[str, Any] = {
        "kind": config.tariff.kind,
        "export_compensation_eur_per_kwh": config.tariff.export_compensation_eur_per_kwh,
        "cap_export_credit_at_import_cost": config.tariff.cap_export_credit_at_import_cost,
    }
    if config.tariff.kind == "flat":
        tariff["import_rate_eur_per_kwh"] = config.tariff.import_rate_eur_per_kwh
    elif config.tariff.kind == "sensor":
        tariff["import_price_entity"] = config.tariff.import_price_entity
        if config.tariff.export_price_entity:
            tariff["export_price_entity"] = config.tariff.export_price_entity
    payload = {"entities": entities, "tariff": tariff}
    comments = [
        "# Generated by energy-advisor discover from the Home Assistant Energy Dashboard.",
        "# Secrets (HA_TOKEN) stay in the environment and are not written here.",
    ]
    for warning in warnings:
        comments.append(f"# Warning: {warning}")
    for note in notes:
        comments.append(f"# Note: {note}")
    body = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    return "\n".join(comments) + "\n" + body


def _map_grid_import(
    grids: Sequence[Mapping[str, Any]],
) -> tuple[str | None, str | None, float | None, list[str]]:
    warnings: list[str] = []
    flows = _import_flows(grids)
    if len(grids) > 1:
        warnings.append(
            f"Energy Dashboard has {len(grids)} grid sources; using the first import meter."
        )
    if len(flows) > 1:
        extras = ", ".join(flow["stat"] for flow in flows[1:] if flow["stat"])
        warnings.append(
            "Energy Dashboard has multiple grid import flows; using "
            f"{flows[0]['stat']!r} and ignoring {extras}."
        )
    if not flows:
        return None, None, None, warnings
    chosen = flows[0]
    if chosen["stat_cost"] and not chosen["price_entity"] and chosen["static"] is None:
        warnings.append(
            f"Grid import {chosen['stat']!r} has a cost statistic but no price entity "
            "or static price. Add tariff rates yourself."
        )
    return chosen["stat"], chosen["price_entity"], chosen["static"], warnings


def _map_grid_export(
    grids: Sequence[Mapping[str, Any]],
) -> tuple[str | None, str | None, float | None, list[str]]:
    warnings: list[str] = []
    flows = _export_flows(grids)
    if len(flows) > 1:
        extras = ", ".join(flow["stat"] for flow in flows[1:] if flow["stat"])
        warnings.append(
            "Energy Dashboard has multiple grid export flows; using "
            f"{flows[0]['stat']!r} and ignoring {extras}."
        )
    if not flows:
        return None, None, None, warnings
    chosen = flows[0]
    if chosen["stat_cost"] and not chosen["price_entity"] and chosen["static"] is None:
        warnings.append(
            f"Grid export {chosen['stat']!r} has a compensation statistic but no price "
            "entity or static price. Export credit stays at the configured fallback."
        )
    return chosen["stat"], chosen["price_entity"], chosen["static"], warnings


def _import_flows(grids: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    flows: list[dict[str, Any]] = []
    for grid in grids:
        nested = grid.get("flow_from")
        if isinstance(nested, list):
            for item in nested:
                if not isinstance(item, dict):
                    continue
                stat = _text(item.get("stat_energy_from"))
                if not stat:
                    continue
                flows.append(
                    {
                        "stat": stat,
                        "stat_cost": _text(item.get("stat_cost")),
                        "price_entity": _text(item.get("entity_energy_price")),
                        "static": _number(item.get("number_energy_price")),
                    }
                )
            continue
        stat = _text(grid.get("stat_energy_from"))
        if not stat:
            continue
        flows.append(
            {
                "stat": stat,
                "stat_cost": _text(grid.get("stat_cost")),
                "price_entity": _text(grid.get("entity_energy_price")),
                "static": _number(grid.get("number_energy_price")),
            }
        )
    return flows


def _export_flows(grids: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    flows: list[dict[str, Any]] = []
    for grid in grids:
        nested = grid.get("flow_to")
        if isinstance(nested, list):
            for item in nested:
                if not isinstance(item, dict):
                    continue
                stat = _text(item.get("stat_energy_to"))
                if not stat:
                    continue
                flows.append(
                    {
                        "stat": stat,
                        "stat_cost": _text(item.get("stat_compensation")),
                        "price_entity": _text(item.get("entity_energy_price")),
                        "static": _number(item.get("number_energy_price")),
                    }
                )
            continue
        stat = _text(grid.get("stat_energy_to"))
        if not stat:
            continue
        flows.append(
            {
                "stat": stat,
                "stat_cost": _text(grid.get("stat_compensation")),
                "price_entity": _text(grid.get("entity_energy_price_export")),
                "static": _number(grid.get("number_energy_price_export")),
            }
        )
    return flows


def _map_battery(batteries: Sequence[Mapping[str, Any]]) -> tuple[str | None, list[str]]:
    notes: list[str] = []
    if not batteries:
        notes.append("No battery is set on the Energy Dashboard.")
        return None, notes
    if len(batteries) > 1:
        notes.append(
            f"The Energy Dashboard has {len(batteries)} batteries. "
            "The first charge-percent sensor is used."
        )
    soc = None
    energy_ids: list[str] = []
    for battery in batteries:
        if soc is None:
            soc = _text(battery.get("stat_soc"))
        energy_ids.extend(_battery_energy_ids((battery,)))
    if soc:
        notes.append(f"Battery charge percent is taken from {soc}.")
        return soc, notes
    if energy_ids:
        notes.append(
            "The battery sensors on the Energy Dashboard measure energy in kWh ("
            + ", ".join(energy_ids)
            + "), not charge percent. To use a battery percentage sensor, set "
            "battery_soc_entity in Add-on Options. Auto-discovery stays on."
        )
        return None, notes
    notes.append(
        "The battery on the Energy Dashboard has neither a charge-percent sensor "
        "nor kWh energy meters."
    )
    return None, notes


def _tariff_from_prices(
    import_price_entity: str | None,
    import_static: float | None,
    export_price_entity: str | None,
    export_static: float | None,
    warnings: list[str],
) -> TariffConfig | None:
    if export_static is not None and export_static < 0:
        warnings.append(
            "Energy Dashboard export price is negative; static export compensation stays 0."
        )
        export_static = None
    export_compensation = export_static if export_static is not None else 0.0
    if import_price_entity:
        if import_static is not None:
            warnings.append(
                "Grid import lists both a price entity and a static price; using the price entity."
            )
        return TariffConfig(
            kind="sensor",
            import_price_entity=import_price_entity,
            export_price_entity=export_price_entity,
            export_compensation_eur_per_kwh=export_compensation,
            cap_export_credit_at_import_cost=True,
        )
    if import_static is None or import_static < 0:
        warnings.append(
            "Energy Dashboard has no usable import price entity or static import price. "
            "Set tariff.kind and the rates yourself."
        )
        return None
    if export_price_entity:
        warnings.append(
            f"Export price sensor {export_price_entity!r} needs tariff kind sensor. "
            "Import uses a static price, so export compensation falls back to "
            f"{export_compensation} unless you switch the tariff to kind: sensor."
        )
    return TariffConfig(
        kind="flat",
        import_rate_eur_per_kwh=import_static,
        export_compensation_eur_per_kwh=export_compensation,
        cap_export_credit_at_import_cost=True,
    )


def _battery_energy_ids(batteries: Sequence[Mapping[str, Any]]) -> list[str]:
    found: list[str] = []
    for battery in batteries:
        for key in _BATTERY_ENERGY_KEYS:
            value = _text(battery.get(key))
            if value and value not in found:
                found.append(value)
    return found


def _first_stat(sources: Sequence[Mapping[str, Any]], key: str) -> str | None:
    for source in sources:
        value = _text(source.get(key))
        if value:
            return value
    return None


def _text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _number(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return number
    return None


def _warn_external_statistics(entity_ids: Sequence[str | None], warnings: list[str]) -> None:
    external = [entity_id for entity_id in entity_ids if entity_id and ":" in entity_id]
    if not external:
        return
    warnings.append(
        "Energy Dashboard uses external statistic ids that /api/states and "
        "/api/history/period cannot query: " + ", ".join(external)
    )
