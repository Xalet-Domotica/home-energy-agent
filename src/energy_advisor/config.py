"""Validated configuration for the energy advisor.

YAML holds entity ids and tariff rules. Secrets (``HA_TOKEN``, LLM API keys)
are read from the environment by later milestones and never from this file.

Configured entity ids can reach the language model, so ids in a private domain
(see ``energy_advisor.inventory.privacy``) are rejected. Validation errors hide
the input so that a rejected id is not echoed back.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from energy_advisor.inventory.privacy import is_private_entity_id

_PRIVATE_ENTITY_ERROR = (
    "entities from private domains such as person, device_tracker, zone, camera "
    "or calendar cannot be used"
)


def _reject_private_entity(value: str | None) -> str | None:
    if value is not None and is_private_entity_id(value):
        raise ValueError(_PRIVATE_ENTITY_ERROR)
    return value


class EntityMapping(BaseModel):
    """Home Assistant entity ids.

    ``grid_import`` is required. Omit an optional id when that sensor does
    not exist; the engine then reports the series as missing instead of zero.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    grid_import: str = Field(min_length=1)
    grid_export: str | None = Field(default=None, min_length=1)
    solar_production: str | None = Field(default=None, min_length=1)
    battery_soc: str | None = Field(default=None, min_length=1)
    ev_charger: str | None = Field(default=None, min_length=1)

    _no_private_entities = field_validator("*")(_reject_private_entity)


class TariffPeriod(BaseModel):
    """One inclusive local-time window and its import price.

    ``start_hour`` and ``end_hour`` are hours ``0``–``23``, and the window
    includes both ends. Split a window that crosses midnight into two periods.
    """

    model_config = ConfigDict(extra="forbid")

    start_hour: int = Field(ge=0, le=23)
    end_hour: int = Field(ge=0, le=23)
    import_rate_eur_per_kwh: float = Field(ge=0)

    @model_validator(mode="after")
    def _hours_in_order(self) -> TariffPeriod:
        if self.start_hour > self.end_hour:
            raise ValueError("start_hour must be less than or equal to end_hour")
        return self

    def contains(self, hour: int) -> bool:
        return self.start_hour <= hour <= self.end_hour

    def hours(self) -> range:
        return range(self.start_hour, self.end_hour + 1)


def _require_full_coverage(periods: list[TariffPeriod]) -> None:
    """Require every hour 0–23 exactly once."""
    counts = [0] * 24
    for period in periods:
        for hour in period.hours():
            counts[hour] += 1
    missing = [hour for hour, count in enumerate(counts) if count == 0]
    overlapping = [hour for hour, count in enumerate(counts) if count > 1]
    if missing:
        raise ValueError(f"tou periods are missing hours {missing}")
    if overlapping:
        raise ValueError(f"tou periods overlap on hours {overlapping}")


class TariffConfig(BaseModel):
    """Import pricing and export compensation.

    ``kind="flat"`` uses one ``import_rate_eur_per_kwh``. ``kind="tou"`` uses
    ``periods`` that cover every hour ``0``–``23`` exactly once. ``kind="sensor"``
    reads a dynamic import price from ``import_price_entity``. Rates on flat and
    time-of-use tariffs are euros per kilowatt-hour and cannot be negative.
    Sensor prices may be negative when the market is.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    kind: Literal["flat", "tou", "sensor"]
    import_rate_eur_per_kwh: float | None = Field(default=None, ge=0)
    periods: list[TariffPeriod] | None = None
    import_price_entity: str | None = Field(default=None, min_length=1)
    export_price_entity: str | None = Field(default=None, min_length=1)
    export_compensation_eur_per_kwh: float = Field(default=0, ge=0)
    cap_export_credit_at_import_cost: bool = True

    _no_private_entities = field_validator("import_price_entity", "export_price_entity")(
        _reject_private_entity
    )

    @model_validator(mode="after")
    def _matches_kind(self) -> TariffConfig:
        if self.kind == "flat":
            if self.import_rate_eur_per_kwh is None:
                raise ValueError("flat tariff requires import_rate_eur_per_kwh")
            if self.periods:
                raise ValueError("flat tariff does not use periods")
            self._reject_price_entities("flat")
            return self

        if self.kind == "tou":
            if self.import_rate_eur_per_kwh is not None:
                raise ValueError(
                    "tou tariff sets import rates on periods, not import_rate_eur_per_kwh"
                )
            if not self.periods:
                raise ValueError("tou tariff requires periods")
            _require_full_coverage(self.periods)
            self._reject_price_entities("tou")
            return self

        if self.import_price_entity is None:
            raise ValueError("sensor tariff requires import_price_entity")
        if self.import_rate_eur_per_kwh is not None:
            raise ValueError("sensor tariff does not use import_rate_eur_per_kwh")
        if self.periods:
            raise ValueError("sensor tariff does not use periods")
        return self

    def _reject_price_entities(self, kind: str) -> None:
        if self.import_price_entity is not None or self.export_price_entity is not None:
            raise ValueError(f"{kind} tariff does not use price entities")

    def import_rate_for_hour(self, hour: int) -> float:
        """Return the import price in EUR/kWh for a local hour ``0``–``23``."""
        if hour < 0 or hour > 23:
            raise ValueError(f"hour must be 0..23, got {hour}")
        if self.kind == "sensor":
            raise ValueError("sensor tariff rates come from the price sensor, not a fixed hour")
        if self.kind == "flat":
            rate = self.import_rate_eur_per_kwh
            if rate is None:
                raise ValueError("flat tariff requires import_rate_eur_per_kwh")
            return rate

        for period in self.periods or ():
            if period.contains(hour):
                return period.import_rate_eur_per_kwh
        raise ValueError(f"tou periods do not cover hour {hour}")

    def price_entity_ids(self) -> tuple[str, ...]:
        """Price sensors this tariff reads. Empty for ``flat`` and ``tou``."""
        found: list[str] = []
        if self.import_price_entity:
            found.append(self.import_price_entity)
        if self.export_price_entity:
            found.append(self.export_price_entity)
        return tuple(found)


class AdvisorConfig(BaseModel):
    """Top-level advisor settings loaded from YAML."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    entities: EntityMapping
    tariff: TariffConfig


def load_config(path: Path) -> AdvisorConfig:
    """Load and validate an advisor config file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("config file must contain a YAML mapping")
    return AdvisorConfig.model_validate(raw)


def apply_entity_overrides(
    config: AdvisorConfig,
    *,
    ev_charger_entity: str | None = None,
    battery_soc_entity: str | None = None,
) -> AdvisorConfig:
    """Layer optional EV charger and battery percent sensors onto a config.

    Auto-discovery keeps the Energy Dashboard meters. A non-empty override
    replaces only that role. ``ev_charger`` must be a cumulative energy
    sensor in kWh (or Wh). ``battery_soc`` must be a 0–100 percent sensor,
    not a charge or discharge energy meter.
    """
    updates: dict[str, str] = {}
    charger = _optional_entity_id(ev_charger_entity, role="ev_charger")
    battery = _optional_entity_id(battery_soc_entity, role="battery_soc")
    if charger is not None:
        updates["ev_charger"] = charger
    if battery is not None:
        updates["battery_soc"] = battery
    if not updates:
        return config
    return config.model_copy(
        update={"entities": config.entities.model_copy(update=updates)}
    )


def _optional_entity_id(value: str | None, *, role: str) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if "." not in cleaned or any(char.isspace() for char in cleaned):
        raise ValueError(f"{role} must be a Home Assistant entity id such as sensor.example")
    if is_private_entity_id(cleaned):
        raise ValueError(f"{role}: {_PRIVATE_ENTITY_ERROR}")
    return cleaned
