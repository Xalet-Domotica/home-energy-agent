"""Fixed 7-day home for tests and offline runs.

The series is 168 naive local hours from ``DEMO_START`` up to ``DEMO_END``.
It does not talk to Home Assistant. Pass the same naive clock the engine uses;
aware bounds are rejected so the week cannot be shifted by accident.

The house has solar, a battery, and an EV charger, plus three scripted issues:

- One sensor gap. Grid import is missing on 2026-06-17 for hours 10, 11, 12,
  and 13. When ``battery_soc`` is configured, that entity is currently
  ``unavailable``.
- One overnight baseload spike. On 2026-06-18, hours 1–4 (01:00–05:00) import
  0.8 kWh/h. Every other night those hours import 0.2 kWh/h.
- EV charging from the grid during expensive hours. On 2026-06-16, hours 18,
  19, and 20 each import 3 kWh and deliver 3 kWh to the car. Every day,
  including that one, exports 9 kWh of solar across hours 9–15.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from decimal import Decimal

from energy_advisor.config import AdvisorConfig, EntityMapping, TariffConfig
from energy_advisor.engine.metrics import HourlyEnergyPoint
from energy_advisor.ha_client import EntityStatus

DEMO_START = datetime(2026, 6, 15)
DEMO_END = datetime(2026, 6, 22)
DEMO_ENTITIES = EntityMapping(
    grid_import="sensor.grid_import_kwh",
    grid_export="sensor.grid_export_kwh",
    solar_production="sensor.solar_production_kwh",
    battery_soc="sensor.battery_soc",
    ev_charger="sensor.ev_charger_kwh",
)
# Matches config.example.yaml: a flat import rate and capped export credit.
DEMO_TARIFF = TariffConfig(
    kind="flat",
    import_rate_eur_per_kwh=0.18,
    export_compensation_eur_per_kwh=0.06,
    cap_export_credit_at_import_cost=True,
)


def demo_advisor_config() -> AdvisorConfig:
    """Return the built-in config used by ``--demo`` when ``--config`` is omitted."""
    return AdvisorConfig(entities=DEMO_ENTITIES, tariff=DEMO_TARIFF)

# (grid_import_kwh, grid_export_kwh, solar_production_kwh, battery_soc_pct, ev_charge_kwh)
# Hours 9–15 export 0.5+1+2+2+2+1+0.5 = 9 kWh. Hours 1–4 are the 0.2 kWh baseload.
_NORMAL_DAY: tuple[tuple[float, float, float, float, float], ...] = (
    (0.3, 0.0, 0.0, 40, 0.0),  # 00
    (0.2, 0.0, 0.0, 40, 0.0),  # 01
    (0.2, 0.0, 0.0, 39, 0.0),  # 02
    (0.2, 0.0, 0.0, 39, 0.0),  # 03
    (0.2, 0.0, 0.0, 38, 0.0),  # 04
    (0.3, 0.0, 0.0, 38, 0.0),  # 05
    (0.4, 0.0, 0.2, 40, 0.0),  # 06
    (0.4, 0.0, 0.8, 50, 0.0),  # 07
    (0.2, 0.0, 1.5, 62, 0.0),  # 08
    (0.1, 0.5, 2.5, 74, 0.0),  # 09
    (0.1, 1.0, 3.2, 84, 0.0),  # 10
    (0.1, 2.0, 4.0, 92, 0.0),  # 11
    (0.1, 2.0, 4.2, 96, 0.0),  # 12
    (0.1, 2.0, 3.8, 94, 0.0),  # 13
    (0.1, 1.0, 2.8, 86, 0.0),  # 14
    (0.1, 0.5, 1.8, 76, 0.0),  # 15
    (0.3, 0.0, 0.8, 66, 0.0),  # 16
    (0.5, 0.0, 0.2, 58, 0.0),  # 17
    (0.7, 0.0, 0.0, 52, 0.0),  # 18
    (0.8, 0.0, 0.0, 48, 0.0),  # 19
    (0.7, 0.0, 0.0, 46, 0.0),  # 20
    (0.5, 0.0, 0.0, 44, 0.0),  # 21
    (0.4, 0.0, 0.0, 42, 0.0),  # 22
    (0.3, 0.0, 0.0, 40, 0.0),  # 23
)

_GAP_ON = datetime(2026, 6, 17).date()
_GAP_HOURS = frozenset({10, 11, 12, 13})
_SPIKE_ON = datetime(2026, 6, 18).date()
_SPIKE_HOURS = frozenset({1, 2, 3, 4})
_SPIKE_KWH = 0.8
_EV_ON = datetime(2026, 6, 16).date()
_EV_HOURS = frozenset({18, 19, 20})
_EV_KWH = 3.0


def _point_at(moment: datetime) -> HourlyEnergyPoint:
    imported, exported, solar, soc, ev = _NORMAL_DAY[moment.hour]
    imported_value: float | None = imported
    if moment.date() == _GAP_ON and moment.hour in _GAP_HOURS:
        imported_value = None
    elif moment.date() == _SPIKE_ON and moment.hour in _SPIKE_HOURS:
        imported_value = _SPIKE_KWH
    elif moment.date() == _EV_ON and moment.hour in _EV_HOURS:
        imported_value = _EV_KWH
        ev = _EV_KWH
    return HourlyEnergyPoint(
        timestamp=moment,
        grid_import_kwh=imported_value,
        grid_export_kwh=exported,
        solar_production_kwh=solar,
        battery_soc_pct=soc,
        ev_charge_kwh=ev,
    )


_WEEK: tuple[HourlyEnergyPoint, ...] = tuple(
    _point_at(DEMO_START + timedelta(hours=offset)) for offset in range(7 * 24)
)


class DemoDataSource:
    """``EnergyDataSource`` backed by the fixed 168-hour week.

    ``entities`` selects which ids ``fetch_entity_statuses`` reports. The
    hourly kWh series does not depend on those ids.
    """

    def fetch_hourly_points(
        self,
        start: datetime,
        end: datetime,
        entities: EntityMapping,
    ) -> list[HourlyEnergyPoint]:
        # The series is fixed; entity ids only affect current status.
        del entities
        if start.tzinfo is not None or end.tzinfo is not None:
            raise ValueError(
                "DemoDataSource timestamps are naive local hours; pass naive start and end"
            )
        return [point for point in _WEEK if start <= point.timestamp < end]

    def fetch_entity_statuses(self, entities: EntityMapping) -> dict[str, EntityStatus]:
        statuses: dict[str, EntityStatus] = {}
        configured: tuple[tuple[str, str | None, str], ...] = (
            ("grid_import", entities.grid_import, "kWh"),
            ("grid_export", entities.grid_export, "kWh"),
            ("solar_production", entities.solar_production, "kWh"),
            ("battery_soc", entities.battery_soc, "%"),
            ("ev_charger", entities.ev_charger, "kWh"),
        )
        for role, entity_id, unit in configured:
            if entity_id is None:
                continue
            if role == "battery_soc":
                statuses[entity_id] = EntityStatus(
                    entity_id=entity_id,
                    state="unavailable",
                    available=False,
                    last_updated=DEMO_END,
                    unit=unit,
                )
                continue
            statuses[entity_id] = EntityStatus(
                entity_id=entity_id,
                state="1500.0",
                available=True,
                last_updated=DEMO_END,
                unit=unit,
            )
        return statuses

    def fetch_hourly_prices(
        self,
        start: datetime,
        end: datetime,
        entity_ids: Sequence[str],
    ) -> dict[str, list[Decimal | None]]:
        """Demo week has no price sensors. Every hour is missing, never zero."""
        if start.tzinfo is not None or end.tzinfo is not None:
            raise ValueError(
                "DemoDataSource timestamps are naive local hours; pass naive start and end"
            )
        count = 0
        cursor = start
        while cursor < end:
            count += 1
            cursor += timedelta(hours=1)
        return {entity_id: [None] * count for entity_id in entity_ids if entity_id}

    def fetch_statuses(self, entity_ids: Sequence[str]) -> dict[str, EntityStatus]:
        """Return demo statuses for ids that belong to the built-in home."""
        known = self.fetch_entity_statuses(DEMO_ENTITIES)
        statuses: dict[str, EntityStatus] = {}
        for entity_id in entity_ids:
            if entity_id in known:
                statuses[entity_id] = known[entity_id]
                continue
            statuses[entity_id] = EntityStatus(
                entity_id=entity_id,
                state="unavailable",
                available=False,
                last_updated=DEMO_END,
                unit=None,
            )
        return statuses
