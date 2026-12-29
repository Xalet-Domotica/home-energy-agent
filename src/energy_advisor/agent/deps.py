"""Per-run dependencies and cached reads for the advisor agent.

Each accessor talks to ``EnergyDataSource`` at most once. Later reads in the
same run, including follow-up tool calls, reuse the hourly series, entity
statuses, metrics, and findings.
"""

from __future__ import annotations

import os
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta, tzinfo
from decimal import Decimal
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict

from energy_advisor.config import AdvisorConfig, TariffConfig, TariffPeriod
from energy_advisor.demo_data import DEMO_END, DemoDataSource
from energy_advisor.engine.detectors import Finding, detect_findings
from energy_advisor.engine.metrics import HourlyEnergyPoint, calculate_energy_summary
from energy_advisor.engine.thermal import THERMAL_FINDING_CODES
from energy_advisor.ha_client import (
    EnergyDataSource,
    EntityStatus,
    hour_key,
    instant_before,
    next_hour,
)

_ZERO = Decimal("0")


def decimal_from_engine(value: float) -> Decimal:
    """Convert an engine float without taking in its binary expansion."""
    return Decimal(str(value))


def optional_decimal(value: float | None) -> Decimal | None:
    if value is None:
        return None
    return decimal_from_engine(value)


class TariffPeriodView(BaseModel):
    """One time-of-use window, with the rate as ``Decimal``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    start_hour: int
    end_hour: int
    import_rate_eur_per_kwh: Decimal


class TariffAndSetup(BaseModel):
    """Tariff rules and configured sensor roles. Contains no secrets."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tariff_kind: Literal["flat", "tou", "sensor"]
    import_rate_eur_per_kwh: Decimal | None
    periods: list[TariffPeriodView] | None
    import_price_entity: str | None = None
    export_price_entity: str | None = None
    export_compensation_eur_per_kwh: Decimal
    cap_export_credit_at_import_cost: bool
    sensors: dict[str, str | None]


class PeriodMetrics(BaseModel):
    """Deterministic totals for the analysis window."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    period_days: int
    total_cost_eur: Decimal
    total_import_kwh: Decimal
    total_export_kwh: Decimal
    self_consumption_pct: Decimal | None
    import_cost_eur: Decimal
    export_credit_eur: Decimal
    missing_import_hours: int
    missing_price_hours: int = 0
    points_count: int


class FindingView(BaseModel):
    """One detector finding with euro impact as ``Decimal``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    severity: Literal["info", "warning", "high"]
    title: str
    evidence: dict[str, float | int | str]
    estimated_impact_eur: Decimal | None


class UnavailableSensor(BaseModel):
    """A configured sensor whose current state is unavailable or unknown."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entity_id: str
    state: str


class HourlyBreakdownHour(BaseModel):
    """One local hour of consumption. Missing readings stay ``None``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp: datetime
    hour: int
    grid_import_kwh: Decimal | None
    grid_export_kwh: Decimal | None
    solar_production_kwh: Decimal | None
    ev_charge_kwh: Decimal | None = None
    battery_soc_pct: Decimal | None = None


class HourlyDayBreakdown(BaseModel):
    """Hourly consumption for one local date."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    date: str
    hours: list[HourlyBreakdownHour]


class SensorHealth(BaseModel):
    """Unavailable sensors and hours with no grid-import reading."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    unavailable_sensors: list[UnavailableSensor]
    missing_import_hours: int
    missing_import_timestamps: list[datetime]
    missing_price_hours: int = 0
    missing_price_timestamps: list[datetime] = []


def default_window_end(
    data_source: EnergyDataSource,
    timezone: str | tzinfo | None = None,
) -> datetime:
    """End of the analysis window.

    ``DemoDataSource`` only contains the fixed June 2026 week, so its window
    ends at naive ``DEMO_END``. Any other source ends at the current hour in
    the tariff timezone, so ``HomeAssistantClient`` converts history
    timestamps with daylight-saving rules before bucketing.
    """
    if isinstance(data_source, DemoDataSource):
        return DEMO_END
    return datetime.now(resolve_timezone(timezone)).replace(
        minute=0, second=0, microsecond=0
    )


def resolve_timezone(timezone: str | tzinfo | None = None) -> tzinfo:
    """Return the tariff zone for a live analysis window.

    An explicit zone wins. Otherwise ``ENERGY_ADVISOR_TIMEZONE`` is used, then
    the host zone. The host zone is not necessarily the home's tariff zone: a
    UTC process analysing a Madrid meter must pass ``Europe/Madrid`` or set
    ``ENERGY_ADVISOR_TIMEZONE``.
    """
    if isinstance(timezone, tzinfo):
        return timezone
    if isinstance(timezone, str):
        return _zone_info(timezone)
    env_tz = os.environ.get("ENERGY_ADVISOR_TIMEZONE", "").strip()
    if env_tz:
        return _zone_info(env_tz)
    return local_timezone()


def _zone_info(name: str) -> ZoneInfo:
    cleaned = name.strip().lstrip(":")
    if not cleaned:
        raise ValueError("timezone must be a non-empty IANA name")
    try:
        return ZoneInfo(cleaned)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"unknown timezone {name!r}") from exc


def local_timezone() -> tzinfo:
    """Return the local zone with daylight-saving rules when they are known.

    ``datetime.now().astimezone()`` stores only the current fixed offset.
    Converting an earlier reading with that offset mis-labels hours across a
    clock change, which then selects the wrong time-of-use rate.
    """
    candidates: list[str] = []
    env_tz = os.environ.get("TZ", "").strip().lstrip(":")
    if env_tz:
        candidates.append(env_tz)
    try:
        target = os.path.realpath("/etc/localtime")
    except OSError:
        target = ""
    marker = "zoneinfo/"
    if marker in target:
        candidates.append(target.split(marker, 1)[1])
    for name in candidates:
        try:
            return ZoneInfo(name)
        except (ZoneInfoNotFoundError, ValueError):
            continue
    fallback = datetime.now().astimezone().tzinfo
    if fallback is None:
        return ZoneInfo("UTC")
    return fallback


@dataclass
class AdvisorDeps:
    """Runtime inputs for one advisor run.

    ``days`` is the length of the window ending at ``end``. When ``end`` is
    omitted, ``default_window_end`` chooses it. ``timezone`` is the tariff
    zone for a live window; ``None`` uses ``ENERGY_ADVISOR_TIMEZONE`` or the
    host zone.

    ``thermal_findings`` is the output of ``detect_thermal_findings``. The caller
    reads the climate history, which covers the last 7 complete local days
    whatever ``days`` is. Pass it at construction: ``findings`` caches.
    """

    config: AdvisorConfig
    data_source: EnergyDataSource
    days: int = 7
    language: Literal["en", "es"] = "en"
    end: datetime | None = None
    timezone: str | tzinfo | None = None
    thermal_findings: Sequence[Finding] = ()
    _hourly_points: list[HourlyEnergyPoint] | None = field(default=None, init=False, repr=False)
    _statuses: dict[str, EntityStatus] | None = field(default=None, init=False, repr=False)
    _metrics: PeriodMetrics | None = field(default=None, init=False, repr=False)
    _findings: list[FindingView] | None = field(default=None, init=False, repr=False)
    _health: SensorHealth | None = field(default=None, init=False, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.days < 1:
            raise ValueError("days must be at least 1")
        if self.language not in ("en", "es"):
            raise ValueError("language must be 'en' or 'es'")
        if self.timezone is not None:
            resolve_timezone(self.timezone)
        self.thermal_findings = tuple(self.thermal_findings)
        for finding in self.thermal_findings:
            _check_thermal(finding)

    def window(self) -> tuple[datetime, datetime]:
        """Return ``[start, end)`` for this run."""
        zone = None if isinstance(self.data_source, DemoDataSource) else resolve_timezone(
            self.timezone
        )
        if self.end is None:
            end = default_window_end(self.data_source, zone)
        elif self.end.tzinfo is None or zone is None:
            end = self.end
        else:
            end = self.end.astimezone(zone)
        if end.tzinfo is None:
            return end - timedelta(days=self.days), end
        start = (end.astimezone(UTC) - timedelta(days=self.days)).astimezone(end.tzinfo)
        return start, end

    def hourly_points(self) -> list[HourlyEnergyPoint]:
        """Hourly readings for the window. Fetched once per run.

        Hours the source omitted are filled with ``grid_import_kwh=None`` so a
        short series cannot hide missing time.
        """
        with self._lock:
            if self._hourly_points is None:
                start, end = self.window()
                fetched = self.data_source.fetch_hourly_points(
                    start, end, self.config.entities
                )
                covered = _cover_window(fetched, start, end)
                self._hourly_points = self._with_sensor_prices(covered, start, end)
            return self._hourly_points

    def _with_sensor_prices(
        self,
        points: list[HourlyEnergyPoint],
        start: datetime,
        end: datetime,
    ) -> list[HourlyEnergyPoint]:
        tariff = self.config.tariff
        if tariff.kind != "sensor" or not tariff.import_price_entity:
            return points
        series = self.data_source.fetch_hourly_prices(start, end, tariff.price_entity_ids())
        import_prices = series.get(tariff.import_price_entity, [])
        export_prices = (
            series.get(tariff.export_price_entity, []) if tariff.export_price_entity else []
        )
        attached: list[HourlyEnergyPoint] = []
        for index, point in enumerate(points):
            attached.append(
                point.model_copy(
                    update={
                        "import_price_per_kwh": (
                            import_prices[index] if index < len(import_prices) else None
                        ),
                        "export_price_per_kwh": (
                            export_prices[index]
                            if tariff.export_price_entity and index < len(export_prices)
                            else None
                        ),
                    }
                )
            )
        return attached

    def entity_statuses(self) -> dict[str, EntityStatus]:
        """Current status of each configured entity. Fetched once per run."""
        with self._lock:
            if self._statuses is None:
                statuses = self.data_source.fetch_entity_statuses(self.config.entities)
                extra = [
                    entity_id
                    for entity_id in self.config.tariff.price_entity_ids()
                    if entity_id not in statuses
                ]
                if extra:
                    statuses.update(self.data_source.fetch_statuses(extra))
                self._statuses = statuses
            return self._statuses

    def tariff_and_setup(self) -> TariffAndSetup:
        """Tariff type, rates, and sensor roles. Does not query the data source."""
        tariff = self.config.tariff
        periods = None
        if tariff.periods is not None:
            periods = [_period_view(period) for period in tariff.periods]
        entities = self.config.entities
        return TariffAndSetup(
            tariff_kind=tariff.kind,
            import_rate_eur_per_kwh=optional_decimal(tariff.import_rate_eur_per_kwh),
            periods=periods,
            import_price_entity=tariff.import_price_entity,
            export_price_entity=tariff.export_price_entity,
            export_compensation_eur_per_kwh=decimal_from_engine(
                tariff.export_compensation_eur_per_kwh
            ),
            cap_export_credit_at_import_cost=tariff.cap_export_credit_at_import_cost,
            sensors={
                "grid_import": entities.grid_import,
                "grid_export": entities.grid_export,
                "solar_production": entities.solar_production,
                "battery_soc": entities.battery_soc,
                "ev_charger": entities.ev_charger,
            },
        )

    def period_metrics(self) -> PeriodMetrics:
        """Deterministic kWh and euro totals. Computed once per run."""
        with self._lock:
            if self._metrics is None:
                summary = calculate_energy_summary(self.hourly_points(), self.config.tariff)
                ratio = summary.self_consumption_ratio
                self._metrics = PeriodMetrics(
                    period_days=self.days,
                    total_cost_eur=decimal_from_engine(summary.net_energy_cost_eur),
                    total_import_kwh=decimal_from_engine(summary.import_kwh),
                    total_export_kwh=(
                        decimal_from_engine(summary.export_kwh)
                        if summary.export_kwh is not None
                        else _ZERO
                    ),
                    self_consumption_pct=(
                        decimal_from_engine(ratio) * Decimal("100") if ratio is not None else None
                    ),
                    import_cost_eur=decimal_from_engine(summary.import_cost_eur),
                    export_credit_eur=decimal_from_engine(summary.export_credit_eur),
                    missing_import_hours=summary.missing_import_hours,
                    missing_price_hours=summary.missing_price_hours,
                    points_count=summary.points_count,
                )
            return self._metrics

    def findings(self) -> list[FindingView]:
        """Deterministic findings for the window. Computed once per run."""
        with self._lock:
            if self._findings is None:
                detected = detect_findings(
                    self.hourly_points(),
                    self.config.tariff,
                    self.entity_statuses(),
                )
                self._findings = [
                    _finding_view(finding) for finding in (*detected, *self.thermal_findings)
                ]
            return self._findings

    def hourly_breakdown(self, day: str | date | None = None) -> list[HourlyDayBreakdown]:
        """Per-day hourly import, export, solar, EV charging, and battery SoC.

        ``day`` is a local ``YYYY-MM-DD`` date or ``date``. When omitted,
        every day in the cached window is returned. This read never talks
        to Home Assistant again; it uses the hourly series already fetched
        for metrics and findings. EV and battery SoC stay ``None`` when
        those sensors are not configured.
        """
        wanted = _as_date(day) if day is not None else None
        grouped: dict[date, list[HourlyBreakdownHour]] = {}
        include_ev = self.config.entities.ev_charger is not None
        include_battery = self.config.entities.battery_soc is not None
        for point in self.hourly_points():
            point_day = point.timestamp.date()
            if wanted is not None and point_day != wanted:
                continue
            grouped.setdefault(point_day, []).append(
                HourlyBreakdownHour(
                    timestamp=point.timestamp,
                    hour=point.timestamp.hour,
                    grid_import_kwh=optional_decimal(point.grid_import_kwh),
                    grid_export_kwh=optional_decimal(point.grid_export_kwh),
                    solar_production_kwh=optional_decimal(point.solar_production_kwh),
                    ev_charge_kwh=(
                        optional_decimal(point.ev_charge_kwh) if include_ev else None
                    ),
                    battery_soc_pct=(
                        optional_decimal(point.battery_soc_pct) if include_battery else None
                    ),
                )
            )
        return [
            HourlyDayBreakdown(date=item.isoformat(), hours=grouped[item])
            for item in sorted(grouped)
        ]

    def sensor_health(self) -> SensorHealth:
        """Unavailable sensors and missing import hours. Computed once per run."""
        with self._lock:
            if self._health is None:
                unavailable = [
                    UnavailableSensor(entity_id=status.entity_id, state=status.state)
                    for status in sorted(
                        self.entity_statuses().values(), key=lambda item: item.entity_id
                    )
                    if not status.available
                ]
                missing = [
                    point.timestamp
                    for point in self.hourly_points()
                    if point.grid_import_kwh is None
                ]
                missing_prices = _missing_price_timestamps(
                    self.hourly_points(), self.config.tariff
                )
                self._health = SensorHealth(
                    unavailable_sensors=unavailable,
                    missing_import_hours=len(missing),
                    missing_import_timestamps=missing,
                    missing_price_hours=len(missing_prices),
                    missing_price_timestamps=missing_prices,
                )
            return self._health


def _cover_window(
    points: list[HourlyEnergyPoint],
    start: datetime,
    end: datetime,
) -> list[HourlyEnergyPoint]:
    """Return one point per hour in ``[start, end)``, filling omitted hours."""
    by_instant = {hour_key(point.timestamp): point for point in points}
    covered: list[HourlyEnergyPoint] = []
    cursor = start.replace(minute=0, second=0, microsecond=0)
    while instant_before(cursor, end):
        existing = by_instant.get(hour_key(cursor))
        if existing is None:
            covered.append(HourlyEnergyPoint(timestamp=cursor, grid_import_kwh=None))
        else:
            covered.append(existing)
        cursor = next_hour(cursor)
    return covered


def _missing_price_timestamps(
    points: list[HourlyEnergyPoint],
    tariff: TariffConfig,
) -> list[datetime]:
    if tariff.kind != "sensor":
        return []
    missing: list[datetime] = []
    for point in points:
        import_missing = point.import_price_per_kwh is None
        export_missing = bool(
            tariff.export_price_entity and point.export_price_per_kwh is None
        )
        if import_missing or export_missing:
            missing.append(point.timestamp)
    return missing


def _period_view(period: TariffPeriod) -> TariffPeriodView:
    return TariffPeriodView(
        start_hour=period.start_hour,
        end_hour=period.end_hour,
        import_rate_eur_per_kwh=decimal_from_engine(period.import_rate_eur_per_kwh),
    )


def _as_date(value: str | date) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    text = str(value).strip()
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"date must be YYYY-MM-DD, got {value!r}") from exc


def _check_thermal(finding: Finding) -> None:
    """Accept only a heating finding made of a climate entity id and numbers."""
    if finding.code not in THERMAL_FINDING_CODES or finding.estimated_impact_eur is not None:
        raise ValueError("thermal_findings takes heating findings without a euro figure")
    entity_id = str(finding.evidence.get("entity_id", ""))
    if not re.fullmatch(r"climate\.[a-z0-9_]+", entity_id) or any(
        isinstance(value, str) for key, value in finding.evidence.items() if key != "entity_id"
    ):
        raise ValueError("heating evidence must be a climate entity id and numbers")


def _finding_view(finding: Finding) -> FindingView:
    return FindingView(
        code=finding.code,
        severity=finding.severity,
        title=finding.title,
        evidence=finding.evidence,
        estimated_impact_eur=optional_decimal(finding.estimated_impact_eur),
    )
