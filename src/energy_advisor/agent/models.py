"""Structured advisor output.

The engine fills every numeric field. The language model may replace only
``EnergyReport.summary``. Currency and energy fields are ``Decimal`` so a
report can be compared with the deterministic engine without binary float drift.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from energy_advisor.engine.thermal import THERMAL_FINDING_CODES


class DataGap(BaseModel):
    """One missing sensor or incomplete series the report must disclose."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entity_id: str | None
    description: str = Field(min_length=1)
    impact: str = Field(min_length=1)


class Recommendation(BaseModel):
    """One suggested action grounded in a deterministic finding.

    ``finding_type`` is a deterministic finding code. ``estimated_savings_eur``
    copies that finding's euro impact, or is ``None`` when the finding has
    none. A negative amount is rejected.

    The field name is historical. For ``high_overnight_baseload`` the amount
    is extra overnight electricity cost, never already-realized savings. For
    EV findings it is potential savings only if charging is shifted. Net
    period cost is money paid, never savings. Heating findings report hours,
    counts and setpoints only, so their amount is always ``None``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    finding_type: str = Field(min_length=1)
    title: str = Field(min_length=1)
    action: str = Field(min_length=1)
    estimated_savings_eur: Decimal | None = Field(default=None, ge=0)
    confidence: Literal["high", "medium", "low"]
    evidence: str = Field(min_length=1)

    @model_validator(mode="after")
    def _heating_has_no_euro_figure(self) -> Self:
        if self.finding_type in THERMAL_FINDING_CODES and self.estimated_savings_eur is not None:
            raise ValueError("a heating finding cannot carry a euro figure")
        return self


class EnergyReport(BaseModel):
    """Advisor report for one analysis window.

    Totals must match ``calculate_energy_summary`` within one euro cent or
    0.01 kWh. ``self_consumption_pct`` is the engine ratio times 100, or
    ``None`` when that ratio is undefined. ``total_cost_eur`` is net money
    paid for the window (cost), never savings.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: str = Field(min_length=1)
    period_days: int = Field(ge=1)
    total_cost_eur: Decimal
    total_import_kwh: Decimal = Field(ge=0)
    total_export_kwh: Decimal = Field(ge=0)
    self_consumption_pct: Decimal | None
    recommendations: list[Recommendation]
    data_gaps: list[DataGap]
