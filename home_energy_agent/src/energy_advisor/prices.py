"""Normalize Home Assistant price-sensor units to a per-kWh ``Decimal``.

The engine stores rates as currency units per kilowatt-hour and labels money
as EUR. This module converts scale only. It does not apply foreign-exchange
rates: ``USD/kWh`` and ``GBP/kWh`` keep their numeric amount and are still
reported with the existing EUR labels.

Assumptions
-----------
- Major units (``EUR/kWh``, ``€/kWh``, ``USD/kWh``, ``$/kWh``, ``GBP/kWh``,
  ``£/kWh``) are already per kWh.
- Minor units (``c€/kWh``, ``cent/kWh``, ``ct/kWh``, ``p/kWh``) are hundredths
  of the major unit and are divided by 100. ``p/kWh`` is pence, not pounds.
- ``EUR/MWh`` (and the same currencies per MWh) are divided by 1000.
- A missing unit is treated as a major currency unit per kWh.
- An unrecognized unit is unusable. The hour becomes missing rather than a
  guessed rate.
"""

from __future__ import annotations

import re
from decimal import Decimal

_SPACE = re.compile(r"\s+")
_PER_KWH = Decimal("1")
_PER_MWH = Decimal("0.001")
_MINOR = Decimal("0.01")

# Keys are lowercase, spaces removed, euro/pound/dollar signs kept.
_UNIT_SCALE: dict[str, Decimal] = {
    "eur/kwh": _PER_KWH,
    "€/kwh": _PER_KWH,
    "euro/kwh": _PER_KWH,
    "euros/kwh": _PER_KWH,
    "usd/kwh": _PER_KWH,
    "$/kwh": _PER_KWH,
    "gbp/kwh": _PER_KWH,
    "£/kwh": _PER_KWH,
    "eur/mwh": _PER_MWH,
    "€/mwh": _PER_MWH,
    "usd/mwh": _PER_MWH,
    "$/mwh": _PER_MWH,
    "gbp/mwh": _PER_MWH,
    "£/mwh": _PER_MWH,
    "c€/kwh": _MINOR,
    "ct/kwh": _MINOR,
    "cent/kwh": _MINOR,
    "cents/kwh": _MINOR,
    "ceur/kwh": _MINOR,
    "eurcent/kwh": _MINOR,
    "eurcents/kwh": _MINOR,
    "¢/kwh": _MINOR,
    "p/kwh": _MINOR,
    "pence/kwh": _MINOR,
    "gbx/kwh": _MINOR,
}


def normalize_unit(unit: str | None) -> str | None:
    """Return a compact lowercase unit, or ``None`` when the unit is blank."""
    if unit is None:
        return None
    text = _SPACE.sub("", unit.strip().lower())
    return text or None


def price_scale(unit: str | None) -> Decimal | None:
    """Return the multiplier that turns ``unit`` into a per-kWh major amount.

    ``None`` means the unit is unrecognized. A blank unit returns ``1``.
    """
    key = normalize_unit(unit)
    if key is None:
        return _PER_KWH
    return _UNIT_SCALE.get(key)


def normalize_price(value: Decimal, unit: str | None) -> Decimal | None:
    """Convert ``value`` in ``unit`` to a per-kWh ``Decimal``, or ``None``."""
    scale = price_scale(unit)
    if scale is None:
        return None
    return value * scale
