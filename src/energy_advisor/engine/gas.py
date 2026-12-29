"""Total gas use of one cumulative meter over a window. No I/O, no model calls."""

from __future__ import annotations

import bisect
import unicodedata
from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal

from energy_advisor.ha_client import MeterReading, hour_key, sum_counter_steps

# A smaller drop is rounding noise. A larger one is a reset or a glitch.
_STEP_NOISE = Decimal("0.000001")


def is_cubic_metres(unit: str | None) -> bool:
    """Whether ``unit`` is m³, however it is spelled."""
    return unicodedata.normalize("NFKC", unit or "").replace(" ", "").casefold() == "m3"


def total_gas_m3(
    readings: Sequence[MeterReading], start: datetime, end: datetime
) -> float | None:
    """Gas used in ``[start, end]``, or ``None`` unless the whole window is known.

    The reading in effect at ``start`` opens the window, and a meter that stays
    silent did not move. The result is ``None`` when there is no reading at or
    before ``start``, when any reading from then on has no number, when a unit is
    not m³, or when the meter steps down. Unlike the kWh meters, a drop is not
    skipped: a single bad reading would count the whole meter value as use.
    """
    ordered = sorted(readings, key=lambda item: hour_key(item.at))
    times = [hour_key(item.at) for item in ordered]
    opening = bisect.bisect_right(times, hour_key(start)) - 1
    if opening < 0:
        return None
    chain = ordered[opening : bisect.bisect_right(times, hour_key(end))]
    if any(item.value is None for item in chain):
        return None
    if any(item.unit is not None and not is_cubic_metres(item.unit) for item in chain):
        return None
    if any(
        later.value < earlier.value - _STEP_NOISE
        for earlier, later in zip(chain, chain[1:], strict=False)
    ):
        return None
    if len(chain) == 1:
        return 0.0
    return sum_counter_steps(chain)
