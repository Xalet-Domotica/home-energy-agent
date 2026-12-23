"""Price-sensor unit normalization."""

from decimal import Decimal

import pytest

from energy_advisor.prices import normalize_price, price_scale


@pytest.mark.parametrize(
    ("unit", "value", "expected"),
    [
        ("EUR/kWh", "0.18", Decimal("0.18")),
        ("€/kWh", "0.18", Decimal("0.18")),
        ("c€/kWh", "18", Decimal("0.18")),
        ("cent/kWh", "18", Decimal("0.18")),
        ("USD/kWh", "0.22", Decimal("0.22")),
        ("GBP/kWh", "0.25", Decimal("0.25")),
        ("p/kWh", "25", Decimal("0.25")),
        ("EUR/MWh", "180", Decimal("0.180")),
        (None, "0.18", Decimal("0.18")),
        (" eur / kwh ", "0.18", Decimal("0.18")),
    ],
)
def test_common_units_normalize_to_per_kwh(unit: str | None, value: str, expected: Decimal) -> None:
    assert normalize_price(Decimal(value), unit) == expected


def test_unrecognized_unit_is_unusable() -> None:
    assert price_scale("kWh") is None
    assert normalize_price(Decimal("0.18"), "kWh") is None
