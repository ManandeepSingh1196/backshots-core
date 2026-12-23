"""Hand-worked cases for the rules-based tax maths (T120). Every expected number is worked out
in the docstring, never taken from the code under test."""

from collections.abc import Sequence

import pytest

from bt.costs.tax_rules import GainItem, OpeningLoss, assess_years, parse_tax_rules

ABS = 1e-9


def assert_carried(actual: Sequence[OpeningLoss], *expected: tuple[str, int, float]) -> None:
    assert [(o.bucket, o.year) for o in actual] == [(b, y) for b, y, _ in expected]
    assert [o.amount for o in actual] == pytest.approx([a for _, _, a in expected], abs=ABS)


def test_g2_short_and_long_with_offset_and_exemption() -> None:
    """Year 1: short +20 and -100, long +300. Short nets to -80 (gains 20, losses 100). The
    offset short -> long leaves long 300 - 80 = 220, less the exemption 100 = 120 taxable,
    at 0.125 = 15. Short pays nothing and nothing is left to carry."""
    rules = parse_tax_rules(
        {
            "buckets": [
                {"name": "short", "netting": "per_tax_year", "rate": 0.2},
                {"name": "long", "netting": "per_tax_year", "rate": 0.125, "exemption": 100},
            ],
            "offsets": [{"loss": "short", "gain": "long"}],
        },
        {},
    )
    items = [GainItem(1, "short", 20.0), GainItem(1, "short", -100.0), GainItem(1, "long", 300.0)]
    (year,) = assess_years(rules, items)
    short, long = year.buckets

    assert (short.bucket, long.bucket) == ("short", "long")
    assert short.gains == pytest.approx(20.0, abs=ABS)
    assert short.losses == pytest.approx(100.0, abs=ABS)
    assert short.taxable == pytest.approx(0.0, abs=ABS)
    assert short.tax == pytest.approx(0.0, abs=ABS)
    assert long.gains == pytest.approx(300.0, abs=ABS)
    assert long.offset_used == pytest.approx(80.0, abs=ABS)
    assert long.carried_used == pytest.approx(0.0, abs=ABS)
    assert long.exemption_used == pytest.approx(100.0, abs=ABS)
    assert long.taxable == pytest.approx(120.0, abs=ABS)
    assert long.tax == pytest.approx(15.0, abs=ABS)
    assert year.tax == pytest.approx(15.0, abs=ABS)
    assert year.carried_out == ()


def test_g6_carry_forward_oldest_first_and_expiry() -> None:
    """Rate 0.3, carry 2 years. Y1 -100, Y2 -50, Y3 +120, Y4 +10, Y5 +40.
    Y1: carries (Y1, 100). Y2: carries (Y1, 100), (Y2, 50).
    Y3: 100 of Y1 then 20 of Y2 cover 120; tax 0; (Y2, 30) left, usable through Y4.
    Y4: 10 of Y2; tax 0; the last 20 expires, so nothing is carried.
    Y5: nothing carried, taxable 40, tax 12."""
    rules = parse_tax_rules(
        {
            "buckets": [
                {"name": "all", "netting": "per_tax_year", "rate": 0.3, "carry_forward_years": 2}
            ]
        },
        {},
    )
    amounts = [-100.0, -50.0, 120.0, 10.0, 40.0]
    years = assess_years(rules, [GainItem(i + 1, "all", a) for i, a in enumerate(amounts)])

    assert [y.year for y in years] == [1, 2, 3, 4, 5]
    assert [y.buckets[0].carried_used for y in years] == pytest.approx(
        [0.0, 0.0, 120.0, 10.0, 0.0], abs=ABS
    )
    assert [y.buckets[0].taxable for y in years] == pytest.approx(
        [0.0, 0.0, 0.0, 0.0, 40.0], abs=ABS
    )
    assert [y.tax for y in years] == pytest.approx([0.0, 0.0, 0.0, 0.0, 12.0], abs=ABS)
    assert_carried(years[0].carried_out, ("all", 1, 100.0))
    assert_carried(years[1].carried_out, ("all", 1, 100.0), ("all", 2, 50.0))
    assert_carried(years[2].carried_out, ("all", 2, 30.0))
    assert years[3].carried_out == ()
    assert years[4].carried_out == ()
