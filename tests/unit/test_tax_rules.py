import math
from collections import UserList
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from types import MappingProxyType

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from bt.core.errors import ConfigError, InvariantError
from bt.core.types import InstrumentKind
from bt.costs.tax_rules import (
    GainItem,
    Holding,
    OpeningLoss,
    TaxBucket,
    TaxOffset,
    TaxRules,
    YearAssessment,
    assess_years,
    parse_tax_rules,
)

ABS = 1e-9
SPOT = InstrumentKind.SPOT
PERP = InstrumentKind.PERP


def bucket(name: str, rate: float = 0.3, **kw: object) -> dict[str, object]:
    return {"name": name, "netting": "per_tax_year", "rate": rate, **kw}


def assert_carried(actual: Sequence[OpeningLoss], *expected: tuple[str, int, float]) -> None:
    assert [(o.bucket, o.year) for o in actual] == [(b, y) for b, y, _ in expected]
    assert [o.amount for o in actual] == pytest.approx([a for _, _, a in expected], abs=ABS)


def assert_bucket(
    b: TaxBucket, expected: tuple[object, ...], numbers: tuple[float, float, float]
) -> None:
    """`expected`: name, kinds, intraday, held_more_than, netting, carry_forward_years;
    `numbers`: rate, multiplier, exemption."""
    exact = (b.name, b.kinds, b.intraday, b.held_more_than, b.netting, b.carry_forward_years)
    assert exact == expected
    assert (b.rate, b.multiplier, b.exemption) == pytest.approx(numbers, abs=ABS)


def rules_of(*buckets: dict[str, object], offsets: Sequence[tuple[str, str]] = ()) -> TaxRules:
    raw = {"buckets": list(buckets), "offsets": [{"loss": a, "gain": b} for a, b in offsets]}
    return parse_tax_rules(raw, {})


# --- parsing ---------------------------------------------------------------------------------


def test_parse_defaults() -> None:
    rules = parse_tax_rules({"buckets": [bucket("a")]}, {})
    (a,) = rules.buckets
    assert_bucket(a, ("a", ("*",), None, None, "per_tax_year", 0), (0.3, 1.0, 0.0))
    assert rules.offsets == ()


def test_parse_every_key_and_profile_values() -> None:
    raw = {
        "buckets": [
            bucket(
                "long",
                rate="profile:tax.rate",  # type: ignore[arg-type]
                kinds=["spot"],
                intraday=False,
                held_more_than={"months": 12},
                multiplier=1.04,
                exemption="profile:tax.exempt",
                carry_forward_years=8,
            ),
            bucket("day", intraday=True, held_more_than={"days": 365}),
            bucket("rest", intraday="any"),
        ],
        "offsets": [{"loss": "day", "gain": "long"}],
    }
    rules = parse_tax_rules(raw, {"tax.rate": 0.125, "tax.exempt": 100.0})
    long, day, rest = rules.buckets
    assert_bucket(
        long,
        ("long", ("spot",), False, Holding(12, None), "per_tax_year", 8),
        (0.125, 1.04, 100.0),
    )
    assert (day.intraday, day.held_more_than) == (True, Holding(None, 365))
    assert rest.intraday is None
    assert rules.offsets == (TaxOffset("day", "long"),)


def test_parse_accepts_any_mapping_and_sequence() -> None:
    row = MappingProxyType(
        bucket("a", kinds=UserList(["perp"]), held_more_than=MappingProxyType({"days": 1}))
    )
    raw: Mapping[str, object] = MappingProxyType(
        {
            "buckets": UserList([row, MappingProxyType(bucket("b"))]),
            "offsets": (MappingProxyType({"loss": "a", "gain": "b"}),),
        }
    )
    rules = parse_tax_rules(raw, MappingProxyType({}))
    assert rules.buckets[0].kinds == ("perp",)
    assert rules.offsets == (TaxOffset("a", "b"),)
    items = UserList([GainItem(1, "b", 10.0)])
    assert assess_years(rules, items, ())[0].tax == pytest.approx(3.0, abs=ABS)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"surprise": 1}, "unknown key"),
        ({"effective_from": date(2024, 1, 1)}, "not supported yet"),
        ({"source": "x"}, "not supported yet"),
        ({"includes": ["funding"]}, "not supported yet"),
        ({"withholding": {}}, "not supported yet"),
        ({"name": ""}, "name"),
        ({"name": 3}, "name"),
        ({"kinds": "spot"}, "kinds"),
        ({"kinds": []}, "kinds"),
        ({"kinds": ["bond"]}, "kinds"),
        ({"kinds": ["spot", "spot"]}, "kinds"),
        ({"kinds": ["*", "spot"]}, "kinds"),
        ({"kinds": [1]}, "kinds"),
        ({"intraday": "yes"}, "intraday"),
        ({"intraday": 1}, "intraday"),
        ({"held_more_than": 12}, "held_more_than"),
        ({"held_more_than": {}}, "held_more_than"),
        ({"held_more_than": {"months": 1, "days": 1}}, "held_more_than"),
        ({"held_more_than": {"weeks": 1}}, "held_more_than"),
        ({"held_more_than": {"months": 0}}, "held_more_than"),
        ({"held_more_than": {"days": 1.5}}, "held_more_than"),
        ({"held_more_than": {"days": True}}, "held_more_than"),
        ({"netting": "monthly"}, "netting"),
        ({"rate": True}, "rate"),
        ({"rate": "0.3"}, "rate"),
        ({"rate": math.nan}, "rate"),
        ({"rate": -0.1}, "rate"),
        ({"rate": 1.0}, "rate"),
        ({"rate": "profile:tax.rate"}, r"\(a\).*tax\.rate"),
        ({"exemption": "profile:tax.exempt"}, r"\(a\).*tax\.exempt"),
        ({"multiplier": -1}, "multiplier"),
        ({"multiplier": math.inf}, "multiplier"),
        ({"multiplier": "profile:m"}, "multiplier"),
        ({"rate": 0.5, "multiplier": 2}, "multiplier"),
        ({"exemption": -1}, "exemption"),
        ({"exemption": math.inf}, "exemption"),
        ({"exemption": False}, "exemption"),
        ({"rate": 10**400}, "rate is too large"),
        ({"multiplier": 10**400}, "multiplier is too large"),
        ({"exemption": 10**400}, "exemption is too large"),
        ({"carry_forward_years": -1}, "carry_forward_years"),
        ({"carry_forward_years": 1.0}, "carry_forward_years"),
        ({"carry_forward_years": True}, "carry_forward_years"),
        ({"netting": "per_disposal", "carry_forward_years": 1}, "carry_forward_years"),
    ],
)
def test_parse_bucket_errors_name_the_row(change: dict[str, object], match: str) -> None:
    with pytest.raises(ConfigError, match=match) as err:
        parse_tax_rules({"buckets": [{**bucket("a"), **change}]}, {})
    assert "buckets[0]" in str(err.value)


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ({}, "buckets"),
        ({"buckets": []}, "buckets"),
        ({"buckets": {}}, "buckets"),
        ({"buckets": [1]}, r"buckets\[0\]"),
        ({"buckets": [{"netting": "per_tax_year", "rate": 0.1}]}, "name"),
        ({"buckets": [{"name": "a", "rate": 0.1}]}, "netting"),
        ({"buckets": [{"name": "a", "netting": "per_tax_year"}]}, "rate"),
        ({"buckets": [bucket("a")], "extra": 1}, "unknown key"),
        ({"buckets": [bucket("a")], "withholding": {}}, "not supported yet"),
        ({"buckets": [bucket("a"), bucket("a")]}, "duplicate"),
        ({"buckets": [bucket("a")], "offsets": {}}, "offsets"),
        ({"buckets": [bucket("a")], "offsets": [1]}, r"offsets\[0\]"),
        ({"buckets": [bucket("a")], "offsets": [{"loss": "a"}]}, r"offsets\[0\]"),
        ({"buckets": [bucket("a")], "offsets": [{"loss": "a", "gain": 1}]}, r"offsets\[0\]"),
        ({"buckets": [bucket("a")], "offsets": [{"loss": "a", "gain": "a"}]}, "different"),
        ({"buckets": [bucket("a")], "offsets": [{"loss": "a", "gain": "z"}]}, "z"),
        (
            {"buckets": [bucket("a")], "offsets": [{"loss": "a", "gain": "b", "source": "x"}]},
            "not supported yet",
        ),
        (
            {
                "buckets": [bucket("a"), bucket("b")],
                "offsets": [{"loss": "a", "gain": "b"}, {"loss": "a", "gain": "b"}],
            },
            "duplicate",
        ),
        (
            {
                "buckets": [bucket("a"), bucket("b", netting="per_disposal")],
                "offsets": [{"loss": "a", "gain": "b"}],
            },
            "per_disposal",
        ),
        (
            {
                "buckets": [bucket("a", netting="per_disposal"), bucket("b")],
                "offsets": [{"loss": "a", "gain": "b"}],
            },
            "per_disposal",
        ),
    ],
)
def test_parse_table_errors(raw: Mapping[str, object], match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        parse_tax_rules(raw, {})


@pytest.mark.parametrize("value", [True, math.nan, 1.5])
def test_parse_checks_profile_values(value: float) -> None:
    with pytest.raises(ConfigError, match="rate"):
        parse_tax_rules({"buckets": [{**bucket("a"), "rate": "profile:r"}]}, {"r": value})


def test_parse_refuses_a_huge_profile_value() -> None:
    with pytest.raises(ConfigError, match=r"buckets\[0\] \(a\): rate is too large"):
        parse_tax_rules({"buckets": [{**bucket("a"), "rate": "profile:r"}]}, {"r": 10**400})


# --- bucket_for ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("opened", "closed", "name"),
    [
        (date(2024, 1, 15), date(2025, 1, 15), "short"),
        (date(2024, 1, 15), date(2025, 1, 16), "long"),
        (date(2024, 2, 29), date(2025, 2, 28), "short"),
        (date(2024, 2, 29), date(2025, 3, 1), "long"),
    ],
)
def test_bucket_for_twelve_months(opened: date, closed: date, name: str) -> None:
    rules = rules_of(bucket("long", held_more_than={"months": 12}), bucket("short"))
    assert rules.bucket_for(SPOT, opened, closed, intraday=False).name == name


@pytest.mark.parametrize(
    ("months", "opened", "closed", "name"),
    [
        (1, date(2025, 1, 31), date(2025, 2, 28), "short"),
        (1, date(2025, 1, 31), date(2025, 3, 1), "long"),
        (1, date(2024, 1, 31), date(2024, 2, 29), "short"),
        (1, date(2024, 1, 31), date(2024, 3, 1), "long"),
        (1, date(2024, 12, 31), date(2025, 1, 31), "short"),
        (1, date(2024, 12, 31), date(2025, 2, 1), "long"),
        (120_000, date(2024, 1, 1), date(9999, 12, 31), "short"),
    ],
)
def test_bucket_for_month_ends(months: int, opened: date, closed: date, name: str) -> None:
    rules = rules_of(bucket("long", held_more_than={"months": months}), bucket("short"))
    assert rules.bucket_for(SPOT, opened, closed, intraday=False).name == name


def test_bucket_for_days_boundary() -> None:
    rules = rules_of(bucket("long", held_more_than={"days": 365}), bucket("short"))
    # 2023-01-01 + 365 days = 2024-01-01
    assert rules.bucket_for(SPOT, date(2023, 1, 1), date(2024, 1, 1), intraday=False).name == (
        "short"
    )
    assert rules.bucket_for(SPOT, date(2023, 1, 1), date(2024, 1, 2), intraday=False).name == (
        "long"
    )


def test_bucket_for_first_match_intraday_and_kind() -> None:
    rules = rules_of(
        bucket("day", intraday=True, kinds=["spot"]),
        bucket("overnight", intraday=False, kinds=["spot"]),
        bucket("any_spot", kinds=["spot"]),
        bucket("perp_day", kinds=["perp"], intraday=True),
    )
    d = date(2024, 1, 1)
    assert rules.bucket_for(SPOT, d, d, intraday=True).name == "day"
    assert rules.bucket_for(SPOT, d, d, intraday=False).name == "overnight"
    assert rules.bucket_for(PERP, d, d, intraday=True).name == "perp_day"
    with pytest.raises(ConfigError, match=r"perp.*2024-01-01.*2024-01-02"):
        rules.bucket_for(PERP, d, date(2024, 1, 2), intraday=False)
    with pytest.raises(InvariantError, match="before"):
        rules.bucket_for(SPOT, d, date(2023, 12, 31), intraday=False)


@pytest.mark.parametrize(
    ("opened", "closed"),
    [
        (datetime(2023, 1, 1, 23, tzinfo=UTC), datetime(2024, 1, 2, 1, tzinfo=UTC)),
        (date(2023, 1, 1), datetime(2024, 1, 2, tzinfo=UTC)),
        (datetime(2023, 1, 1, tzinfo=UTC), date(2024, 1, 2)),
    ],
)
def test_bucket_for_refuses_datetimes(opened: date, closed: date) -> None:
    rules = rules_of(bucket("long", held_more_than={"days": 365}), bucket("short"))
    with pytest.raises(InvariantError, match="datetime"):
        rules.bucket_for(SPOT, opened, closed, intraday=False)


# --- assess_years ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("order", "tax"),
    # Loss 100 against two gains of 100: offsetting `low` (0.1) first leaves `high` (0.3)
    # taxed, 100 * 0.3 = 30; `high` first leaves `low`, 100 * 0.1 = 10.
    [((("loss", "low"), ("loss", "high")), 30.0), ((("loss", "high"), ("loss", "low")), 10.0)],
)
def test_offsets_follow_table_order(order: tuple[tuple[str, str], ...], tax: float) -> None:
    rules = rules_of(bucket("loss"), bucket("low", 0.1), bucket("high", 0.3), offsets=order)
    items = [GainItem(1, "loss", -100.0), GainItem(1, "low", 100.0), GainItem(1, "high", 100.0)]
    assert assess_years(rules, items)[0].tax == pytest.approx(tax, abs=ABS)


def test_offset_is_one_way() -> None:
    """Long loss 100, short gain 100 at 0.2: the offset is short -> long only, so tax 20 and
    the long loss stays."""
    rules = rules_of(
        bucket("short", 0.2), bucket("long", carry_forward_years=1), offsets=[("short", "long")]
    )
    (year,) = assess_years(rules, [GainItem(1, "short", 100.0), GainItem(1, "long", -100.0)])
    assert year.tax == pytest.approx(20.0, abs=ABS)
    assert_carried(year.carried_out, ("long", 1, 100.0))


def test_carried_loss_reduces_own_bucket_first_then_targets() -> None:
    """Y1 short -100. Y2 short +60, long +100: 60 on short, 40 on long, long 60 * 0.125 = 7.5."""
    rules = rules_of(
        bucket("short", 0.2, carry_forward_years=4),
        bucket("long", 0.125),
        offsets=[("short", "long")],
    )
    items = [GainItem(1, "short", -100.0), GainItem(2, "short", 60.0), GainItem(2, "long", 100.0)]
    short, long = assess_years(rules, items)[1].buckets
    assert short.carried_used == pytest.approx(60.0, abs=ABS)
    assert long.carried_used == pytest.approx(40.0, abs=ABS)
    assert long.tax == pytest.approx(7.5, abs=ABS)


def test_same_year_losses_go_by_rule_order_after_year() -> None:
    """Y1 carries a 50 and b 50; Y2 gain 60 in c. `a` is first in rule order although its
    offset is listed last: all 50 of a, then 10 of b."""
    rules = rules_of(
        bucket("a", carry_forward_years=3),
        bucket("b", carry_forward_years=3),
        bucket("c"),
        offsets=[("b", "c"), ("a", "c")],
    )
    items = [GainItem(1, "b", -50.0), GainItem(1, "a", -50.0), GainItem(2, "c", 60.0)]
    assert_carried(assess_years(rules, items)[1].carried_out, ("b", 1, 40.0))


def test_per_disposal_ignores_losses() -> None:
    """+100 and -60 at 0.3: tax on 100 only, 30."""
    rules = rules_of(bucket("a", netting="per_disposal"))
    (year,) = assess_years(rules, [GainItem(1, "a", 100.0), GainItem(1, "a", -60.0)])
    assert year.buckets[0].losses == pytest.approx(60.0, abs=ABS)
    assert year.buckets[0].taxable == pytest.approx(100.0, abs=ABS)
    assert year.tax == pytest.approx(30.0, abs=ABS)
    assert year.carried_out == ()


def test_unused_exemption_is_lost() -> None:
    """Exemption 100: Y1 gain 40 uses 40; Y2 gain 150 is taxable 50, not 0."""
    rules = rules_of(bucket("a", exemption=100, carry_forward_years=5))
    first, second = assess_years(rules, [GainItem(1, "a", 40.0), GainItem(2, "a", 150.0)])
    assert first.buckets[0].exemption_used == pytest.approx(40.0, abs=ABS)
    assert first.tax == pytest.approx(0.0, abs=ABS)
    assert first.carried_out == ()
    assert second.buckets[0].taxable == pytest.approx(50.0, abs=ABS)


def test_per_disposal_exemption() -> None:
    """+100 and -60, exemption 30: the loss is ignored, taxable 100 - 30 = 70, at 0.3 = 21."""
    rules = rules_of(bucket("a", netting="per_disposal", exemption=30))
    (year,) = assess_years(rules, [GainItem(1, "a", 100.0), GainItem(1, "a", -60.0)])
    assert year.buckets[0].exemption_used == pytest.approx(30.0, abs=ABS)
    assert year.buckets[0].taxable == pytest.approx(70.0, abs=ABS)
    assert year.tax == pytest.approx(21.0, abs=ABS)


def test_multiplier() -> None:
    """100 * 0.3 * 1.04 = 31.2."""
    rules = rules_of(bucket("a", multiplier=1.04))
    assert assess_years(rules, [GainItem(1, "a", 100.0)])[0].tax == pytest.approx(31.2, abs=ABS)


def test_opening_losses_used_oldest_first() -> None:
    """Openings 2021: 50, 2020: 30 (given newest first). Gain 40: 30 of 2020, 10 of 2021."""
    rules = rules_of(bucket("a", carry_forward_years=8))
    opening = [OpeningLoss("a", 2021, 50.0), OpeningLoss("a", 2020, 30.0)]
    (year,) = assess_years(rules, [GainItem(2024, "a", 40.0)], opening)
    assert year.tax == pytest.approx(0.0, abs=ABS)
    assert_carried(year.carried_out, ("a", 2021, 40.0))


def test_expired_opening_losses_are_ignored() -> None:
    """Carry 2: a 2021 loss is usable through 2023, not in 2024; 2022 is."""
    rules = rules_of(bucket("a", carry_forward_years=2))
    opening = [OpeningLoss("a", 2021, 50.0), OpeningLoss("a", 2022, 10.0)]
    (year,) = assess_years(rules, [GainItem(2024, "a", 40.0)], opening)
    assert year.buckets[0].carried_used == pytest.approx(10.0, abs=ABS)
    assert year.tax == pytest.approx(9.0, abs=ABS)


@pytest.mark.parametrize("year", [2024, 2025])
def test_opening_loss_from_an_assessed_year_is_refused(year: int) -> None:
    rules = rules_of(bucket("a", carry_forward_years=2))
    with pytest.raises(InvariantError, match="before"):
        assess_years(rules, [GainItem(2024, "a", 1.0)], [OpeningLoss("a", year, 1.0)])


def test_year_range() -> None:
    rules = rules_of(bucket("a", carry_forward_years=9))
    assert assess_years(rules, []) == ()
    assert assess_years(rules, [], [OpeningLoss("a", 2020, 5.0)]) == ()
    opened = assess_years(rules, [], [OpeningLoss("a", 2020, 5.0)], through=2022)
    assert [y.year for y in opened] == [2021, 2022]
    gap = assess_years(rules, [GainItem(2020, "a", 1.0), GainItem(2023, "a", 1.0)])
    assert [y.year for y in gap] == [2020, 2021, 2022, 2023]
    longer = assess_years(rules, [GainItem(2020, "a", 1.0)], through=2022)
    assert [y.year for y in longer] == [2020, 2021, 2022]
    assert longer[2].tax == pytest.approx(0.0, abs=ABS)
    assert assess_years(rules, [], through=2022) == ()


@pytest.mark.parametrize(
    ("items", "opening", "through"),
    [
        ([GainItem(2020, "a", 1.0), GainItem(2023, "a", 1.0)], [], 2022),
        ([GainItem(2020, "a", 1.0)], [], 2019),
        ([], [OpeningLoss("a", 2020, 5.0)], 2020),
    ],
)
def test_through_before_the_last_year_is_refused(
    items: list[GainItem], opening: list[OpeningLoss], through: int
) -> None:
    with pytest.raises(InvariantError, match="through"):
        assess_years(rules_of(bucket("a")), items, opening, through=through)


def test_opening_loss_of_a_per_disposal_bucket_is_refused() -> None:
    rules = rules_of(bucket("flat", netting="per_disposal"))
    with pytest.raises(InvariantError, match="'flat' is per_disposal"):
        assess_years(rules, [GainItem(2, "flat", 1.0)], [OpeningLoss("flat", 1, 1.0)])


def test_float_residue_is_not_carried() -> None:
    """0.3 - 0.1 - 0.2 is not exactly 0 in floats; no dust loss may be left over."""
    rules = rules_of(bucket("a", carry_forward_years=5))
    items = [GainItem(1, "a", -0.3), GainItem(2, "a", 0.1), GainItem(3, "a", 0.2)]
    assert assess_years(rules, items)[-1].carried_out == ()


@pytest.mark.parametrize("as_opening", [False, True])
def test_float_residue_of_large_amounts_is_not_carried(as_opening: bool) -> None:
    """A loss of exactly the sum of three later gains; taking them off one at a time leaves
    about 1.5e-08."""
    rules = rules_of(bucket("a", carry_forward_years=5))
    gains = [58259340.72, 67005105.08, 73156666.32]
    loss = math.fsum(gains)
    items = [GainItem(2 + n, "a", g) for n, g in enumerate(gains)]
    if as_opening:
        years = assess_years(rules, items, [OpeningLoss("a", 1, loss)])
    else:
        years = assess_years(rules, [GainItem(1, "a", -loss), *items])
    assert years[-1].carried_out == ()


@pytest.mark.parametrize(
    ("items", "opening"),
    [
        ([GainItem(1, "a", 1e308), GainItem(1, "a", 1e308)], []),
        ([GainItem(1, "a", -1e308), GainItem(1, "a", -1e308)], []),
        ([GainItem(2, "a", 1.0)], [OpeningLoss("a", 1, 1e308), OpeningLoss("a", 1, 1e308)]),
    ],
)
def test_amounts_too_large_to_add_up(items: list[GainItem], opening: list[OpeningLoss]) -> None:
    with pytest.raises(InvariantError, match="too large"):
        assess_years(rules_of(bucket("a", carry_forward_years=2)), items, opening)


def test_year_tax_too_large_to_add_up() -> None:
    rules = rules_of(bucket("a", 0.9), bucket("b", 0.9))
    with pytest.raises(InvariantError, match="too large"):
        assess_years(rules, [GainItem(1, "a", 1.5e308), GainItem(1, "b", 1.5e308)])


@pytest.mark.parametrize(
    ("items", "opening"),
    [
        ([GainItem(1, "a", math.nan)], []),
        ([GainItem(1, "a", math.inf)], []),
        ([GainItem(1, "z", 1.0)], []),
        ([GainItem(2, "a", 1.0)], [OpeningLoss("z", 1, 1.0)]),
        ([GainItem(2, "a", 1.0)], [OpeningLoss("a", 1, math.inf)]),
        ([GainItem(2, "a", 1.0)], [OpeningLoss("a", 1, 0.0)]),
        ([GainItem(2, "a", 1.0)], [OpeningLoss("a", 1, -1.0)]),
    ],
)
def test_bad_amounts_and_buckets(items: list[GainItem], opening: list[OpeningLoss]) -> None:
    with pytest.raises(InvariantError):
        assess_years(rules_of(bucket("a")), items, opening)


# --- properties ------------------------------------------------------------------------------

NAMES = ("a", "b", "c")
PAIRS = tuple((x, y) for x in NAMES for y in NAMES if x != y)
amounts = st.integers(-1000, 1000).map(lambda n: n / 7)


@st.composite
def rule_sets(draw: st.DrawFn) -> TaxRules:
    buckets = [
        bucket(
            n,
            draw(st.sampled_from([0.0, 0.1, 0.3])),
            exemption=draw(st.sampled_from([0, 25])),
            carry_forward_years=draw(st.integers(0, 3)),
        )
        for n in NAMES
    ]
    offsets = draw(st.lists(st.sampled_from(PAIRS), unique=True))
    return rules_of(*buckets, offsets=offsets)


items_st = st.lists(
    st.builds(GainItem, st.integers(1, 6), st.sampled_from(NAMES), amounts), max_size=20
)
opening_st = st.lists(
    st.builds(OpeningLoss, st.sampled_from(NAMES), st.integers(-3, 0), st.integers(1, 500)),
    max_size=4,
)


def total_tax(years: Sequence[YearAssessment]) -> float:
    return math.fsum(y.tax for y in years)


@settings(max_examples=200, deadline=None)
@given(rule_sets(), items_st, opening_st)
def test_tax_is_non_negative_and_losses_are_conserved(
    rules: TaxRules, items: list[GainItem], opening: list[OpeningLoss]
) -> None:
    years = assess_years(rules, items, opening, through=6)
    assume(years)  # no items and no opening losses: nothing to assess
    cfy = {b.name: b.carry_forward_years for b in rules.buckets}
    first = years[0].year
    held = {(o.bucket, o.year): 0.0 for o in opening if o.year + cfy[o.bucket] >= first}
    for o in opening:
        if (o.bucket, o.year) in held:
            held[(o.bucket, o.year)] += o.amount
    for y in years:
        for name in NAMES:
            net = math.fsum(i.amount for i in items if (i.year, i.bucket) == (y.year, name))
            if net < 0:
                held[(name, y.year)] = -net
        used = math.fsum(b.offset_used + b.carried_used for b in y.buckets)
        out = {(o.bucket, o.year): o.amount for o in y.carried_out}
        assert all(v <= held[k] + 1e-6 for k, v in out.items())
        # What is neither used nor carried has expired, and only an expiring loss may vanish.
        dropped = math.fsum(held.values()) - used - math.fsum(out.values())
        expiring = math.fsum(v for (n, yr), v in held.items() if yr + cfy[n] <= y.year)
        assert -1e-6 <= dropped <= expiring + 1e-6
        assert all(b.tax >= 0 and b.taxable >= 0 for b in y.buckets)
        held = out


@settings(max_examples=200, deadline=None)
@given(rule_sets(), items_st, opening_st, st.data())
def test_item_order_does_not_matter(
    rules: TaxRules, items: list[GainItem], opening: list[OpeningLoss], data: st.DataObject
) -> None:
    shuffled = data.draw(st.permutations(items))
    reopened = data.draw(st.permutations(opening))
    assert assess_years(rules, shuffled, reopened) == assess_years(rules, items, opening)


@settings(max_examples=200, deadline=None)
@given(
    rule_sets(),
    items_st,
    opening_st,
    st.builds(GainItem, st.integers(1, 6), st.sampled_from(NAMES), st.integers(-1000, -1)),
)
def test_adding_a_loss_never_raises_total_tax(
    rules: TaxRules, items: list[GainItem], opening: list[OpeningLoss], loss: GainItem
) -> None:
    before = total_tax(assess_years(rules, items, opening, through=6))
    after = total_tax(assess_years(rules, [*items, loss], opening, through=6))
    assert after <= before + 1e-6
