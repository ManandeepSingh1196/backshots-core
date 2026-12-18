"""Charge rows, schedule and model (ticket T115). Expected numbers are hand-computed."""

import tomllib
from datetime import UTC, date, datetime
from types import MappingProxyType
from typing import cast

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bt.core.errors import ConfigError, InvariantError, TimezoneError
from bt.core.types import InstrumentKind, Side
from bt.costs.charges import (
    ChargeLine,
    ChargeModel,
    ChargeRow,
    ChargeSchedule,
    FillContext,
    parse_charge_rows,
)

D = date(2025, 3, 3)
TOL = 1e-9


def row(name: str, /, **kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "name": name,
        "applies_to": ["spot"],
        "side": "both",
        "on": "notional",
        "effective_from": date(2020, 1, 1),
        "source": "x",
    }
    return {**base, **kw}


def model(*rows: dict[str, object]) -> ChargeModel:
    return ChargeModel(ChargeSchedule(parse_charge_rows(list(rows), "pack")))


def fill(
    side: Side = Side.BUY,
    qty: float = 10,
    price: float = 100,
    symbol: str = "AAA",
    order_id: str = "o1",
    day: date = D,
    kind: InstrumentKind = InstrumentKind.SPOT,
) -> FillContext:
    return FillContext(
        order_id, symbol, kind, side, qty, price, datetime(2025, 3, 3, 5, tzinfo=UTC), day
    )


def amounts(lines: list[ChargeLine]) -> dict[str, float]:
    out: dict[str, float] = {}
    for ln in lines:
        out[ln.name] = out.get(ln.name, 0.0) + ln.amount
    return out


def test_on_fill_notional_and_charges_on_charges() -> None:
    m = model(
        row("brokerage", rate=0.0003),
        row("exchange", rate=0.0000345),
        row("sales_tax", on="charges", of=["brokerage", "exchange"], rate=0.18),
    )
    lines = m.on_fill(fill())  # notional 1000
    got = amounts(lines)
    assert got["brokerage"] == pytest.approx(0.3, abs=TOL)  # 0.0003 * 1000
    assert got["exchange"] == pytest.approx(0.0345, abs=TOL)  # 0.0000345 * 1000
    assert got["sales_tax"] == pytest.approx(0.06021, abs=TOL)  # 0.18 * 0.3345
    assert {ln.stage for ln in lines} == {"fill"}
    assert (lines[0].order_id, lines[0].origin, lines[0].day) == ("o1", "pack", D)


def test_non_matching_rows_do_not_charge() -> None:
    m = model(row("sellonly", side="sell", rate=0.01), row("perp", applies_to=["perp"], rate=0.01))
    assert m.on_fill(fill()) == []


def test_day_end_min_max_per_order_and_tax_on_adjustment() -> None:
    m = model(
        row("brokerage", rate=0.0003, max=20.0),
        row("flat", on="per_order", amount=5.0),
        row("sales_tax", on="charges", of=["brokerage"], rate=0.18),
    )
    f1, f2 = fill(qty=500, price=100), fill(qty=300, price=100)  # notionals 50,000 and 30,000
    assert amounts(m.on_fill(f1))["brokerage"] == pytest.approx(15.0, abs=TOL)  # 0.0003 * 50000
    assert amounts(m.on_fill(f2))["brokerage"] == pytest.approx(9.0, abs=TOL)  # 0.0003 * 30000
    done = m.on_order_done("o1", [f1, f2])  # only the per_order amount: no clamp here
    assert [(ln.name, ln.stage) for ln in done] == [("flat", "order")]
    assert done[0].amount == pytest.approx(5.0, abs=TOL)
    lines = m.on_day_end(D, [f1, f2])
    got = amounts(lines)
    assert got["brokerage"] == pytest.approx(-4.0, abs=TOL)  # clamp(24, max 20) - 24
    assert got["sales_tax"] == pytest.approx(-0.72, abs=TOL)  # 0.18 * -4; flat not in of
    assert {(ln.stage, ln.order_id) for ln in lines} == {("day", "o1")}


def test_day_end_min_raises_and_no_line_when_within_bounds() -> None:
    m = model(row("brokerage", rate=0.0003, min=20.0))
    f = fill(qty=100, price=100)  # notional 10,000 -> 3
    assert amounts(m.on_day_end(D, [f]))["brokerage"] == pytest.approx(17.0, abs=TOL)  # 20 - 3
    inside = model(row("brokerage", rate=0.0003, min=1.0, max=20.0))
    assert inside.on_day_end(D, [f]) == []  # 3 is inside [1, 20]: no zero line


def test_open_order_is_clamped_at_day_end_without_on_order_done() -> None:
    m = model(
        row("brokerage", rate=0.0001, min=20.0, intraday=False),
        row("brokerage", rate=0.0, intraday=True),
    )
    buy = fill(Side.BUY, 10, 100, order_id="b")  # open past D; notional 1,000
    sell = fill(Side.SELL, 10, 100, order_id="s")
    # fill line 0.0001 * 1,000 = 0.1; clamp +19.9 to the floor 20; true-up (intraday 0) -20
    total = sum(ln.amount for f in (buy, sell) for ln in m.on_fill(f))
    total += sum(ln.amount for ln in m.on_day_end(D, [buy, sell]))
    assert total == pytest.approx(0.0, abs=TOL)
    # a buy alone: nothing to true up, the floor is charged: 0.1 + 19.9 = 20
    alone = sum(ln.amount for ln in m.on_fill(buy)) + sum(
        ln.amount for ln in m.on_day_end(D, [buy])
    )
    assert alone == pytest.approx(20.0, abs=TOL)


def test_order_edge_cases() -> None:
    m = model(row("flat", on="per_order", amount=5.0, side="sell"))
    assert m.on_order_done("o1", []) == []
    assert m.on_order_done("o1", [fill()]) == []  # a buy
    with pytest.raises(InvariantError):
        m.on_order_done("o1", [fill(), fill(symbol="BBB")])
    with pytest.raises(InvariantError):
        m.on_order_done("o2", [fill()])


def test_day_end_per_security_sold() -> None:
    m = model(row("dp", on="per_security_sold_per_day", amount=13.5, side="sell"))
    fills = [
        fill(Side.SELL, 1, 10, "AAA", "a"),
        fill(Side.SELL, 2, 10, "AAA", "b"),
        fill(Side.SELL, 3, 10, "BBB", "c"),
        fill(Side.BUY, 3, 10, "CCC", "d"),
    ]
    lines = m.on_day_end(D, fills)
    assert [(ln.symbol, ln.stage, ln.order_id) for ln in lines] == [
        ("AAA", "day", None),
        ("BBB", "day", None),
    ]
    assert [ln.amount for ln in lines] == [pytest.approx(13.5, abs=TOL)] * 2
    assert m.on_day_end(D, []) == []


def test_day_end_intraday_true_up_and_tax_on_it() -> None:
    m = model(
        row("transaction_tax", side="sell", rate=0.001, intraday=False),
        row("transaction_tax", side="sell", rate=0.00025, intraday=True),
        row("sales_tax", on="charges", of=["transaction_tax"], rate=0.18),
    )
    buy, sell = fill(Side.BUY, 10, 100, order_id="b"), fill(Side.SELL, 6, 110, order_id="s")
    # fill stage charges only the intraday=false row: 0.001 * 660 = 0.66
    assert amounts(m.on_fill(sell))["transaction_tax"] == pytest.approx(0.66, abs=TOL)
    lines = m.on_day_end(D, [buy, sell])
    tt = [ln for ln in lines if ln.name == "transaction_tax"]
    assert len(tt) == 1
    assert (tt[0].stage, tt[0].order_id) == ("intraday", None)
    # q = min(10, 6) = 6, n = 6 * 110 = 660: 0.00025 * 660 - 0.001 * 660 = -0.495
    assert tt[0].amount == pytest.approx(-0.495, abs=TOL)
    tax = [ln for ln in lines if ln.name == "sales_tax"]
    assert tax[0].amount == pytest.approx(-0.0891, abs=TOL)  # 0.18 * -0.495
    assert tax[0].stage == "intraday"


def test_intraday_uses_vwap_of_the_side_and_skips_unmatched() -> None:
    m = model(row("tt", rate=0.01, intraday=True))
    fills = [
        fill(Side.BUY, 4, 100, order_id="b1"),
        fill(Side.BUY, 6, 200, order_id="b2"),
        fill(Side.SELL, 5, 300, order_id="s1"),
    ]
    got = m.on_day_end(D, fills)
    # q = 5; buys vwap = (400 + 1200) / 10 = 160 -> n = 800 -> 8.0; sells n = 5 * 300 = 1500 -> 15.0
    assert sorted(ln.amount for ln in got) == [
        pytest.approx(8.0, abs=TOL),
        pytest.approx(15.0, abs=TOL),
    ]
    assert m.on_day_end(D, [fill(Side.BUY)]) == []  # nothing sold: no true-up


def test_day_end_rejects_fills_of_another_day() -> None:
    with pytest.raises(InvariantError):
        model(row("x", rate=0.1)).on_day_end(D, [fill(day=date(2025, 3, 4))])


def test_effective_dates_pick_the_row_by_fill_day() -> None:
    m = model(
        row("b", rate=0.0003, effective_to=date(2025, 3, 31)),
        row("b", rate=0.0004, effective_from=date(2025, 4, 1)),
    )
    old, new = date(2025, 3, 31), date(2025, 4, 1)
    assert amounts(m.on_fill(fill(day=old)))["b"] == pytest.approx(0.3, abs=TOL)  # 0.0003 * 1000
    assert amounts(m.on_fill(fill(day=new)))["b"] == pytest.approx(0.4, abs=TOL)  # 0.0004 * 1000
    assert m.on_fill(fill(day=date(2019, 12, 31))) == []


def test_in_force_is_inclusive_on_both_ends() -> None:
    rows = parse_charge_rows(
        [row("b", effective_from=date(2025, 1, 1), effective_to=date(2025, 1, 31), rate=0.1)],
        "pack",
    )
    sch = ChargeSchedule(rows)
    assert len(sch.in_force(date(2025, 1, 1))) == 1
    assert len(sch.in_force(date(2025, 1, 31))) == 1
    assert sch.in_force(date(2025, 2, 1)) == ()
    assert sch.in_force(date(2024, 12, 31)) == ()


def test_fill_context_validation() -> None:
    with pytest.raises(Exception, match="ts"):
        FillContext("o", "A", InstrumentKind.SPOT, Side.BUY, 1, 1, datetime(2025, 1, 1), D)  # noqa: DTZ001
    with pytest.raises(InvariantError):
        fill(qty=0)
    with pytest.raises(InvariantError):
        fill(price=float("nan"))


# --- validation --------------------------------------------------------------------------------

BAD: list[tuple[str, dict[str, object], str]] = [
    ("unknown key", row("a", rate=0.1, colour="red"), "unknown key"),
    ("missing", {"name": "a"}, "missing"),
    ("name type", row("a", rate=0.1, name=3), "name must be a string"),
    ("empty name", row("a", rate=0.1, name=""), "name must be"),
    ("applies_to type", row("a", rate=0.1, applies_to="spot"), "applies_to must be a list"),
    ("applies_to kind", row("a", rate=0.1, applies_to=["option"]), "applies_to must be"),
    ("applies_to mix", row("a", rate=0.1, applies_to=["*", "spot"]), "applies_to must be"),
    ("applies_to dup", row("a", rate=0.1, applies_to=["spot", "spot"]), "applies_to must be"),
    ("side", row("a", rate=0.1, side="long"), "side must be"),
    ("side type", row("a", rate=0.1, side=1), "side must be a string"),
    ("on", row("a", rate=0.1, on="turnover"), "on must be one of"),
    ("premium", row("a", rate=0.1, on="premium"), "roadmap 2.6"),
    ("exercise", row("a", rate=0.1, on="exercise_value"), "roadmap 2.6"),
    ("neither", row("a"), "exactly one of rate and amount"),
    ("both", row("a", rate=0.1, amount=1.0), "exactly one of rate and amount"),
    ("rate 1", row("a", rate=1.0), "rate must satisfy"),
    ("rate negative", row("a", rate=-0.1), "rate must satisfy"),
    ("rate nan", row("a", rate=float("nan")), "rate must satisfy"),
    ("rate bool", row("a", rate=True), "rate must be a number"),
    ("rate str", row("a", rate="0.1"), "rate must be a number"),
    ("amount negative", row("a", on="per_order", amount=-1), "amount must be >= 0"),
    ("amount inf", row("a", on="per_order", amount=float("inf")), "amount must be >= 0"),
    ("amount bool", row("a", on="per_order", amount=False), "amount must be a number"),
    ("notional amount", row("a", amount=1.0), "needs a rate"),
    ("per_order rate", row("a", on="per_order", rate=0.1), "needs an amount"),
    ("per_security rate", row("a", on="per_security_sold_per_day", rate=0.1), "needs an amount"),
    ("charges amount", row("a", on="charges", of=["b"], amount=1.0), "needs a rate"),
    ("of missing", row("a", on="charges", rate=0.1), "of is required"),
    ("of empty", row("a", on="charges", of=[], rate=0.1), "of is required"),
    ("of forbidden", row("a", rate=0.1, of=["b"]), "of is forbidden"),
    ("of type", row("a", on="charges", of="b", rate=0.1), "of must be a list"),
    ("of item type", row("a", on="charges", of=[1], rate=0.1), "of must be a list"),
    ("min per_order", row("a", on="per_order", amount=1.0, min=1.0), "min and max need"),
    ("min > max", row("a", rate=0.1, min=5.0, max=1.0), "above max"),
    ("min negative", row("a", rate=0.1, min=-1.0), "min and max must be"),
    ("min bool", row("a", rate=0.1, min=True), "min must be a number"),
    ("of empty on notional", row("a", rate=0.1, of=[]), "of is forbidden"),
    ("intraday str", row("a", rate=0.1, intraday="yes"), "intraday must be"),
    ("intraday int", row("a", rate=0.1, intraday=1), "intraday must be"),
    (
        "intraday per_security",
        row("a", on="per_security_sold_per_day", amount=1.0, intraday=True),
        "intraday needs",
    ),
    ("intraday per_order", row("a", on="per_order", amount=1.0, intraday=False), "intraday needs"),
    (
        "per_security buy",
        row("a", on="per_security_sold_per_day", amount=1.0, side="buy"),
        "sell or both",
    ),
    (
        "from missing",
        {k: v for k, v in row("a", rate=0.1).items() if k != "effective_from"},
        "missing",
    ),
    ("from str", row("a", rate=0.1, effective_from="2020-01-01"), "TOML date"),
    ("from datetime", row("a", rate=0.1, effective_from=datetime(2020, 1, 1)), "TOML date"),  # noqa: DTZ001
    ("to str", row("a", rate=0.1, effective_to="2020-01-01"), "TOML date"),
    ("to before from", row("a", rate=0.1, effective_to=date(2019, 1, 1)), "before effective_from"),
    ("source type", row("a", rate=0.1, source=1), "source must be a string"),
    (
        "pack source missing",
        {k: v for k, v in row("a", rate=0.1).items() if k != "source"},
        "source is required",
    ),
    ("pack source empty", row("a", rate=0.1, source=""), "source is required"),
]


@pytest.mark.parametrize(("case", "bad", "msg"), BAD, ids=[b[0] for b in BAD])
def test_bad_row_names_the_row(case: str, bad: dict[str, object], msg: str) -> None:
    with pytest.raises(ConfigError, match=r"charges\[1\]") as ei:
        parse_charge_rows([row("ok", rate=0.1), bad], "pack")
    assert msg in str(ei.value)


def test_error_names_the_row_name() -> None:
    with pytest.raises(ConfigError, match=r"charges\[0\] \(brokerage\)"):
        parse_charge_rows([row("brokerage")], "pack")


@pytest.mark.parametrize("key", ["rate", "amount", "min", "max"])
@pytest.mark.parametrize("bad", [10**400, -(10**400), float("inf"), float("nan")])
def test_huge_ints_inf_and_nan_are_config_errors(key: str, bad: object) -> None:
    base = row("a", rate=0.1) if key != "amount" else row("a", on="per_order", amount=1.0)
    with pytest.raises(ConfigError, match=rf"charges\[0\] \(a\): ({key}|min and max)") as ei:
        parse_charge_rows([{**base, key: bad}], "pack")
    assert not isinstance(ei.value.__cause__, OverflowError)


def test_toml_time_and_odd_values() -> None:
    doc = tomllib.loads(
        "a = 07:32:00\nb = 2020-01-01T00:00:00\nc = 2020-01-01T00:00:00Z\nd = 2020-01-01"
    )
    for key in "abc":
        with pytest.raises(ConfigError, match="TOML date"):
            parse_charge_rows([row("a", rate=0.1, effective_from=doc[key])], "pack")
    assert parse_charge_rows([row("a", rate=0.1, effective_from=doc["d"])], "pack")[0].index == 0


@pytest.mark.parametrize("raw", [None, "x", {"name": "a"}, 3, b"x"])
def test_raw_must_be_a_list(raw: object) -> None:
    with pytest.raises(ConfigError, match="array of tables"):
        parse_charge_rows(raw, "pack")


def test_row_must_be_a_table_and_origin_checked() -> None:
    with pytest.raises(ConfigError, match=r"charges\[0\]: must be a table"):
        parse_charge_rows([5], "pack")
    with pytest.raises(ConfigError, match="origin"):
        parse_charge_rows([], cast("object", "other"))  # pyright: ignore[reportArgumentType]


def test_accepts_tuples_proxies_ints_and_profile_without_source() -> None:
    r = {k: v for k, v in row("a", rate=0, applies_to=("spot",)).items() if k != "source"}
    rows = parse_charge_rows((MappingProxyType(r),), "profile")
    assert (rows[0].applies_to, rows[0].source) == (("spot",), None)
    assert rows[0].rate == pytest.approx(0.0, abs=TOL)
    assert rows[0].intraday is None
    rows2 = parse_charge_rows([row("a", on="per_order", amount=3, intraday="any")], "pack")
    assert rows2[0].amount == pytest.approx(3.0, abs=TOL)
    assert isinstance(rows2[0].amount, float)
    assert ChargeSchedule(tuple(rows)).rows == rows  # a tuple of rows is accepted


def test_direct_construction_is_validated() -> None:
    with pytest.raises(ConfigError, match=r"charges\[7\] \(x\)"):
        ChargeRow(7, "x", ("spot",), "both", "notional", date(2020, 1, 1), "config", rate=2.0)


def _s(*rows: dict[str, object]) -> ChargeSchedule:
    return ChargeSchedule(parse_charge_rows(list(rows), "pack"))


# a: buy, intraday=false, spot, 2020-01-01..2022-01-01
_A = {"side": "buy", "intraday": False, "effective_to": date(2022, 1, 1)}


@pytest.mark.parametrize(
    "other",
    [
        {},  # identical
        {"applies_to": ["*"]},
        {"side": "both"},
        {"intraday": "any"},  # any overlaps false
        {"effective_from": date(2022, 1, 1)},  # touches on the inclusive last day
    ],
)
def test_overlap_names_both_rows(other: dict[str, object]) -> None:
    a = row("b", rate=0.1, **_A)
    b = row("b", rate=0.2, **{**{"side": "buy", "intraday": False}, **other})
    with pytest.raises(ConfigError, match=r"charges\[0\] \(b\) and charges\[1\] \(b\) overlap"):
        _s(a, b)


@pytest.mark.parametrize(
    "other",
    [
        {"name": "c"},  # another name never overlaps
        {"applies_to": ["perp"]},
        {"side": "sell"},
        {"intraday": True},
        {"effective_from": date(2022, 1, 2)},
    ],
)
def test_no_overlap_cases(other: dict[str, object]) -> None:
    a = row("b", rate=0.1, **_A)
    b = {**row("b", rate=0.2, side="buy", intraday=False), **other}
    assert len(_s(a, b).rows) == 2


def test_of_must_name_a_non_charges_row() -> None:
    with pytest.raises(
        ConfigError, match=r"charges\[0\] \(t\): of names 'zzz', which is not a row"
    ):
        _s(row("t", on="charges", of=["zzz"], rate=0.1))
    with pytest.raises(ConfigError, match="itself a charges row"):
        _s(
            row("b", rate=0.1),
            row("t", on="charges", of=["b"], rate=0.1),
            row("u", on="charges", of=["t"], rate=0.1),
        )
    assert len(_s(row("b", rate=0.1), row("t", on="charges", of=["b"], rate=0.1)).rows) == 2


def test_of_across_dates_is_one_name() -> None:
    old = row("b", rate=0.1, effective_to=date(2021, 1, 1))
    new = row("b", rate=0.2, effective_from=date(2021, 1, 2))
    assert len(_s(old, new, row("t", on="charges", of=["b"], rate=0.1)).rows) == 3


def _capped(intraday_max: float | None = None) -> ChargeModel:
    return model(
        row("brokerage", rate=0.005, max=20.0, intraday=False),
        row(
            "brokerage",
            rate=0.0003,
            intraday=True,
            **({} if intraday_max is None else {"max": intraday_max}),
        ),
    )


def _stage(lines: list[ChargeLine], stage: str) -> list[float]:
    return [ln.amount for ln in lines if ln.stage == stage]


def _day_total(m: ChargeModel, fills: list[FillContext]) -> float:
    """Everything charged: fill, order and day-end lines (one day-end per fill day), all sides."""
    by_order: dict[str, list[FillContext]] = {}
    by_day: dict[date, list[FillContext]] = {}
    for f in sorted(fills, key=lambda x: x.day):
        by_order.setdefault(f.order_id, []).append(f)
        by_day.setdefault(f.day, []).append(f)
    lines = [ln for fs in by_day.values() for f in fs for ln in m.on_fill(f)]
    lines += [ln for oid, fs in by_order.items() for ln in m.on_order_done(oid, fs)]
    lines += [ln for d, fs in by_day.items() for ln in m.on_day_end(d, fs)]
    return sum(ln.amount for ln in lines)


def test_capped_delivery_with_uncapped_intraday_never_negative() -> None:
    m = _capped()
    buy = fill(Side.BUY, 1000, 100, symbol="BBB", order_id="b")
    sell = fill(Side.SELL, 1000, 100, symbol="BBB", order_id="s")
    # each order: 0.005 * 100,000 = 500 -> clamped to 20 (fill 500, day-end clamp -480)
    lines = m.on_day_end(D, [buy, sell])
    assert _stage(lines, "day") == [pytest.approx(-480.0, abs=TOL)] * 2
    # share 1; intraday 0.0003 * 100,000 = 30; delivery 20 -> +10 per side
    assert _stage(lines, "intraday") == [pytest.approx(10.0, abs=TOL)] * 2
    assert {ln.name for ln in lines} == {"brokerage"}
    # net 30 per side (20 + 10), never negative
    assert _day_total(m, [buy, sell]) == pytest.approx(60.0, abs=TOL)


def test_capped_delivery_with_capped_intraday_trues_up_to_zero() -> None:
    m = _capped(intraday_max=20.0)
    buy = fill(Side.BUY, 1000, 100, order_id="b")
    sell = fill(Side.SELL, 1000, 100, order_id="s")
    # intraday min(30, 20) = 20 = delivery: no true-up line
    assert _stage(m.on_day_end(D, [buy, sell]), "intraday") == []


def test_partial_intraday_share() -> None:
    m = _capped()
    buy = fill(Side.BUY, 1000, 100, order_id="b")
    sell = fill(Side.SELL, 400, 100, order_id="s")
    lines = m.on_day_end(D, [buy, sell])
    assert {ln.order_id for ln in lines if ln.stage == "intraday"} == {None}
    got = sorted(_stage(lines, "intraday"))
    # q = 400. Buy: share 0.4, intraday 30, delivery 20 -> 0.4 * 10 = +4.
    # Sell: share 1, N = 40,000: intraday 12, delivery min(200, 20) = 20 -> -8.
    assert got == [pytest.approx(-8.0, abs=TOL), pytest.approx(4.0, abs=TOL)]
    # buy 20 + 4 = 24, sell 20 - 8 = 12
    assert _day_total(m, [buy, sell]) == pytest.approx(36.0, abs=TOL)


def test_intraday_line_is_one_per_name_symbol_side_over_orders() -> None:
    m = model(row("tt", rate=0.01, intraday=True))
    fills = [
        fill(Side.BUY, 5, 100, order_id="b1"),
        fill(Side.BUY, 5, 100, order_id="b2"),
        fill(Side.SELL, 5, 100, order_id="s"),
    ]
    lines = m.on_day_end(D, fills)
    # q = 5; buy share 0.5 of each order: 0.5 * 5 + 0.5 * 5 = 5; sell share 1: 5
    assert [ln.amount for ln in lines] == [pytest.approx(5.0, abs=TOL)] * 2


def test_clamp_is_per_fill_day_across_an_effective_boundary() -> None:
    m = model(
        row("b", rate=0.001, max=20.0, effective_to=date(2025, 3, 31)),
        row("b", rate=0.001, max=20.0, effective_from=date(2025, 4, 1)),
    )
    f1 = fill(qty=30000, price=1, day=date(2025, 3, 31))  # 0.001 * 30,000 = 30
    f2 = fill(qty=10000, price=5, day=date(2025, 4, 1))  # 0.001 * 50,000 = 50
    assert amounts(m.on_fill(f1))["b"] == pytest.approx(30.0, abs=TOL)
    assert amounts(m.on_fill(f2))["b"] == pytest.approx(50.0, abs=TOL)
    assert m.on_order_done("o1", [f1, f2]) == []  # no per_order rows
    d1 = m.on_day_end(date(2025, 3, 31), [f1])
    d2 = m.on_day_end(date(2025, 4, 1), [f2])
    # each day is clamped on its own: 30 -> 20 (-10 on 03-31), 50 -> 20 (-30 on 04-01); 20 + 20 = 40
    assert [(ln.name, ln.day, ln.order_id, ln.stage) for ln in d1 + d2] == [
        ("b", date(2025, 3, 31), "o1", "day"),
        ("b", date(2025, 4, 1), "o1", "day"),
    ]
    assert [ln.amount for ln in d1 + d2] == [
        pytest.approx(-10.0, abs=TOL),
        pytest.approx(-30.0, abs=TOL),
    ]


def test_clamp_uses_each_fill_days_row() -> None:
    m = model(
        row("b", rate=0.001, max=5.0, effective_to=date(2025, 3, 31)),
        row("b", rate=0.001, effective_from=date(2025, 4, 1)),  # no cap any more
    )
    f1 = fill(qty=10000, price=1, day=date(2025, 3, 31))  # 0.001 * 10,000 = 10 -> cap 5
    f2 = fill(qty=10, price=1, day=date(2025, 4, 1))  # 0.01, no cap
    d1 = m.on_day_end(date(2025, 3, 31), [f1])
    assert [(ln.day, ln.amount) for ln in d1] == [(date(2025, 3, 31), pytest.approx(-5.0, abs=TOL))]
    assert m.on_day_end(date(2025, 4, 1), [f2]) == []


def test_per_order_amount_is_dated_the_latest_fill_day() -> None:
    m = model(row("flat", on="per_order", amount=5.0))
    f1, f2 = fill(day=date(2025, 3, 31)), fill(day=date(2025, 4, 1))
    lines = m.on_order_done("o1", [f1, f2])
    assert [ln.day for ln in lines] == [date(2025, 4, 1)]
    assert lines[0].amount == pytest.approx(5.0, abs=TOL)


D2 = date(2025, 3, 4)


def test_no_float_residue_lines() -> None:
    m = model(
        row("brokerage", rate=0.005, max=20.0, intraday=False),
        row("brokerage", rate=0.0003, intraday=True),
    )
    fills = [
        fill(Side.BUY, 1000, 100, order_id="b1"),  # notional 100,000
        fill(Side.BUY, 1000, 100 / 3, order_id="b2"),  # notional 100,000 / 3
        fill(Side.SELL, 2000, 100, order_id="s"),
    ]
    # both buys are capped at 20, so delivery is 20 each and the clamp lines are real; no
    # line may be float residue (|amount| < 1e-9 but not zero)
    for ln in m.on_day_end(D, fills):
        assert abs(ln.amount) >= 1e-9


def test_multi_day_order_pays_its_cap_each_day() -> None:
    m = model(row("brk", rate=0.005, max=20.0, intraday=False), row("brk", rate=0.0, intraday=True))
    b1, b2 = (
        fill(Side.BUY, 1000, 100, order_id="b"),
        fill(Side.BUY, 1000, 100, order_id="b", day=D2),
    )
    s1, s2 = (
        fill(Side.SELL, 1000, 100, order_id="s1"),
        fill(Side.SELL, 1000, 100, order_id="s2", day=D2),
    )
    for f in (b1, s1, b2, s2):
        m.on_fill(f)
    # each order-day: 0.005 * 100,000 = 500 -> 20, intraday 0 -> -20 on both sides, each day.
    assert _stage(m.on_day_end(D, [b1, s1]), "intraday") == [pytest.approx(-20.0, abs=TOL)] * 2
    assert _stage(m.on_day_end(D2, [b2, s2]), "intraday") == [pytest.approx(-20.0, abs=TOL)] * 2
    # b: fills 500 + 500, order -480 per day (20 + 20 = 40), day-end -20 - 20 -> 0; s1, s2 likewise.
    assert _day_total(m, [b1, s1, b2, s2]) == pytest.approx(0.0, abs=TOL)


def test_multi_day_order_pays_its_floor_each_day() -> None:
    m = model(
        row("brk", rate=0.0001, min=20.0, intraday=False), row("brk", rate=0.0, intraday=True)
    )
    b1, b2 = fill(Side.BUY, 10, 100, order_id="b"), fill(Side.BUY, 10, 100, order_id="b", day=D2)
    s1, s2 = (
        fill(Side.SELL, 10, 100, order_id="s1"),
        fill(Side.SELL, 10, 100, order_id="s2", day=D2),
    )
    for f in (b1, s1, b2, s2):
        m.on_fill(f)
    # b: 0.0001 * 1,000 = 0.1 -> floor 20 on each day, so -20 on both sides each day.
    assert _stage(m.on_day_end(D, [b1, s1]), "intraday") == [pytest.approx(-20.0, abs=TOL)] * 2
    assert _stage(m.on_day_end(D2, [b2, s2]), "intraday") == [pytest.approx(-20.0, abs=TOL)] * 2
    # b: 0.1 + 0.1 fill lines, +19.9 per day to the floor (20 + 20 = 40), day-end -40 -> 0 in all
    assert _day_total(m, [b1, s1, b2, s2]) == pytest.approx(0.0, abs=TOL)


DA, DB = date(2025, 3, 31), date(2025, 4, 1)
_OLD, _NEW = {"effective_to": DA}, {"effective_from": DB}
_NO_INTRADAY = row("brk", rate=0.0, intraday=True)  # intraday charge 0: reverses all delivery


def _rule_change_total(*rows: dict[str, object]) -> float:
    """Total of every line for a buy order over two days, each day closed by its own sell."""
    m = model(*rows, _NO_INTRADAY)
    return _day_total(
        m,
        [
            fill(Side.BUY, 1000, 100, order_id="b", day=DA),
            fill(Side.BUY, 1000, 100, order_id="b", day=DB),
            fill(Side.SELL, 1000, 100, order_id="s1", day=DA),
            fill(Side.SELL, 1000, 100, order_id="s2", day=DB),
        ],
    )


def test_rate_drop_between_days_stays_non_negative() -> None:
    # per order-day N = 100,000. 03-31: 0.005 * N = 500 -> 20. 04-01: 0.0001 * N = 10 (< cap).
    # b pays 20 + 10, s1 20, s2 10; the true-up (intraday 0) reverses each day's delivery: total 0.
    total = _rule_change_total(
        row("brk", rate=0.005, max=20.0, intraday=False, **_OLD),
        row("brk", rate=0.0001, max=20.0, intraday=False, **_NEW),
    )
    assert total == pytest.approx(0.0, abs=TOL)


def test_cap_shrink_between_days_stays_non_negative() -> None:
    # 03-31: 500 -> cap 100; 04-01: 500 -> cap 20. b 100 + 20, s1 100, s2 20, all reversed.
    total = _rule_change_total(
        row("brk", rate=0.005, max=100.0, intraday=False, **_OLD),
        row("brk", rate=0.005, max=20.0, intraday=False, **_NEW),
    )
    assert total == pytest.approx(0.0, abs=TOL)


def test_floor_shrink_between_days_stays_non_negative() -> None:
    # 0.0001 * N = 10: 03-31 floor 20 -> 20; 04-01 floor 5 -> 10 is above it, so 10.
    # b 20 + 10, s1 20, s2 10, all reversed.
    total = _rule_change_total(
        row("brk", rate=0.0001, min=20.0, intraday=False, **_OLD),
        row("brk", rate=0.0001, min=5.0, intraday=False, **_NEW),
    )
    assert total == pytest.approx(0.0, abs=TOL)


def test_tax_rate_change_between_days_stays_non_negative() -> None:
    # brokerage 20 per order-day. sales_tax on it: 0.18 on 03-31 (3.6), 0.10 on 04-01 (2.0).
    # Each day's reversal is taxed at that day's rate too, so every order nets to 0.
    total = _rule_change_total(
        row("brk", rate=0.005, max=20.0, intraday=False),
        row("tax", on="charges", of=["brk"], rate=0.18, **_OLD),
        row("tax", on="charges", of=["brk"], rate=0.10, **_NEW),
    )
    assert total == pytest.approx(0.0, abs=TOL)


def test_mixed_origins_post_two_halves() -> None:
    rows = (
        *parse_charge_rows([row("brk", rate=0.01, intraday=False)], "pack"),
        *parse_charge_rows([row("brk", rate=0.02, intraday=True)], "profile"),
    )
    m = ChargeModel(ChargeSchedule(rows))
    buy, sell = fill(Side.BUY, 10, 100, order_id="b"), fill(Side.SELL, 10, 100, order_id="s")
    lines = m.on_day_end(D, [buy, sell])
    # N = 1,000: delivery 0.01 * 1,000 = 10 (pack), intraday 0.02 * 1,000 = 20 (profile), share 1
    got = sorted((ln.origin, ln.amount) for ln in lines)
    assert [o for o, _ in got] == ["pack"] * 2 + ["profile"] * 2
    assert [a for _, a in got] == [
        pytest.approx(-10.0, abs=TOL),
        pytest.approx(-10.0, abs=TOL),
        pytest.approx(20.0, abs=TOL),
        pytest.approx(20.0, abs=TOL),
    ]


@settings(max_examples=200, deadline=None)
@given(
    rules=st.lists(
        st.tuples(
            st.floats(0, 0.9),  # delivery rate
            st.floats(0, 0.9),  # intraday rate
            st.one_of(st.none(), st.floats(0, 500)),  # delivery cap
            st.one_of(st.none(), st.floats(0, 5)),  # delivery floor
            st.one_of(st.none(), st.floats(0, 500)),  # intraday cap
            st.one_of(st.none(), st.floats(0, 5)),  # intraday floor
            st.floats(0, 0.9),  # tax rate
        ),
        min_size=2,
        max_size=2,
    ),
    orders=st.lists(
        st.tuples(
            st.sampled_from([Side.BUY, Side.SELL]),
            st.lists(
                st.tuples(st.floats(0.1, 1000), st.floats(0.1, 1000), st.sampled_from([DA, DB])),
                min_size=1,
                max_size=3,
            ),
        ),
        min_size=1,
        max_size=5,
    ),
)
def test_property_total_is_never_negative_when_rules_change_between_days(
    rules: list[tuple[float, float, float | None, float | None, float | None, float | None, float]],
    orders: list[tuple[Side, list[tuple[float, float, date]]]],
) -> None:
    def caps(lo: float | None, hi: float | None) -> dict[str, object]:
        out: dict[str, object] = {}
        if hi is not None:
            out["max"] = hi
        if lo is not None:
            out["min"] = lo if hi is None else min(lo, hi)
        return out

    rows: list[dict[str, object]] = []
    for eff, (r_d, r_i, c_d, f_d, c_i, f_i, tax) in zip((_OLD, _NEW), rules, strict=True):
        rows += [
            row("fee", rate=r_d, intraday=False, **eff, **caps(f_d, c_d)),
            row("fee", rate=r_i, intraday=True, **eff, **caps(f_i, c_i)),
            row("tax", on="charges", of=["fee"], rate=tax, **eff),
        ]
    fills = [
        fill(side, qty, price, symbol="AAA", order_id=f"o{i}", day=day)
        for i, (side, legs) in enumerate(orders)
        for qty, price, day in legs
    ]
    assert _day_total(model(*rows), fills) >= -1e-6


@settings(max_examples=200, deadline=None)
@given(
    r_del=st.floats(0, 0.9),
    r_int=st.floats(0, 0.9),
    cap_del=st.one_of(st.none(), st.floats(0, 500)),
    floor_del=st.one_of(st.none(), st.floats(0, 5)),
    cap_int=st.one_of(st.none(), st.floats(0, 500)),
    floor_int=st.one_of(st.none(), st.floats(0, 5)),
    orders=st.lists(
        st.tuples(
            st.sampled_from([Side.BUY, Side.SELL]),
            st.lists(
                st.tuples(st.floats(0.1, 1000), st.floats(0.1, 1000), st.sampled_from([D, D2])),
                min_size=1,
                max_size=3,
            ),
        ),
        min_size=1,
        max_size=5,
    ),
)
def test_property_a_names_total_is_never_negative_over_two_days(
    r_del: float,
    r_int: float,
    cap_del: float | None,
    floor_del: float | None,
    cap_int: float | None,
    floor_int: float | None,
    orders: list[tuple[Side, list[tuple[float, float, date]]]],
) -> None:
    def caps(lo: float | None, hi: float | None) -> dict[str, object]:
        out: dict[str, object] = {}
        if hi is not None:
            out["max"] = hi
        if lo is not None:
            out["min"] = lo if hi is None else min(lo, hi)
        return out

    m = model(
        row("fee", rate=r_del, intraday=False, **caps(floor_del, cap_del)),
        row("fee", rate=r_int, intraday=True, **caps(floor_int, cap_int)),
    )
    fills = [
        fill(side, qty, price, symbol="AAA", order_id=f"o{i}", day=day)
        for i, (side, legs) in enumerate(orders)
        for qty, price, day in legs
    ]
    assert _day_total(m, fills) >= -1e-6


# --- T116: trading day and the reservation upper bound ------------------------------------


def test_day_of_uses_the_tz() -> None:
    from zoneinfo import ZoneInfo

    m = ChargeModel(ChargeSchedule(()), tz=ZoneInfo("Asia/Kolkata"))  # UTC+5:30
    assert m.day_of(datetime(2025, 3, 3, 18, 29, tzinfo=UTC)) == date(2025, 3, 3)
    assert m.day_of(datetime(2025, 3, 3, 18, 30, tzinfo=UTC)) == date(2025, 3, 4)
    assert ChargeModel(ChargeSchedule(())).day_of(datetime(2025, 3, 3, 23, 59, tzinfo=UTC)) == D
    with pytest.raises(TimezoneError, match=r"day_of\.ts"):
        m.day_of(datetime(2025, 3, 3))  # noqa: DTZ001


_UB_ROWS = [
    row("brokerage", on="notional", rate=0.005, min=3, max=20, intraday=False),
    row("brokerage", on="notional", rate=0.0003, max=20, intraday=True),
    row("flat", on="per_order", amount=5),
    row("sales_tax", on="charges", rate=0.18, of=["brokerage"]),
    row("sell_only", on="notional", rate=0.01, side="sell"),
]


def test_upper_bound_hand_computed() -> None:
    sch = ChargeSchedule(parse_charge_rows(list(_UB_ROWS), "pack"))
    # buy, notional 1000: brokerage max(5, 0.3) -> max(5, 3)=5 vs max(0.3, 0)=0.3 -> 5, tax x1.18
    # = 5.9; flat 5. total 10.9. (the sell-only row does not apply to a buy)
    assert sch.upper_bound(D, InstrumentKind.SPOT, Side.BUY, 1000.0) == pytest.approx(10.9, abs=TOL)
    # sell, notional 100: brokerage max(0.5, 3)=3 -> 3.54; flat 5; sell_only 1.0 -> 9.54
    assert sch.upper_bound(D, InstrumentKind.SPOT, Side.SELL, 100.0) == pytest.approx(9.54, abs=TOL)
    perp = sch.upper_bound(D, InstrumentKind.PERP, Side.BUY, 1000.0)  # applies_to spot
    assert perp == pytest.approx(0.0, abs=TOL)
    old = sch.upper_bound(date(2000, 1, 1), InstrumentKind.SPOT, Side.BUY, 1.0)  # no rows yet
    assert old == pytest.approx(0.0, abs=TOL)
    assert sch.upper_bound(D, InstrumentKind.SPOT, Side.BUY, 0.0) == pytest.approx(8.54, abs=TOL)
    with pytest.raises(ConfigError):
        sch.upper_bound(D, InstrumentKind.SPOT, Side.BUY, float("nan"))
    with pytest.raises(ConfigError):
        sch.upper_bound(D, InstrumentKind.SPOT, Side.BUY, -1.0)


@settings(max_examples=100, deadline=None)
@given(
    qty=st.floats(0.001, 1e4),
    price=st.floats(0.01, 1e4),
    side=st.sampled_from([Side.BUY, Side.SELL]),
    parts=st.integers(1, 3),
)
def test_upper_bound_covers_fill_and_order_lines(
    qty: float, price: float, side: Side, parts: int
) -> None:
    sch = ChargeSchedule(parse_charge_rows(list(_UB_ROWS), "pack"))
    m = ChargeModel(sch)
    fills = [fill(side=side, qty=qty / parts, price=price) for _ in range(parts)]
    posted = sum(ln.amount for f in fills for ln in m.on_fill(f))
    posted += sum(ln.amount for ln in m.on_order_done("o1", fills))
    bound = sch.upper_bound(D, InstrumentKind.SPOT, side, qty * price)
    assert bound >= posted - 1e-9 * max(1.0, abs(posted))
