"""ChargeLedger and ChargeSchedule.reserve (ticket T117). Expected numbers are hand-computed."""

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bt.core.errors import InvariantError
from bt.core.types import InstrumentKind, Side
from bt.costs.charges import (
    ChargeLedger,
    ChargeLine,
    ChargeModel,
    ChargeQuote,
    ChargeSchedule,
    FillContext,
    parse_charge_rows,
)

D = date(2025, 3, 3)
D2 = D + timedelta(days=1)
TOL = 1e-9
SPOT = InstrumentKind.SPOT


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


def schedule(*rows: dict[str, object]) -> ChargeSchedule:
    return ChargeSchedule(parse_charge_rows(list(rows), "pack"))


def ledger(*rows: dict[str, object]) -> ChargeLedger:
    return ChargeLedger(ChargeModel(schedule(*rows)))


def fill(
    side: Side = Side.BUY,
    qty: float = 10,
    price: float = 100,
    symbol: str = "AAA",
    order_id: str = "o1",
    day: date = D,
) -> FillContext:
    return FillContext(
        order_id, symbol, SPOT, side, qty, price, datetime(2025, 3, 3, 5, tzinfo=UTC), day
    )


def take(led: ChargeLedger, f: FillContext) -> tuple[float, float]:
    """Quote, commit, and return (fee, charges)."""
    q = led.quote(f)
    led.commit(q)
    return q.fee, q.charges


def test_min_up_front() -> None:
    led = ledger(row("brokerage", rate=0.0003, min=20.0))
    # 0.0003 * 1,000 = 0.3 at the fill, clamp +19.7 up to 20: fee 20 at the first fill
    fee, charges = take(led, fill(qty=10, price=100))
    assert fee == pytest.approx(20.0, abs=TOL)
    assert charges == pytest.approx(0.0, abs=TOL)


def test_max_per_order_matches_t115() -> None:
    cap = row("brokerage", rate=0.0003, max=20.0)
    led = ledger(cap)
    # 0.0003 * 50,000 = 15 and 0.0003 * 30,000 = 9, both under the cap: each order alone
    assert take(led, fill(qty=500, price=100, order_id="a"))[0] == pytest.approx(15.0, abs=TOL)
    assert take(led, fill(qty=300, price=100, order_id="b"))[0] == pytest.approx(9.0, abs=TOL)
    # one order of 100,000: fill line 30, clamp -10 -> fee 20 at the fill (never 30 then -10 later)
    q = ledger(cap).quote(fill(qty=1000, price=100))
    assert q.fee == pytest.approx(20.0, abs=TOL)
    assert sorted(ln.amount for ln in q.lines) == [
        pytest.approx(-10.0, abs=TOL),
        pytest.approx(30.0, abs=TOL),
    ]


def test_per_order_plus_rate() -> None:
    led = ledger(row("brokerage", rate=0.125), row("flat", on="per_order", amount=16.0))
    q = led.quote(fill(qty=128, price=1))  # notional 128: 0.125 * 128 = 16 fee; flat 16
    assert q.fee == pytest.approx(16.0, abs=TOL)
    assert q.charges == pytest.approx(16.0, abs=TOL)
    assert sum(ln.amount for ln in q.lines) == pytest.approx(32.0, abs=TOL)


def _capped() -> ChargeLedger:
    return ledger(
        row("brokerage", rate=0.005, max=20.0, intraday=False),
        row("brokerage", rate=0.0003, intraday=True),
    )


def test_true_up_at_the_sell() -> None:
    """T115 `test_capped_delivery_with_uncapped_intraday_never_negative` (4b), per fill.

    Both orders are 1000 @ 100 = 100,000. Delivery 0.005 * 100,000 = 500, capped to 20;
    intraday 0.0003 * 100,000 = 30, no cap.
    Buy: fill line 500, clamp -480 -> fee 20; no sell yet, so no true-up: charges 0.
    Sell: fill 500, clamp -480 -> fee 20. The true-up now covers both sides (share 1 each):
    (-20 + 30) + (-20 + 30) = 20, so charges 20 (the buy's 10 and the sell's 10).
    Day total 20 + 20 + 20 = 60 = T115's 4b.
    """
    led = _capped()
    fee, charges = take(led, fill(Side.BUY, 1000, 100, order_id="b"))
    assert (fee, charges) == (pytest.approx(20.0, abs=TOL), pytest.approx(0.0, abs=TOL))
    fee2, charges2 = take(led, fill(Side.SELL, 1000, 100, order_id="s"))
    assert fee2 == pytest.approx(20.0, abs=TOL)
    assert charges2 == pytest.approx(20.0, abs=TOL)
    assert sum(ln.amount for ln in led.lines()) == pytest.approx(60.0, abs=TOL)


def test_per_security_on_the_first_sell_only() -> None:
    led = ledger(row("dp", on="per_security_sold_per_day", amount=13.5, side="sell"))
    fee, charges = take(led, fill(Side.SELL, 1, 10, order_id="a"))
    assert fee == pytest.approx(0.0, abs=TOL)
    assert charges == pytest.approx(13.5, abs=TOL)
    q = led.quote(fill(Side.SELL, 1, 10, order_id="b"))
    assert q.lines == ()
    assert (q.fee, q.charges) == (pytest.approx(0.0, abs=TOL), pytest.approx(0.0, abs=TOL))
    assert type(q.fee) is float
    assert type(q.charges) is float
    led.commit(q)
    # a buy never pays it
    assert led.quote(fill(Side.BUY, 1, 10, order_id="c")).lines == ()
    # the next day it is due again
    assert take(led, fill(Side.SELL, 1, 10, order_id="d", day=D2))[1] == pytest.approx(
        13.5, abs=TOL
    )


def test_charges_row_on_brokerage_is_fee() -> None:
    led = ledger(
        row("brokerage", rate=0.001), row("gst", on="charges", of=["brokerage"], rate=0.18)
    )
    fee, charges = take(led, fill(qty=100, price=100))  # notional 10,000: 10 + 0.18 * 10
    assert fee == pytest.approx(11.8, abs=TOL)
    assert charges == pytest.approx(0.0, abs=TOL)


def test_residue_is_carried_not_dropped() -> None:
    """Intraday-only row, rate 0.001. One buy of 1000 @ 1, then sells at price 1.
    With q = total sold (q < 1000), each side's true-up is 0.001 * q (buy: share q/1000 of
    0.001 * 1000), so the netted key is 2 * 0.001 * q = 0.002 * q.
    s0 sells 2e-6: key 4e-9 (each side 2e-9, above 1e-9), due 4e-9.
    s1 sells 3e-7: key 4e-9 + 6e-10 = 4.6e-9, delta 6e-10 < 1e-9: no line, left unposted.
    s2 sells 3e-7: key 5.2e-9, delta against the posted 4e-9 is 1.2e-9: emitted, carrying s1's
    6e-10. If skipped deltas were posted, s2 would show only 6e-10 and emit nothing."""
    sch = schedule(row("tt", rate=0.001, intraday=True))
    led = ChargeLedger(ChargeModel(sch))
    fills = [
        fill(Side.BUY, 1000, 1, order_id="b"),
        fill(Side.SELL, 2e-6, 1, order_id="s0"),
        fill(Side.SELL, 3e-7, 1, order_id="s1"),
        fill(Side.SELL, 3e-7, 1, order_id="s2"),
    ]
    quotes: list[ChargeQuote] = []
    for f in fills:
        q = led.quote(f)
        led.commit(q)
        quotes.append(q)
    assert quotes[0].lines == ()
    assert quotes[1].charges == pytest.approx(4e-9, abs=1e-13)
    assert quotes[2].lines == ()  # delta 6e-10 is skipped
    assert len(quotes[3].lines) == 1
    assert quotes[3].lines[0].amount == pytest.approx(1.2e-9, abs=1e-13)
    model = ChargeModel(sch)
    total = [ln for f in fills for ln in model.on_fill(f)] + model.on_day_end(D, fills)
    assert sum(ln.amount for ln in led.lines()) == pytest.approx(
        sum(ln.amount for ln in total), abs=1e-12 * len(fills)
    )


def test_residue_below_zero_is_skipped_and_unposted() -> None:
    # fill-stage line of 1e-13 * 1,000 = 1e-10 is under 1e-9: no line, no fee
    led = ledger(row("tiny", rate=1e-13))
    q = led.quote(fill(qty=10, price=100))
    assert q.lines == ()
    assert (q.fee, q.charges) == (pytest.approx(0.0, abs=TOL), pytest.approx(0.0, abs=TOL))
    assert type(q.fee) is float
    assert type(q.charges) is float
    led.commit(q)
    assert led.lines() == ()


def test_invariants() -> None:
    led = ledger(row("brokerage", rate=0.001))
    take(led, fill(order_id="a"))
    with pytest.raises(InvariantError):  # a second fill of order a
        led.quote(fill(order_id="a"))
    take(led, fill(order_id="c", day=D2))
    with pytest.raises(InvariantError):  # earlier day
        led.quote(fill(order_id="d", day=D))
    q1 = led.quote(fill(order_id="e", day=D2))
    q2 = led.quote(fill(order_id="f", day=D2))
    again = led.quote(fill(order_id="e", day=D2))  # quote changes nothing
    assert again.fill == q1.fill
    assert [replace(ln, amount=0.0) for ln in again.lines] == [
        replace(ln, amount=0.0) for ln in q1.lines
    ]
    assert [ln.amount for ln in again.lines] == pytest.approx(
        [ln.amount for ln in q1.lines], abs=TOL
    )
    assert again.fee == pytest.approx(q1.fee, abs=TOL)
    assert again.charges == pytest.approx(q1.charges, abs=TOL)
    led.commit(q1)
    with pytest.raises(InvariantError):  # q2 was quoted before q1 was committed
        led.commit(q2)
    with pytest.raises(InvariantError):  # committing q1 twice
        led.commit(q1)
    assert len(led.lines()) == 3


def test_quote_of_another_ledger_is_refused() -> None:
    a, b = ledger(row("brokerage", rate=0.001)), ledger(row("brokerage", rate=0.001))
    q = a.quote(fill())
    with pytest.raises(InvariantError):
        b.commit(q)
    a.commit(q)  # still fine for its own ledger
    assert len(a.lines()) == 1
    assert b.lines() == ()


def test_altered_quote_is_refused() -> None:
    led = ledger(row("brokerage", rate=0.001))
    q = led.quote(fill())
    with pytest.raises(InvariantError, match="altered"):
        led.commit(replace(q, fee=q.fee + 1.0))
    with pytest.raises(InvariantError, match="altered"):
        led.commit(replace(q, lines=()))
    assert led.lines() == ()  # nothing was posted by the refused commits


def test_non_finite_charges_are_refused() -> None:
    led = ledger(row("brokerage", rate=0.5, max=20.0))
    # notional 1e308 * 10 overflows to inf: fill line inf, clamp line -inf, fee nan
    with pytest.raises(InvariantError, match="not finite"):
        led.quote(fill(qty=1e308, price=10))
    take(led, fill(order_id="ok"))  # finite fills are unaffected


def test_empty_ledger_has_no_lines() -> None:
    assert ledger(row("brokerage", rate=0.001)).lines() == ()


def test_day_rollover_ignores_earlier_fills() -> None:
    led = ledger(row("tt", rate=0.01, intraday=True))
    take(led, fill(Side.BUY, 1000, 100, order_id="b"))
    # a sell the next day has no same-day buy to match: no true-up
    q = led.quote(fill(Side.SELL, 1000, 100, order_id="s", day=D2))
    assert q.lines == ()
    led.commit(q)
    # but a same-day sell does match: 0.01 * 100,000 on each side
    led2 = ledger(row("tt", rate=0.01, intraday=True))
    take(led2, fill(Side.BUY, 1000, 100, order_id="b"))
    assert take(led2, fill(Side.SELL, 1000, 100, order_id="s"))[1] == pytest.approx(2000.0, abs=TOL)


def test_dated_rows() -> None:
    led = ledger(
        row("brokerage", rate=0.0003, effective_to=D),
        row("brokerage", rate=0.0005, effective_from=D2),
    )
    assert take(led, fill(order_id="a", day=D))[0] == pytest.approx(0.3, abs=TOL)  # 0.0003 * 1000
    assert take(led, fill(order_id="b", day=D2))[0] == pytest.approx(0.5, abs=TOL)  # 0.0005 * 1000


def test_two_symbols_two_days_hand_numbers() -> None:
    """brokerage 0.001 (min 5, max 50), flat per_order 2, dp 10 per security sold per day,
    gst 0.1 of brokerage and flat.
    D, o1 buy AAA 100 @ 10 (1,000): brokerage 1.0, clamp +4 -> 5, gst on both 0.1 + 0.4: fee 5.5.
      flat 2 + gst 0.2: charges 2.2. No sell, no dp.
    D, o2 sell BBB 10 @ 1,000 (10,000): brokerage 10 (inside 5..50), gst 1: fee 11.
      flat 2 + 0.2, dp 10 (gst does not cover dp): charges 12.2.
    D, o3 sell BBB 20 @ 1,000 (20,000): brokerage 20, gst 2: fee 22. flat 2.2; dp already paid
      for BBB today: charges 2.2.
    D+1, o4 sell AAA 5,000 @ 10 (50,000): brokerage exactly the max 50, no clamp line, gst 5:
      fee 55. flat 2.2; dp is due again on a new day: charges 12.2."""
    led = ledger(
        row("brokerage", rate=0.001, min=5.0, max=50.0),
        row("flat", on="per_order", amount=2.0),
        row("dp", on="per_security_sold_per_day", amount=10.0, side="sell"),
        row("gst", on="charges", of=["brokerage", "flat"], rate=0.1),
    )
    steps = [
        (fill(Side.BUY, 100, 10, "AAA", "o1"), 5.5, 2.2),
        (fill(Side.SELL, 10, 1000, "BBB", "o2"), 11.0, 12.2),
        (fill(Side.SELL, 20, 1000, "BBB", "o3"), 22.0, 2.2),
        (fill(Side.SELL, 5000, 10, "AAA", "o4", day=D2), 55.0, 12.2),
    ]
    for f, fee, charges in steps:
        got_fee, got_charges = take(led, f)
        assert got_fee == pytest.approx(fee, abs=TOL)
        assert got_charges == pytest.approx(charges, abs=TOL)


# --- reserve ---------------------------------------------------------------------------------


def test_reserve_hand_numbers() -> None:
    sch = schedule(
        row("brokerage", rate=0.0003, min=20.0),
        row("gst", on="charges", of=["brokerage", "flat"], rate=0.1),
        row("flat", on="per_order", amount=5.0),
        row("dp", on="per_security_sold_per_day", amount=13.5, side="sell"),
    )
    # buy: brokerage clamp(0.3, 20) = 20 and flat 5, each times 1.1 -> 27.5
    assert sch.reserve(D, SPOT, Side.BUY, 1000) == pytest.approx(27.5, abs=TOL)
    # sell adds dp 13.5 (not in gst's of): 27.5 + 13.5
    assert sch.reserve(D, SPOT, Side.SELL, 1000) == pytest.approx(41.0, abs=TOL)


def test_reserve_edges() -> None:
    assert schedule().reserve(D, SPOT, Side.BUY, 1000) == pytest.approx(0.0, abs=TOL)
    sch = schedule(row("b", rate=0.001), row("p", applies_to=["perp"], rate=0.5))
    assert sch.reserve(D, SPOT, Side.BUY, 0.0) == pytest.approx(0.0, abs=TOL)
    assert sch.reserve(D, SPOT, Side.BUY, 1000) == pytest.approx(1.0, abs=TOL)  # perp row ignored
    # the larger of the any/true/false rows of one name, not their sum
    two = schedule(row("b", rate=0.001, intraday=False), row("b", rate=0.002, intraday=True))
    assert two.reserve(D, SPOT, Side.BUY, 1000) == pytest.approx(2.0, abs=TOL)
    # not in force that day
    old = schedule(row("b", rate=0.001, effective_to=D))
    assert old.reserve(D2, SPOT, Side.BUY, 1000) == pytest.approx(0.0, abs=TOL)
    for bad in (float("nan"), float("inf"), -1.0):
        with pytest.raises(InvariantError):
            old.reserve(D, SPOT, Side.BUY, bad)
    assert old.reserve(D, SPOT, Side.BUY, 1000) == pytest.approx(1.0, abs=TOL)


# --- properties ------------------------------------------------------------------------------

_rate = st.floats(min_value=0.0, max_value=0.01, allow_nan=False)
_amt = st.floats(min_value=0.0, max_value=50.0, allow_nan=False)
_side = st.sampled_from(["both", "buy", "sell"])


@st.composite
def _bounds(draw: st.DrawFn) -> dict[str, object]:
    """min and max drawn independently (each may be absent), ordered when both are present."""
    lo = draw(st.one_of(st.none(), st.floats(0.0, 60.0)))
    hi = draw(st.one_of(st.none(), st.floats(0.0, 60.0)))
    if lo is not None and hi is not None and lo > hi:
        lo, hi = hi, lo
    return {k: v for k, v in (("min", lo), ("max", hi)) if v is not None}


@st.composite
def schedules(draw: st.DrawFn) -> ChargeSchedule:
    rows: list[dict[str, object]] = []
    plain: list[str] = []
    for i in range(draw(st.integers(0, 3))):
        name = f"n{i}"
        plain.append(name)
        extra = draw(_bounds())
        side = draw(_side)
        if draw(st.booleans()):
            rows.append(row(name, rate=draw(_rate), side=side, **extra))
        else:
            rows.append(row(name, rate=draw(_rate), side=side, intraday=False, **extra))
            rows.append(row(name, rate=draw(_rate), side=side, intraday=True, **draw(_bounds())))
    if draw(st.booleans()):
        plain.append("po")
        rows.append(row("po", on="per_order", amount=draw(_amt), side=draw(_side)))
    if draw(st.booleans()):
        plain.append("ps")
        rows.append(
            row(
                "ps",
                on="per_security_sold_per_day",
                amount=draw(_amt),
                side=draw(st.sampled_from(["sell", "both"])),
            )
        )
    if plain and draw(st.booleans()):
        of = draw(st.lists(st.sampled_from(plain), min_size=1, max_size=len(plain), unique=True))
        rows.append(
            row("tax", on="charges", of=of, rate=draw(st.floats(0.0, 0.5)), side=draw(_side))
        )
    return schedule(*rows)


_fills = st.lists(
    st.tuples(
        st.sampled_from(["AAA", "BBB"]),
        st.sampled_from([Side.BUY, Side.SELL]),
        st.floats(0.5, 2000.0),
        st.floats(0.5, 500.0),
        st.integers(0, 1),  # trading day offset: fills are sorted by it, so day 2 follows day 1
    ),
    max_size=8,
)
_PROP = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _key(ln: ChargeLine) -> tuple[str, str, str]:
    return (ln.name, ln.origin, ln.symbol)


@_PROP
@given(sch=schedules(), spec=_fills)
def test_committed_lines_equal_t115_total(
    sch: ChargeSchedule, spec: list[tuple[str, Side, float, float, int]]
) -> None:
    model = ChargeModel(sch)
    led = ChargeLedger(model)
    ordered = sorted(spec, key=lambda t: t[4])
    fills = [
        fill(s, q, p, sym, f"o{i}", day=D + timedelta(days=d))
        for i, (sym, s, q, p, d) in enumerate(ordered)
    ]
    for f in fills:
        q = led.quote(f)
        assert q.fee >= 0.0
        raw_fee = sum(
            ln.amount
            for ln in q.lines
            if ln.stage == "fill" or (ln.stage == "day" and ln.order_id is not None)
        )
        assert raw_fee >= -1e-9 * max(1.0, abs(q.fee + q.charges))  # the floor hides no real loss
        assert q.fee + q.charges == pytest.approx(
            sum(ln.amount for ln in q.lines), abs=1e-12 * max(1.0, abs(q.fee + q.charges))
        )
        led.commit(q)
    want = [ln for f in fills for ln in model.on_fill(f)]
    for day in {f.day for f in fills}:
        want += model.on_day_end(day, [f for f in fills if f.day == day])
    want += [ln for f in fills for ln in model.on_order_done(f.order_id, [f])]
    got: dict[tuple[str, str, str], float] = {}
    exp: dict[tuple[str, str, str], float] = {}
    for ln in led.lines():
        got[_key(ln)] = got.get(_key(ln), 0.0) + ln.amount
    for ln in want:
        exp[_key(ln)] = exp.get(_key(ln), 0.0) + ln.amount
    scale = max(1.0, sum(abs(v) for v in exp.values()))
    for k in got.keys() | exp.keys():
        assert got.get(k, 0.0) == pytest.approx(exp.get(k, 0.0), abs=1e-9 * scale)


@_PROP
@given(
    sch=schedules(),
    side=st.sampled_from([Side.BUY, Side.SELL]),
    qty=st.floats(0.5, 2000.0),
    price=st.floats(0.5, 500.0),
)
def test_reserve_covers_the_first_fill(
    sch: ChargeSchedule, side: Side, qty: float, price: float
) -> None:
    q = ChargeLedger(ChargeModel(sch)).quote(fill(side, qty, price))
    cap = sch.reserve(D, SPOT, side, qty * price)
    assert q.fee + q.charges <= cap + 1e-9 * max(1.0, cap)
