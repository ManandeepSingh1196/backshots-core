"""Charges in the broker's funds checks (ticket T118): BrokerSim + Portfolio driven directly.

Expected numbers are hand-computed; the working is in each docstring.
"""

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bt.core.errors import ExecutionError
from bt.core.events import EventLog
from bt.core.types import (
    Bar,
    Fill,
    Instrument,
    InstrumentKind,
    Order,
    OrderStatus,
    OrderType,
    Side,
    Step,
)
from bt.costs.charges import (
    ChargeLedger,
    ChargeModel,
    ChargeSchedule,
    FillContext,
    parse_charge_rows,
)
from bt.costs.tax import PerDisposalTax
from bt.engine import loop
from bt.execution.broker_sim import BrokerSim
from bt.execution.fees import VenueFees
from bt.execution.slippage import FixedBps
from bt.portfolio.lots import FifoLotBook
from bt.portfolio.mixed import MixedPortfolio
from bt.portfolio.portfolio import Portfolio
from tests.support.tax_settings import per_disposal, yearly_net

T0 = datetime(2025, 3, 3, tzinfo=UTC)
ABS = 1e-9


def inst(sym: str = "A", kind: InstrumentKind = InstrumentKind.SPOT) -> Instrument:
    return Instrument(sym, sym, kind, sym, "USDT", 1.0, 1.0, 1.0, 0.01, 0.0, 0.0, 1.0, 0.0)


SPOT = inst()
PERP = inst("P", InstrumentKind.PERP)


def row(name: str, /, **kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "name": name,
        "applies_to": ["spot", "perp"],
        "side": "both",
        "on": "notional",
        "effective_from": date(2020, 1, 1),
        "source": "x",
    }
    return {**base, **kw}


def schedule(*rows: dict[str, object]) -> ChargeSchedule:
    return ChargeSchedule(parse_charge_rows(list(rows), "pack"))


class Rig:
    """One BrokerSim with a ledger and its account; step n is n hours after T0."""

    def __init__(
        self,
        pf: Portfolio | MixedPortfolio,
        insts: list[Instrument],
        sch: ChargeSchedule,
        *,
        tax: PerDisposalTax | None = None,
        trading_day: Callable[[datetime], date] | None = None,
    ) -> None:
        self.pf = pf
        self.insts = {i.symbol: i for i in insts}
        self.tax = tax
        self.lots = None if tax is None else FifoLotBook()
        self.log = EventLog()
        self.ledger = ChargeLedger(ChargeModel(sch))
        self.broker = BrokerSim(
            insts,
            VenueFees(),
            FixedBps(0),
            pf.view(),
            self.log,
            tax=tax,
            lots=self.lots,
            charges=self.ledger,
            trading_day=trading_day,
        )
        self.n = 0
        self.ids = 0
        self.fills: list[Fill] = []
        self.broker.process(Step(T0, {}, []))

    def apply(self, fills: list[Fill]) -> list[Fill]:
        for f in fills:
            self.pf.apply_fill(f)
            if self.tax is not None and self.lots is not None:
                for e in self.tax.on_fill(f, self.lots, self.insts[f.symbol]):
                    self.pf.apply_tax(e)
        self.fills += fills
        return fills

    def order(self, side: Side, qty: float, sym: str = "A", *, reduce_only: bool = False) -> Order:
        self.ids += 1
        return Order(f"o{self.ids}", sym, side, qty, OrderType.MARKET, reduce_only=reduce_only)

    def go(self, price: float, *orders: Order) -> list[Fill]:
        """Submit orders and fill them at `price` on the next step."""
        self.broker.submit(orders)
        self.n += 1
        ts = T0 + timedelta(hours=self.n)
        bars = {s: Bar(s, ts, price, price, price, price, 1e9, 1e12) for s in self.insts}
        return self.apply(self.broker.process(Step(ts, bars, [])))

    def hold(self, sym: str, side: Side, qty: float, price: float) -> None:
        """Put a position on directly (no charges, the ledger never sees it)."""
        f = Fill(f"seed-{sym}", sym, T0, side, qty, price, 0.0, 0.0, False)
        self.apply([f])

    def reasons(self) -> list[str]:
        return [o.reason for o in self.log.orders() if o.status == OrderStatus.REJECTED]


def spot_rig(cash: float, *rows: dict[str, object], **kw: object) -> Rig:
    return Rig(Portfolio(cash, [SPOT]), [SPOT], schedule(*rows), **kw)  # type: ignore[arg-type]


PER16 = row("po", on="per_order", amount=16.0)


def test_per_order_charge_is_in_the_funds_check() -> None:
    """Cash 144, rate 0.125, per order 16, buy 128 @ 1: 128 + 16 + 16 = 160, rejected.
    113: 113 + 14.125 + 16 = 143.125, cash 0.875."""
    rig = spot_rig(144.0, row("b", rate=0.125), PER16)
    assert rig.go(1.0, rig.order(Side.BUY, 128)) == []
    assert rig.reasons() == ["insufficient_cash_at_fill"]
    assert rig.pf.cash == pytest.approx(144.0, abs=ABS)
    assert rig.ledger.lines() == ()
    (f,) = rig.go(1.0, rig.order(Side.BUY, 113))
    assert (f.fee, f.charges) == pytest.approx((14.125, 16.0), abs=ABS)
    assert rig.pf.cash == pytest.approx(0.875, abs=ABS)


def test_minimum_is_paid_up_front() -> None:
    """0.0003 min 20 on 10 @ 100 is 20, not 0.3: needs 1020 > 1010."""
    rig = spot_rig(1010.0, row("b", rate=0.0003, min=20.0))
    assert rig.go(100.0, rig.order(Side.BUY, 10)) == []
    assert rig.pf.cash == pytest.approx(1010.0, abs=ABS)
    assert rig.ledger.lines() == ()
    assert rig.go(99.0, rig.order(Side.BUY, 10))  # 990 + 20 = 1010, exactly the cash
    assert rig.pf.cash == pytest.approx(0.0, abs=ABS)


def test_withholding_beyond_cash_rejects_a_spot_sell() -> None:
    """Holding 1 (basis 1), cash 0, flat 30 %, per order 9: 10 - 9 - 0.3 * 9 = -1.7, rejected."""
    tax = per_disposal(surcharge=0.0, withholding_rate=0.0)
    rig = spot_rig(1.0, row("po", on="per_order", amount=9.0), tax=tax)
    rig.hold("A", Side.BUY, 1, 1.0)
    assert rig.go(10.0, rig.order(Side.SELL, 1)) == []
    assert rig.reasons() == ["insufficient_cash_at_fill"]
    assert rig.pf.cash == pytest.approx(0.0, abs=ABS)
    assert rig.pf.position("A").qty == pytest.approx(1.0, abs=ABS)


def test_fee_alone_beyond_proceeds_rejects() -> None:
    """Brokerage 0.9 of 10 = 9, plus 0.9 of that = 8.1: 10 - 17.1 = -7.1."""
    rows = (row("b", rate=0.9), row("gst", on="charges", of=["b"], rate=0.9))
    rig = spot_rig(10.0, *rows)
    rig.hold("A", Side.BUY, 10, 1.0)
    assert rig.go(1.0, rig.order(Side.SELL, 10)) == []
    assert rig.pf.cash == pytest.approx(0.0, abs=ABS)
    assert rig.pf.position("A").qty == pytest.approx(10.0, abs=ABS)


def test_perps_are_refused() -> None:
    with pytest.raises(ExecutionError, match="spot only"):
        Rig(Portfolio(1000.0, [PERP]), [PERP], schedule())
    mixed = MixedPortfolio(1.0, 1.0, [SPOT], [PERP], margin_leverage=1.0)
    with pytest.raises(ExecutionError, match="spot only"):
        Rig(mixed, [SPOT, PERP], schedule())


def test_trading_day_without_charges_is_refused() -> None:
    view = Portfolio(1.0, [SPOT]).view()
    with pytest.raises(ExecutionError, match="trading_day"):
        BrokerSim(
            [SPOT], VenueFees(), FixedBps(0), view, EventLog(), trading_day=lambda ts: ts.date()
        )


def test_rejected_sell_changes_nothing_for_later_orders() -> None:
    """Sell 1 @ 1 cannot pay per order 9; the sell of all 10 behind it still sees 10 held and
    cash 0, and pays 9 out of 10."""
    rig = spot_rig(10.0, row("po", on="per_order", amount=9.0))
    rig.hold("A", Side.BUY, 10, 1.0)
    fills = rig.go(1.0, rig.order(Side.SELL, 1), rig.order(Side.SELL, 10))
    assert [f.order_id for f in fills] == ["o2"]
    assert rig.reasons() == ["insufficient_cash_at_fill"]
    assert [ln.order_id for ln in rig.ledger.lines()] == ["o2"]
    assert rig.pf.cash == pytest.approx(1.0, abs=ABS)


INTRADAY = (row("b", rate=0.01, intraday=False), row("b", rate=0.02, intraday=True))


def test_true_up_is_in_the_buy_funds_check() -> None:
    """Sell 10 @ 100 pays 10 (cash 20 + 990 = 1010). Buying 10 back the same day costs 1000 + 10
    + 10 true-up on each side = 1030: rejected."""
    rig = spot_rig(1020.0, *INTRADAY)
    rig.hold("A", Side.BUY, 10, 100.0)
    rig.go(100.0, rig.order(Side.SELL, 10))
    before = (rig.pf.cash, rig.ledger.lines())
    assert before[0] == pytest.approx(1010.0, abs=ABS)
    assert rig.go(100.0, rig.order(Side.BUY, 10)) == []
    assert rig.pf.cash == pytest.approx(before[0], abs=ABS)
    assert rig.ledger.lines() == before[1]


def test_trading_day_dates_the_fill() -> None:
    """The same buy on the next trading day has no true-up: 1000 + 10 = 1010, exactly the cash."""

    def days(ts: datetime) -> date:
        return date(2025, 3, 3) + timedelta(days=ts.hour - 1)

    rig = spot_rig(1020.0, *INTRADAY, trading_day=days)
    rig.hold("A", Side.BUY, 10, 100.0)
    rig.go(100.0, rig.order(Side.SELL, 10))
    assert rig.go(100.0, rig.order(Side.BUY, 10))
    assert rig.pf.cash == pytest.approx(0.0, abs=ABS)


def test_close_at_end_sell_that_cannot_pay_stays_open() -> None:
    """Sell 1 @ 1 against per order 16 and cash 0."""
    rig = spot_rig(1.0, PER16)
    rig.hold("A", Side.BUY, 1, 1.0)
    rig.go(1.0)
    ts = T0 + timedelta(hours=rig.n)
    assert rig.broker.settle_at_close(ts, [rig.order(Side.SELL, 1)]) == []
    assert rig.pf.position("A").qty == pytest.approx(1.0, abs=ABS)
    assert rig.pf.cash == pytest.approx(0.0, abs=ABS)
    assert [(m.message, m.fields) for m in rig.log.messages()] == [
        ("close_at_end_rejected", (("symbol", "A"),))
    ]


def test_two_sells_of_a_symbol_pay_the_per_security_charge_once() -> None:
    """Cash 1000, holding 10, 1 % and 7 per security sold per day. Sell 5 @ 100: 500 - 5 - 7 =
    488. Sell 5 again: 500 - 5 = 495. Cash 1983, charged 17 in all."""
    rows = (
        row("b", rate=0.01),
        row("ps", on="per_security_sold_per_day", side="sell", amount=7.0),
    )
    rig = spot_rig(2000.0, *rows)
    rig.hold("A", Side.BUY, 10, 100.0)
    (first,) = rig.go(100.0, rig.order(Side.SELL, 5))
    (second,) = rig.go(100.0, rig.order(Side.SELL, 5))
    assert (first.fee, first.charges) == pytest.approx((5.0, 7.0), abs=ABS)
    assert (second.fee, second.charges) == pytest.approx((5.0, 0.0), abs=ABS)
    assert rig.pf.cash == pytest.approx(1983.0, abs=ABS)
    assert sum(ln.amount for ln in rig.ledger.lines()) == pytest.approx(17.0, abs=ABS)


def test_accepted_intraday_adjustment() -> None:
    """Delivery 1 %, intraday 2 %. Cash 2000, sell 10 @ 100: 2000 + 1000 - 10 = 2990. Buy 10
    back: fee 10, and both sides become intraday (10 + 10): 2990 - 1000 - 30 = 1960, charged
    40 = 2 % of each side."""
    rig = spot_rig(3000.0, *INTRADAY)
    rig.hold("A", Side.BUY, 10, 100.0)
    rig.go(100.0, rig.order(Side.SELL, 10))
    (f,) = rig.go(100.0, rig.order(Side.BUY, 10))
    assert (f.fee, f.charges) == pytest.approx((10.0, 20.0), abs=ABS)
    assert rig.pf.cash == pytest.approx(1960.0, abs=ABS)
    assert sum(ln.amount for ln in rig.ledger.lines()) == pytest.approx(40.0, abs=ABS)


def test_buy_check_rounds_like_the_portfolio() -> None:
    """Notional 1e10, fee 0.05, charges 0.05: cash 10000000000.099998 is 1.9e-6 short, which
    `cost > cash + 1e-6` misses at this size. Rejected, not passed on to the portfolio."""
    rows = (row("b", rate=5e-12), row("po", on="per_order", amount=0.05))
    rig = spot_rig(10000000000.099998, *rows)
    assert rig.go(100.0, rig.order(Side.BUY, 1e8)) == []
    assert rig.reasons() == ["insufficient_cash_at_fill"]
    assert rig.pf.cash == pytest.approx(10000000000.099998, abs=ABS)


def test_fee_only_sale_above_its_proceeds_still_settles() -> None:
    """No ledger, taker fee 200%: buy 1 at 1 costs 1 + 2 = 3, so cash 3 -> 0. Selling it at 1
    brings in 1 and costs 2, so cash 0 -> -1: runs without charges settle it as they always did."""
    pf = Portfolio(3.0, [SPOT])
    broker = BrokerSim([SPOT], VenueFees(taker=2.0), FixedBps(0.0), pf.view(), EventLog())
    broker.process(Step(T0, {}, []))
    for n, side, cash in ((1, Side.BUY, 0.0), (2, Side.SELL, -1.0)):
        broker.submit([Order(f"o{n}", "A", side, 1.0, OrderType.MARKET)])
        ts = T0 + timedelta(hours=n)
        fills = broker.process(Step(ts, {"A": Bar("A", ts, 1.0, 1.0, 1.0, 1.0, 1e6, 1e6)}, []))
        assert [(f.fee, f.charges) for f in fills] == [
            (pytest.approx(2.0, abs=ABS), pytest.approx(0.0, abs=ABS))
        ]
        pf.apply_fill(fills[0])
        assert pf.cash == pytest.approx(cash, abs=ABS)
    assert pf.position("A").qty == pytest.approx(0.0, abs=ABS)


def test_sell_check_rounds_like_the_portfolio() -> None:
    """Cash 1.5 + 2**-20, sale of 1e10 charged 10000000001.500002: cash + (notional - paid) is
    -9.5e-7, inside the tolerance, but the portfolio's (cash + notional) - paid is -1.9e-6."""
    cash = 1.5 + 2**-20
    rig = spot_rig(1e8 + cash, row("po", on="per_order", amount=10000000001.500002))
    rig.hold("A", Side.BUY, 1e8, 1.0)
    assert rig.go(100.0, rig.order(Side.SELL, 1e8)) == []
    assert rig.reasons() == ["insufficient_cash_at_fill"]
    assert rig.pf.cash == pytest.approx(cash, abs=ABS)


# --- properties ------------------------------------------------------------------------------

_rate = st.floats(0.0, 0.05) | st.floats(0.0, 0.4)
_flat = st.floats(0.0, 40.0)
SYMBOLS = ("A", "B")
P0 = datetime(2025, 3, 31, tzinfo=UTC)  # the steps cross a tax-year end


@st.composite
def schedules(draw: st.DrawFn) -> ChargeSchedule:
    """Delivery and intraday rates are independent, so true-ups (charges) can be negative."""
    rows = [row("b", rate=draw(_rate), intraday=False), row("b", rate=draw(_rate), intraday=True)]
    if draw(st.booleans()):
        rows.append(row("m", rate=draw(_rate), min=draw(_flat)))
    if draw(st.booleans()):
        rows.append(row("po", on="per_order", amount=draw(_flat)))
    if draw(st.booleans()):
        rows.append(row("ps", on="per_security_sold_per_day", side="sell", amount=draw(_flat)))
    if draw(st.booleans()):
        rows.append(row("gst", on="charges", of=["b"], rate=draw(st.floats(0.0, 0.5))))
    return schedule(*rows)


_move = st.floats(-0.3, 0.3)
_order = st.tuples(
    st.sampled_from(SYMBOLS),
    st.sampled_from([Side.BUY, Side.SELL]),
    st.sampled_from(["any", "all_cash", "held"]),
    st.integers(1, 12),
    st.sampled_from([OrderType.MARKET, OrderType.MARKET, OrderType.LIMIT, OrderType.STOP]),
    st.floats(0.9, 1.1),  # limit/stop price over the last close
)
_steps = st.lists(
    st.tuples(st.lists(_order, max_size=6), _move, _move, st.floats(0.0, 0.15)),
    min_size=1,
    max_size=8,
)


@settings(max_examples=150, deadline=None)
@given(
    sch=schedules(),
    tax_name=st.sampled_from([None, "per_disposal", "yearly_net"]),
    cash=st.floats(1.0, 60.0) | st.floats(50.0, 2000.0),
    steps=_steps,
)
def test_charges_never_take_cash_below_zero(
    sch: ChargeSchedule,
    tax_name: str | None,
    cash: float,
    steps: list[tuple[list[tuple[str, Side, str, int, OrderType, float]], float, float, float]],
) -> None:
    insts = [inst(s) for s in SYMBOLS]
    by_sym = {i.symbol: i for i in insts}
    pf = Portfolio(cash, insts)
    tax = {
        None: None,
        "per_disposal": per_disposal(withholding_rate=0.2),
        "yearly_net": yearly_net(),
    }[tax_name]
    lots = None if tax is None else FifoLotBook()
    taxing = None if tax is None or lots is None else loop._Taxing(tax, lots, by_sym)  # pyright: ignore[reportPrivateUsage]
    log = EventLog()
    ledger = ChargeLedger(ChargeModel(sch))
    broker = BrokerSim(
        insts, VenueFees(), FixedBps(20), pf.view(), log, tax=tax, lots=lots, charges=ledger
    )
    px: dict[str, float] = dict.fromkeys(SYMBOLS, 10.0)
    fills: list[Fill] = []

    def apply(new: list[Fill]) -> None:
        for f in new:  # the engine's path: apply_fill, then every tax event
            loop._apply([f], pf, log, taxing)  # pyright: ignore[reportPrivateUsage]
            assert pf.cash >= -1e-6
            fills.append(f)

    broker.process(Step(P0, {}, []))
    ts, n = P0, 0
    pf.mark(ts, px)
    for t, (orders, move_a, move_b, spread) in enumerate(steps, 1):
        ts = P0 + timedelta(hours=4 * t)
        bars: dict[str, Bar] = {}
        for sym, move in zip(SYMBOLS, (move_a, move_b), strict=True):
            o = px[sym]
            c = max(o * (1 + move), 0.05)
            bars[sym] = Bar(
                sym, ts, o, max(o, c) * (1 + spread), min(o, c) * (1 - spread), c, 1e9, 1e12
            )
            px[sym] = c
        if taxing is not None:
            events = taxing.model.on_period_end(ts)
            loop._apply_tax(events, pf, log, taxing)  # pyright: ignore[reportPrivateUsage]
        apply(broker.process(Step(ts, bars, [])))
        pf.mark(ts, px)
        paid = sum(f.fee + f.charges for f in fills)
        assert pf.snapshot().fees_paid == pytest.approx(paid, abs=1e-6)
        new: list[Order] = []
        for sym, side, size, qty, kind, rel in orders:
            n += 1
            held = pf.position(sym).qty
            q = {"any": qty, "all_cash": pf.cash // px[sym], "held": held}[size]
            price = px[sym] * rel
            limit = price if kind == OrderType.LIMIT else None
            stop = price if kind == OrderType.STOP else None
            new.append(Order(f"o{n}", sym, side, max(1.0, float(q)), kind, limit, stop))
        broker.submit(new)
    broker.cancel_all("end_of_data")
    closes = loop._market_sells(pf, "close", ts, "close_at_end", by_sym)  # pyright: ignore[reportPrivateUsage]
    apply(broker.settle_at_close(ts, closes))
    _assert_ledger_matches_stateless(ledger, fills, sch)


def _assert_ledger_matches_stateless(
    ledger: ChargeLedger, fills: list[Fill], sch: ChargeSchedule
) -> None:
    model = ChargeModel(sch)
    ctxs = [
        FillContext(f.order_id, f.symbol, SPOT.kind, f.side, f.qty, f.price, f.ts, f.ts.date())
        for f in fills
    ]
    want = [ln for c in ctxs for ln in [*model.on_fill(c), *model.on_order_done(c.order_id, [c])]]
    for day in {c.day for c in ctxs}:
        want += model.on_day_end(day, [c for c in ctxs if c.day == day])
    totals: list[dict[tuple[str, str, date], float]] = [{}, {}]
    for lines, out in zip((ledger.lines(), want), totals, strict=True):
        for ln in lines:
            key = (ln.name, ln.symbol, ln.day)
            out[key] = out.get(key, 0.0) + ln.amount
    got, exp = totals
    for k in got.keys() | exp.keys():
        assert got.get(k, 0.0) == pytest.approx(exp.get(k, 0.0), abs=1e-6)
    assert sum(got.values()) == pytest.approx(sum(f.fee + f.charges for f in fills), abs=1e-6)
