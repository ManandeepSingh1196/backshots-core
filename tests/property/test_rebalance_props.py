from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st

from bt.core.margin import close_credit
from bt.core.types import (
    Book,
    FundingEvent,
    Instrument,
    InstrumentKind,
    Order,
    OrderStatus,
    PositionView,
    Side,
)
from bt.engine.rebalance import weights_to_orders
from bt.execution.rules import CASH_ABS_TOL, QTY_REL_TOL, round_qty_down, validate_order
from bt.strategy.context import HistoryView, OpenInterestView

TS = datetime(2024, 1, 2, tzinfo=UTC)
SYMS = ("A", "B", "C")
STEP = 0.001
RATE = 0.001


def _inst(sym: str) -> Instrument:
    return Instrument(
        sym, sym, InstrumentKind.SPOT, sym, "USDT", 0.002, STEP, 5.0, 0.01, RATE, RATE, 1.0, 0.0
    )


INSTS = {s: _inst(s) for s in SYMS}


@dataclass
class _Hist:
    close: np.ndarray


class Ctx:
    buy_buffer = 0.0

    def __init__(self, cash: float, held: Mapping[str, float], refs: Mapping[str, float]) -> None:
        self.cash = cash
        self.held = held
        self.refs = refs
        self.now = TS
        self.equity = cash + sum(held[s] * refs[s] for s in SYMS)

    def history(self, symbol: str, n: int) -> HistoryView:
        return _Hist(np.array([self.refs[symbol]]))  # pyright: ignore[reportReturnType]

    def book_cash(self, book: Book) -> float:
        return self.cash

    def funding_history(self, symbol: str, n: int) -> Sequence[FundingEvent]:
        return ()

    def open_interest(self, symbol: str, n: int) -> OpenInterestView:
        raise NotImplementedError

    def is_signal(self, symbol: str) -> bool:
        return False

    def sale_credit(self, symbol: str, qty: float) -> float:
        return 0.0

    def position(self, symbol: str) -> PositionView:
        return PositionView(symbol, self.held[symbol], 0.0, 0.0, 0.0)

    def instrument(self, symbol: str) -> Instrument:
        return INSTS[symbol]

    def symbols(self) -> Sequence[str]:
        return SYMS

    def log(self, msg: str, **fields: object) -> None:
        pass


class View:
    def __init__(self, cash: float, held: Mapping[str, float]) -> None:
        self.cash = cash
        self.available_cash = cash
        self.equity = cash
        self.margin_leverage = 1.0
        self.ts = None
        self._held = held

    def position(self, symbol: str) -> PositionView:
        return PositionView(symbol, self._held[symbol], 0.0, 0.0, 0.0)

    def positions(self) -> Mapping[str, PositionView]:
        return {s: self.position(s) for s in SYMS}


@st.composite
def scenarios(draw: st.DrawFn):
    refs = {s: draw(st.floats(1.0, 500.0)) for s in SYMS}
    held = {s: draw(st.integers(0, 20_000)) * STEP for s in SYMS}
    weights = {s: draw(st.floats(0.0, 1.5)) for s in SYMS if draw(st.booleans())}
    cash = draw(st.floats(0.0, 5000.0))
    band = draw(st.sampled_from([0.0, 0.02, 0.1]))
    cap = draw(st.sampled_from([0.5, 1.0, 2.0]))
    buf = draw(st.sampled_from([0.0, 0.006]))
    return refs, held, weights, cash, band, cap, buf


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(scenarios())
def test_rebalance_properties(
    sc: tuple[dict[str, float], dict[str, float], dict[str, float], float, float, float, float],
) -> None:
    refs, held, weights, cash, band, cap, buf = sc
    ctx = Ctx(cash, held, refs)
    orders, skipped = weights_to_orders(weights, ctx, band, cap, cash_buffer=buf)

    sides = [o.side for o in orders]
    assert sides == sorted(sides, key=lambda x: x != Side.SELL)
    for side in (Side.SELL, Side.BUY):
        syms = [o.symbol for o in orders if o.side == side]
        assert syms == sorted(syms)
    assert len({o.symbol for o in orders}) == len(orders)
    assert all(s.qty >= 0 for s in skipped)

    proceeds = 0.0
    buy_cost = 0.0
    after = dict(held)
    for o in orders:
        ref = refs[o.symbol]
        assert o.qty >= 0.002 * (1 - QTY_REL_TOL)
        assert o.qty * ref >= 5.0 * (1 - QTY_REL_TOL)
        if o.side == Side.SELL:
            assert o.qty <= held[o.symbol] + 1e-12
            if o.qty != held[o.symbol]:
                assert round_qty_down(o.qty, INSTS[o.symbol]) == o.qty
            proceeds += o.qty * ref * (1 - RATE) * (1 - buf)
            after[o.symbol] -= o.qty
        else:
            assert round_qty_down(o.qty, INSTS[o.symbol]) == o.qty
            buy_cost += o.qty * ref * (1 + RATE) * (1 + buf)
            after[o.symbol] += o.qty
    assert buy_cost <= cash + proceeds + CASH_ABS_TOL

    view = View(cash + proceeds, held)
    for o in orders:
        ack = validate_order(o, INSTS[o.symbol], refs[o.symbol], view)
        assert ack.status == OrderStatus.NEW, (o, ack)

    before = sum(held[s] * refs[s] for s in SYMS)
    gross_after = sum(after[s] * refs[s] for s in SYMS)
    # With cap >= 1 the bound is exact. With cap < 1, positions the band or
    # the min-notional filter leave alone can sit on top of the capped targets: at most one
    # such position per symbol except the one holding the target, each worth less than
    # max(band * equity, m), m = the largest minimum order value plus one qty step.
    bound = max(cap * ctx.equity, before)
    if cap < 1:
        m = max(max(5.0, 0.002 * refs[s]) + STEP * refs[s] for s in SYMS)
        bound = max(cap * ctx.equity + (len(SYMS) - 1) * max(band * ctx.equity, m), before)
    assert gross_after <= bound * (1 + 1e-9)


def test_order_type_is_plain() -> None:
    ctx = Ctx(1000.0, dict.fromkeys(SYMS, 0.0), dict.fromkeys(SYMS, 100.0))
    orders, _ = weights_to_orders({"A": 0.5}, ctx, 0.02, 2.0)
    assert all(isinstance(o, Order) for o in orders)


# ---- perps ----

PSTEP = 0.01
PRATE = 0.0005


def _pinst(sym: str) -> Instrument:
    return Instrument(
        sym,
        sym,
        InstrumentKind.PERP,
        sym,
        "USDT",
        0.01,
        PSTEP,
        5.0,
        0.01,
        PRATE,
        PRATE,
        20.0,
        0.025,
    )


PINSTS = {s: _pinst(s) for s in SYMS}


class PCtx:
    buy_buffer = 0.0

    def __init__(
        self,
        cash: float,
        held: Mapping[str, float],
        entry: Mapping[str, float],
        lev: float,
        refs: Mapping[str, float],
    ) -> None:
        self.cash = cash
        self.held = held
        self.entry = entry
        self.lev = lev
        self.refs = refs
        self.now = TS
        self.posted = {s: abs(held[s]) * entry[s] / lev for s in SYMS}
        self.equity = cash + sum(held[s] * (refs[s] - entry[s]) for s in SYMS)

    def history(self, symbol: str, n: int) -> HistoryView:
        return _Hist(np.array([self.refs[symbol]]))  # pyright: ignore[reportReturnType]

    def book_cash(self, book: Book) -> float:
        return self.cash

    def funding_history(self, symbol: str, n: int) -> Sequence[FundingEvent]:
        return ()

    def open_interest(self, symbol: str, n: int) -> OpenInterestView:
        raise NotImplementedError

    def is_signal(self, symbol: str) -> bool:
        return False

    def sale_credit(self, symbol: str, qty: float) -> float:
        return 0.0

    def position(self, symbol: str) -> PositionView:
        return PositionView(
            symbol, self.held[symbol], self.entry[symbol], 0.0, 0.0, self.posted[symbol]
        )

    def instrument(self, symbol: str) -> Instrument:
        return PINSTS[symbol]

    def symbols(self) -> Sequence[str]:
        return SYMS

    def log(self, msg: str, **fields: object) -> None:
        pass


@st.composite
def perp_scenarios(draw: st.DrawFn):
    refs = {s: draw(st.floats(1.0, 500.0)) for s in SYMS}
    entry = {s: refs[s] * draw(st.floats(0.8, 1.25)) for s in SYMS}
    held = {s: draw(st.integers(-3000, 3000)) * PSTEP for s in SYMS}
    weights = {s: draw(st.floats(-1.5, 1.5)) for s in SYMS if draw(st.booleans())}
    cash = draw(st.floats(0.0, 5000.0))
    band = draw(st.sampled_from([0.0, 0.02, 0.1]))
    cap = draw(st.sampled_from([0.5, 1.0, 2.0]))
    buf = draw(st.sampled_from([0.0, 0.006]))
    lev = draw(st.sampled_from([1.0, 2.0]))
    return refs, entry, held, weights, cash, band, cap, buf, lev


@settings(max_examples=400, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(perp_scenarios())
def test_perp_rebalance_properties(
    sc: tuple[
        dict[str, float],
        dict[str, float],
        dict[str, float],
        dict[str, float],
        float,
        float,
        float,
        float,
        float,
    ],
) -> None:
    refs, entry, held, weights, cash, band, cap, buf, lev = sc
    ctx = PCtx(cash, held, entry, lev, refs)
    orders, skipped = weights_to_orders(
        weights, ctx, band, cap, cash_buffer=buf, margin_leverage=lev
    )
    shuffled = dict(reversed(list(weights.items())))
    again = weights_to_orders(shuffled, ctx, band, cap, cash_buffer=buf, margin_leverage=lev)
    assert again == (orders, skipped)
    if ctx.equity <= 0:
        event("equity<=0")
        assert (orders, skipped) == ([], [])
        return

    exits = [o for o in orders if o.reduce_only]
    non_exit = [o for o in orders if not o.reduce_only]
    grew = [
        o for o in non_exit if held[o.symbol] == 0 or (o.side == Side.BUY) == (held[o.symbol] > 0)
    ]
    event(f"exits={min(len(exits), 2)}")
    event(f"grows={min(len(grew), 2)}")
    event(f"skips={min(len(skipped), 2)}")
    assert len({o.symbol for o in orders}) == len(orders)
    assert all(o.tag == "rebalance" for o in orders)

    after = dict(held)
    for o in orders:
        sign = 1.0 if o.side == Side.BUY else -1.0
        h = held[o.symbol]
        if o.reduce_only or o not in grew:
            # closing orders never cross zero
            assert h != 0
            assert sign * h < 0
            assert o.qty <= abs(h) * (1 + 1e-12)
            if o.reduce_only:
                assert o.qty == abs(h)
        after[o.symbol] += sign * o.qty
        assert o.qty >= 0.01 * (1 - QTY_REL_TOL)
        if not o.reduce_only:
            assert o.qty * refs[o.symbol] >= 5.0 * (1 - QTY_REL_TOL)

    before = sum(abs(held[s]) * refs[s] for s in SYMS)
    gross_after = sum(abs(after[s]) * refs[s] for s in SYMS)
    assert gross_after <= max(cap * ctx.equity, before) * (1 + 1e-9) + 1e-9

    free = cash - sum(ctx.posted.values())
    credit = 0.0
    for o in non_exit + exits:
        if o in grew:
            continue
        h = held[o.symbol]
        credit += close_credit(h, entry[o.symbol], ctx.posted[o.symbol], o.qty, refs[o.symbol],
                               PRATE, buf)  # fmt: skip
    used = sum(o.qty * refs[o.symbol] * (1 / lev + PRATE) * (1 + buf) for o in grew)
    assert used <= max(0.0, free + credit) + 1e-6 * (1 + used)
