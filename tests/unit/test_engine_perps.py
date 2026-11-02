"""run_engine on perps against hand-computed numbers (T048).

Perp P: step 0.001, mmr 0.025, leverage 2, maker 0.0002, taker 0.0005, slippage 10 bps,
buy_buffer 0.001, no kill switch, initial cash 1000. Bars are (open, high, low, close).
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta

import pytest

import bt.engine.loop as bt_loop
from bt.core.errors import EngineError
from bt.core.events import EventLog, LiquidationRecord
from bt.core.margin import liquidation_price
from bt.core.types import (
    Bar,
    Fill,
    FundingEvent,
    Instrument,
    InstrumentKind,
    Order,
    OrderStatus,
    OrderType,
    Side,
)
from bt.engine.loop import EngineConfig, EngineResult, run_engine
from bt.execution.broker_sim import BrokerSim
from bt.execution.fees import VenueFees
from bt.execution.slippage import FixedBps
from bt.portfolio.portfolio import Portfolio
from bt.strategy.base import Intent, NoAction, Orders, TargetWeights
from bt.strategy.context import Context
from tests.support.memory_feed import MemoryFeed
from tests.support.scripted import ScriptedStrategy

T0 = datetime(2024, 1, 1, tzinfo=UTC)
TOL = 1e-6
CFG = EngineConfig(max_drawdown_kill=None, buy_buffer=0.001)
HookFn = Callable[[Context], Intent | None]


def d(i: int, hours: int = 0) -> datetime:
    """Day i, 1-based (d(1) is 2024-01-01), plus `hours`."""
    return T0 + timedelta(days=i - 1, hours=hours)


def perp(name: str = "P") -> Instrument:
    return Instrument(
        name + "USDT",
        name + "USDT",
        InstrumentKind.PERP,
        name,
        "USDT",
        0.0,
        0.001,
        0.0,
        0.01,
        0.0002,
        0.0005,
        20.0,
        0.025,
    )


P = perp("P")
Q = perp("Q")
PS, QS = P.symbol, Q.symbol


def bar(sym: str, i: int, o: float, h: float, lo: float, c: float) -> Bar:
    return Bar(sym, d(i), o, h, lo, c, 1.0, 1.0)


def flat(sym: str, i: int, p: float = 100.0) -> Bar:
    return bar(sym, i, p, p, p, p)


def fe(sym: str, ts: datetime, rate: float) -> FundingEvent:
    return FundingEvent(sym, ts, rate)


class Hooked(ScriptedStrategy):
    def __init__(self, insts: Sequence[Instrument], hook: HookFn | None) -> None:
        super().__init__(ScriptedStrategy.Params(), insts, {})
        self.hook = hook

    def on_bar(self, ctx: Context) -> Intent:
        out = self.hook(ctx) if self.hook is not None else None
        return NoAction() if out is None else out


@dataclass
class Run:
    result: EngineResult
    strategy: Hooked
    log: EventLog


def weights(targets: Mapping[datetime, Mapping[str, float]]) -> HookFn:
    return lambda ctx: TargetWeights(dict(targets[ctx.now])) if ctx.now in targets else None


def run(
    bars: Sequence[Bar],
    hook: HookFn | None = None,
    *,
    insts: Sequence[Instrument] = (P,),
    funding: Sequence[FundingEvent] = (),
    config: EngineConfig = CFG,
) -> Run:
    log = EventLog()
    pf = Portfolio(1000.0, insts, margin_leverage=2.0)
    broker = BrokerSim(insts, VenueFees(), FixedBps(10), pf.view(), log)
    feed = MemoryFeed(insts, bars, funding)
    strat = Hooked(insts, hook)
    return Run(run_engine(strat, feed, broker, pf, log, config), strat, log)


def equities(r: Run) -> list[float]:
    return [e.equity for e in r.result.equity]


def statuses(r: Run, oid: str) -> list[tuple[datetime, OrderStatus, str]]:
    return [(x.ts, x.status, x.reason) for x in r.result.orders if x.order.id == oid]


def the_liquidation(r: Run) -> LiquidationRecord:
    (rec,) = r.result.liquidations
    return rec


LONG = weights({d(1): {PS: 1.0}})
SHORT = weights({d(1): {PS: -1.0}})
CALM = [flat(PS, 1), flat(PS, 2)]


def crash_bars(low: float, close: float = 60.0) -> list[Bar]:
    return [
        bar(PS, 1, 100, 101, 99, 100),
        bar(PS, 2, 100, 101, 99, 100),
        bar(PS, 3, 100, 100.5, low, close),
        bar(PS, 4, 60, 62, 58, 61),
    ]


def spike_bars(high: float) -> list[Bar]:
    return [
        bar(PS, 1, 100, 101, 99, 100),
        bar(PS, 2, 100, 101, 99, 100),
        bar(PS, 3, 100, high, 99, 140),
        bar(PS, 4, 140, 141, 139, 140),
    ]


# -- order of events -------------------------------------------------------------------------


def test_funding_before_fills() -> None:
    bars = [flat(PS, i) for i in range(1, 5)]
    # rate .01 at d2 00:00: the position is flat then; the d4 00:00 event is paid by the
    # position held before d4's closing fill.
    events = [fe(PS, d(2), 0.01), fe(PS, d(4), 0.01)]
    r = run(bars, weights({d(1): {PS: 1.0}, d(3): {}}), funding=events)
    (rec,) = r.result.funding
    assert rec.ts == d(4)
    assert rec.applied_ts == d(4)
    assert rec.qty == pytest.approx(10.0, abs=TOL)
    assert rec.mark == pytest.approx(100.0, abs=TOL)
    assert rec.amount == pytest.approx(-10.0, abs=TOL)
    buy, sell = r.result.fills
    assert (buy.ts, sell.ts) == (d(2), d(4))


def test_position_held_across_events() -> None:
    bars = [flat(PS, 1), flat(PS, 2, 100), bar(PS, 3, 100, 100, 100, 100)]
    bars[1] = bar(PS, 2, 100, 106, 100, 105)
    events = [fe(PS, d(2, 8), 0.001), fe(PS, d(2, 16), 0.001), fe(PS, d(3), 0.001)]
    r = run(bars, LONG, funding=events)
    assert [f.ts for f in r.result.funding] == [d(2, 8), d(2, 16), d(3)]
    assert all(f.applied_ts == d(3) for f in r.result.funding)
    for f in r.result.funding:
        assert f.qty == pytest.approx(10.0, abs=TOL)
        assert f.mark == pytest.approx(105.0, abs=TOL)
        assert f.amount == pytest.approx(-1.05, abs=TOL)


def test_funding_not_in_its_own_bars_snapshot() -> None:
    bars = [flat(PS, i) for i in range(1, 4)]
    seen: dict[datetime, float] = {}

    def hook(ctx: Context) -> Intent | None:
        seen[ctx.now] = ctx.equity
        return LONG(ctx)

    with_f = run(bars, hook, funding=[fe(PS, d(2, 8), 0.001)])
    seen_with = dict(seen)
    without = run(bars, hook)
    e_with, e_without = equities(with_f), equities(without)
    assert e_with[1] == pytest.approx(e_without[1], abs=TOL)
    assert seen_with[d(2)] == pytest.approx(e_with[1], abs=TOL)
    assert e_with[2] - e_without[2] == pytest.approx(-1.0, abs=TOL)


# -- liquidation -----------------------------------------------------------------------------


def test_long_range_liquidation_triggered_by_funding() -> None:
    r = run(crash_bars(51.4), LONG, funding=[fe(PS, d(2, 8), 0.001)])
    buy = r.result.fills[0]
    assert (buy.ts, buy.qty) == (d(2), pytest.approx(10.0, abs=TOL))
    assert buy.price == pytest.approx(100.1, abs=TOL)
    assert buy.fee == pytest.approx(0.5005, abs=TOL)
    (fund,) = r.result.funding
    assert fund.amount == pytest.approx(-1.0, abs=TOL)
    assert fund.mark == pytest.approx(100.0, abs=TOL)
    liq = the_liquidation(r)
    assert liq.phase == "range"
    assert liq.ts == d(3)
    assert liq.liquidation_price == pytest.approx(51.43589744, abs=1e-8)
    assert liq.trigger_price == pytest.approx(51.4, abs=TOL)
    assert liq.fill_price == pytest.approx(50.15, abs=TOL)
    assert liq.margin_lost == pytest.approx(499.5, abs=TOL)
    assert r.result.liquidated
    assert equities(r) == pytest.approx([1000, 998.4995, 498.9995, 498.9995], abs=TOL)
    assert r.result.messages[-1].message == "liquidation"
    assert dict(r.result.messages[-1].fields) == {
        "fill_price": pytest.approx(50.15, abs=TOL),
        "liquidation_price": pytest.approx(51.43589744, abs=1e-8),
        "margin_lost": pytest.approx(499.5, abs=TOL),
        "qty": pytest.approx(10.0, abs=TOL),
        "symbol": PS,
        "trigger_price": pytest.approx(51.4, abs=TOL),
    }
    keys = [k for k, _ in r.result.messages[-1].fields]
    assert keys == sorted(keys)


def test_without_funding_the_same_low_does_not_liquidate() -> None:
    r = run(crash_bars(51.4), LONG)
    assert not r.result.liquidated
    assert r.result.liquidations == ()
    # d1's liquidation price with margin 500.5: (100.1 - 50.05) / .975
    assert pytest.approx(51.33333333, abs=1e-8) == (100.1 - 500.5 / 10) / 0.975


def test_run_continues_after_liquidation() -> None:
    calls: list[tuple[datetime, float]] = []

    def hook(ctx: Context) -> Intent | None:
        calls.append((ctx.now, ctx.position(PS).qty))
        return LONG(ctx)

    run(crash_bars(51.4), hook, funding=[fe(PS, d(2, 8), 0.001)])
    assert [c[0] for c in calls] == [d(1), d(2), d(3), d(4)]
    assert dict(calls)[d(3)] == 0.0


def test_short_range_liquidation() -> None:
    r = run(spike_bars(146.2), SHORT)
    sell = r.result.fills[0]
    assert sell.qty == pytest.approx(10.0, abs=TOL)
    assert sell.price == pytest.approx(99.9, abs=TOL)
    assert sell.fee == pytest.approx(0.4995, abs=TOL)
    liq = the_liquidation(r)
    assert liq.qty == pytest.approx(-10.0, abs=TOL)
    assert liq.phase == "range"
    assert liq.liquidation_price == pytest.approx(146.19512195, abs=1e-8)
    assert liq.trigger_price == pytest.approx(146.2, abs=TOL)
    assert liq.fill_price == pytest.approx(149.85, abs=TOL)
    assert liq.margin_lost == pytest.approx(499.5, abs=TOL)
    assert equities(r)[2] == pytest.approx(500.0005, abs=TOL)


def test_short_high_below_liquidation_price_does_not_liquidate() -> None:
    r = run(spike_bars(146.19), SHORT)
    assert not r.result.liquidated


def test_exact_boundary_liquidates() -> None:
    posted = 10 * 99.9 / 2
    liq = liquidation_price(-10.0, 99.9, posted, 0.025)
    r = run(spike_bars(liq), SHORT)
    assert the_liquidation(r).trigger_price == liq
    r2 = run(spike_bars(liq - 1e-9), SHORT)
    assert not r2.result.liquidated


def open_pass_bars() -> list[Bar]:
    return [
        bar(PS, 1, 100, 101, 99, 100),
        bar(PS, 2, 100, 101, 99, 100),
        bar(PS, 3, 100, 100, 52, 52),
        bar(PS, 4, 50, 53, 49, 52),
    ]


def test_open_pass_liquidates_before_queued_exit() -> None:
    r = run(open_pass_bars(), weights({d(1): {PS: 1.0}, d(3): {}}))
    liq = the_liquidation(r)
    assert liq.phase == "open"
    assert liq.ts == d(4)
    assert liq.trigger_price == pytest.approx(50.0, abs=TOL)
    assert liq.fill_price == pytest.approx(50.05, abs=TOL)
    assert liq.margin_lost == pytest.approx(500.5, abs=TOL)
    assert equities(r) == pytest.approx([1000, 998.4995, 518.4995, 498.9995], abs=TOL)
    assert len(r.result.fills) == 1  # only the entry: the exit never filled
    exit_id = "bt-rb-PUSDT-202401030000"
    assert statuses(r, exit_id) == [
        (d(3), OrderStatus.NEW, ""),
        (d(4), OrderStatus.CANCELED, "liquidation"),
    ]


def test_open_liquidation_is_not_tested_again_on_the_range() -> None:
    r = run(open_pass_bars(), weights({d(1): {PS: 1.0}, d(3): {}}))
    assert [x.phase for x in r.result.liquidations] == ["open"]


def test_position_opened_at_this_open_is_tested_on_this_range() -> None:
    bars = [flat(PS, 1), flat(PS, 2), bar(PS, 3, 100, 100, 51, 60), flat(PS, 4, 60)]
    qty_seen: dict[datetime, float] = {}

    def hook(ctx: Context) -> Intent | None:
        qty_seen[ctx.now] = ctx.position(PS).qty
        return weights({d(2): {PS: 1.0}})(ctx)

    r = run(bars, hook)
    liq = the_liquidation(r)
    assert (liq.ts, liq.phase) == (d(3), "range")
    assert qty_seen[d(3)] == 0.0
    assert [s.ts for s in r.strategy.fills_seen] == [d(3)]  # on_fill fires for the entry


def test_position_closed_at_open_is_not_tested_on_the_range() -> None:
    bars = [flat(PS, 1), flat(PS, 2), bar(PS, 3, 100, 100, 40, 50), flat(PS, 4, 50)]
    r = run(bars, weights({d(1): {PS: 1.0}, d(2): {}}))
    assert not r.result.liquidated
    exit_fill = r.result.fills[1]
    assert exit_fill.ts == d(3)
    assert exit_fill.price == pytest.approx(99.9, abs=TOL)


def test_missing_bar_is_not_tested_then_tested_next_bar() -> None:
    bars = [flat(PS, 1), flat(PS, 2), flat(QS, 3), bar(PS, 4, 100, 100, 40, 50), flat(QS, 4)]
    bars += [flat(QS, 1), flat(QS, 2)]
    r = run(bars, weights({d(1): {PS: 1.0}}), insts=(P, Q))
    liq = the_liquidation(r)
    assert (liq.ts, liq.phase) == (d(4), "range")


def test_liquidation_is_isolated_to_its_symbol() -> None:
    bars = [flat(PS, 1), flat(QS, 1), flat(PS, 2), flat(QS, 2)]
    bars += [bar(PS, 3, 100, 100, 40, 50)]  # Q has no d3 bar: its order stays open
    bars += [flat(PS, 4, 50), flat(QS, 4)]
    q_order = Order("q2", QS, Side.BUY, 1.0, OrderType.MARKET)

    def hook(ctx: Context) -> Intent | None:
        if ctx.now == d(1):
            return TargetWeights({PS: 0.5, QS: 0.5})
        if ctx.now == d(2):
            return Orders([q_order])
        return None

    r = run(bars, hook, insts=(P, Q), funding=[fe(QS, d(3), 0.001)])
    assert [x.symbol for x in r.result.liquidations] == [PS]
    assert statuses(r, "q2")[-1] == (d(4), OrderStatus.FILLED, "")
    q_fills = [f for f in r.result.fills if f.symbol == QS]
    assert q_fills[1].price == pytest.approx(100.1, abs=TOL)
    (q_fund,) = [f for f in r.result.funding if f.symbol == QS]
    assert q_fund.qty == pytest.approx(5.0, abs=TOL)
    assert q_fund.amount == pytest.approx(-0.5, abs=TOL)
    assert [(f.ts, f.qty) for f in q_fills[:2]] == [
        (d(2), pytest.approx(5.0, abs=TOL)),
        (d(4), 1.0),
    ]


# -- end of data -----------------------------------------------------------------------------

END_EVENTS = [
    fe(PS, d(5, 8), 0.001),
    fe(PS, d(5, 16), 0.001),
    fe(PS, d(6), 0.001),
    fe(PS, d(6, 8), 0.001),
]


def test_trailing_funding_applies_before_close_out() -> None:
    bars = [flat(PS, i) for i in range(1, 6)]
    r = run(bars, LONG, funding=END_EVENTS)
    assert [f.ts for f in r.result.funding] == [d(5, 8), d(5, 16), d(6)]
    assert all(f.applied_ts == d(5) for f in r.result.funding)
    assert all(f.amount == pytest.approx(-1.0, abs=TOL) for f in r.result.funding)
    close = r.result.fills[-1]
    assert close.ts == d(5)
    assert close.price == pytest.approx(99.9, abs=TOL)
    # 1000 - .5005 - 2.0 - .4995 - 3.0
    assert equities(r)[-1] == pytest.approx(994.0, abs=TOL)


def test_trailing_funding_without_close_at_end() -> None:
    bars = [flat(PS, i) for i in range(1, 6)]
    r = run(bars, LONG, funding=END_EVENTS, config=replace(CFG, close_at_end=False))
    assert len(r.result.funding) == 3
    assert equities(r)[-1] == pytest.approx(995.4995, abs=TOL)
    (pos,) = r.result.final_positions
    assert pos.qty == pytest.approx(10.0, abs=TOL)


def test_trailing_funding_on_flat_book_gives_no_records() -> None:
    bars = [flat(PS, i) for i in range(1, 4)]
    r = run(bars, None, funding=[fe(PS, d(3, 8), 0.01)])
    assert r.result.funding == ()
    assert equities(r)[-1] == pytest.approx(1000.0, abs=TOL)


def test_short_close_out_is_a_reduce_only_buy() -> None:
    bars = [flat(PS, i) for i in range(1, 4)]
    r = run(bars, SHORT)
    close = r.result.fills[-1]
    assert close.side == Side.BUY
    assert close.qty == pytest.approx(10.0, abs=TOL)
    assert close.price == pytest.approx(100.1, abs=TOL)
    rec = next(x for x in r.result.orders if x.order.id.startswith("bt-close"))
    assert rec.order.reduce_only
    assert rec.order.side == Side.BUY


def test_kill_switch_on_a_short_sends_a_buy_filled_next_open() -> None:
    bars = [
        flat(PS, 1),
        bar(PS, 2, 100, 125, 100, 120),
        flat(PS, 3, 120),
        flat(PS, 4, 120),
    ]
    cfg = replace(CFG, max_drawdown_kill=0.10)
    r = run(bars, SHORT, config=cfg)
    assert r.result.killed_at == d(2)
    kill = next(x for x in r.result.orders if x.order.id.startswith("bt-kill"))
    assert (kill.order.side, kill.order.reduce_only) == (Side.BUY, True)
    assert kill.order.qty == pytest.approx(10.0, abs=TOL)
    fill = next(f for f in r.result.fills if f.order_id == kill.order.id)
    assert fill.ts == d(3)
    assert fill.price == pytest.approx(120.12, abs=TOL)
    assert r.result.final_positions == ()


# -- reservations ----------------------------------------------------------------------------


def test_two_orders_buys_jointly_exceed_margin() -> None:
    bars = [flat(PS, 1), flat(PS, 2)]
    o1 = Order("o1", PS, Side.BUY, 14.0)
    o2 = Order("o2", PS, Side.BUY, 14.0)
    r = run(bars, lambda ctx: Orders([o1, o2]) if ctx.now == d(1) else None)
    assert statuses(r, "o1")[0] == (d(1), OrderStatus.NEW, "")
    assert statuses(r, "o2") == [(d(1), OrderStatus.REJECTED, "insufficient_margin")]


ROT_BARS = [bar_ for i in range(1, 5) for bar_ in (flat(PS, i), flat(QS, i))]
ROT_BUY = "bt-rb-QUSDT-202401020000"


def rotation(hook: HookFn) -> Run:
    return run(ROT_BARS, hook, insts=(P, Q))


def test_rotation_credit_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    hook = weights({d(1): {PS: 1.0}, d(2): {QS: 1.0}})
    r = rotation(hook)
    assert statuses(r, ROT_BUY)[0] == (d(2), OrderStatus.NEW, "")
    exit_rec = next(x for x in r.result.orders if x.order.id == "bt-rb-PUSDT-202401020000")
    assert exit_rec.order.reduce_only
    assert exit_rec.order.side == Side.SELL
    fills_d3 = {f.symbol: f for f in r.result.fills if f.ts == d(3)}
    assert set(fills_d3) == {PS, QS}

    def no_credit(self: object, order: Order, buffer: float) -> None:
        return None

    monkeypatch.setattr(bt_loop._ReservingView, "credit_sale", no_credit)  # pyright: ignore[reportPrivateUsage]
    r2 = rotation(hook)
    assert statuses(r2, ROT_BUY) == [(d(2), OrderStatus.REJECTED, "insufficient_margin")]


def test_orders_path_gets_no_credit_for_the_same_pair() -> None:
    qty_b = 9.984
    exit_a = Order("xa", PS, Side.SELL, 10.0, OrderType.MARKET, reduce_only=True)
    buy_b = Order("bb", QS, Side.BUY, qty_b)

    def hook(ctx: Context) -> Intent | None:
        if ctx.now == d(1):
            return TargetWeights({PS: 1.0})
        if ctx.now == d(2):
            return Orders([exit_a, buy_b])
        return None

    r = rotation(hook)
    assert statuses(r, "xa")[0] == (d(2), OrderStatus.NEW, "")
    assert statuses(r, "bb") == [(d(2), OrderStatus.REJECTED, "insufficient_margin")]


# -- others ----------------------------------------------------------------------------------


def test_every_fill_is_at_the_step_after_its_decision() -> None:
    bars = [bar(PS, i, 100 + i, 105 + i, 95 + i, 100 + i) for i in range(1, 8)]
    targets = {d(1): {PS: 1.0}, d(3): {PS: -1.0}, d(4): {}, d(5): {PS: 0.5}}
    r = run(bars, weights(targets), funding=[fe(PS, d(2, 8), 0.0001)])
    assert r.result.fills
    for f in r.result.fills:
        rec = statuses(r, f.order_id)
        new_ts = rec[0][0]
        if f.order_id.startswith("bt-close"):
            assert f.ts == new_ts == d(7)
        else:
            assert f.ts == new_ts + timedelta(days=1)
    assert r.result.perp


def test_mixed_kinds_raise() -> None:
    spot = replace(Q, kind=InstrumentKind.SPOT, max_leverage=1.0, maint_margin_rate=0.0)
    insts = (P, spot)
    log = EventLog()
    pf = Portfolio(1000.0, (P,), margin_leverage=2.0)
    broker = BrokerSim((P,), VenueFees(), FixedBps(10), pf.view(), log)
    feed = MemoryFeed(insts, [flat(PS, 1), flat(QS, 1)])
    with pytest.raises(EngineError):
        run_engine(Hooked(insts, None), feed, broker, pf, log, CFG)


def test_perp_flag_and_spot_result_defaults() -> None:
    r = run(CALM)
    assert r.result.perp
    assert not r.result.liquidated
    assert r.result.funding == ()
    assert r.result.liquidations == ()


# -- kill switch robustness ------------------------------------------------------------------

KILL40 = replace(CFG, max_drawdown_kill=0.4)


def lapse_bars(sym: str, other: str, o: float, h: float, lo: float, c: float) -> list[Bar]:
    """`sym` has d1, d2 (crash bar) and d6; `other` has every day, so d3-d5 are steps."""
    bars = [flat(sym, 1), bar(sym, 2, o, h, lo, c), flat(sym, 6, c)]
    return bars + [flat(other, i) for i in range(1, 7)]


def lapsed_kill_ids(r: Run) -> list[tuple[str, datetime, OrderStatus, str]]:
    return [
        (x.order.id, x.ts, x.status, x.reason)
        for x in r.result.orders
        if x.order.id.startswith("bt-kill")
    ]


def test_lapsed_kill_order_is_resubmitted_on_perps() -> None:
    bars = lapse_bars(PS, QS, 100, 100, 55, 55)
    r = run(bars, LONG, insts=(P, Q), config=KILL40)
    assert r.result.killed_at == d(2)
    assert lapsed_kill_ids(r) == [
        ("bt-kill-PUSDT-202401020000", d(2), OrderStatus.NEW, ""),
        ("bt-kill-PUSDT-202401020000", d(5), OrderStatus.CANCELED, "ttl_expired"),
        ("bt-kill-PUSDT-202401050000", d(5), OrderStatus.NEW, ""),
        ("bt-kill-PUSDT-202401050000", d(6), OrderStatus.FILLED, ""),
    ]
    close = r.result.fills[-1]
    assert close.ts == d(6)
    assert close.price == pytest.approx(54.945, abs=TOL)
    assert r.result.final_positions == ()
    # 1000 - .5005 - 10 * (54.945 - 100.1) - 10 * 54.945 * .0005
    assert equities(r)[-1] == pytest.approx(547.674775, abs=TOL)


def spot_inst(name: str) -> Instrument:
    return Instrument(
        name + "USDT",
        name + "USDT",
        InstrumentKind.SPOT,
        name,
        "USDT",
        0.001,
        0.001,
        5.0,
        0.01,
        0.0,
        0.0,
    )


def test_lapsed_kill_order_is_resubmitted_on_spot() -> None:
    a, b = spot_inst("A"), spot_inst("B")
    bars = lapse_bars(a.symbol, b.symbol, 100, 100, 50, 50)
    log = EventLog()
    pf = Portfolio(1000.0, (a, b))
    broker = BrokerSim((a, b), VenueFees(), FixedBps(10), pf.view(), log)
    buy = Order("b1", a.symbol, Side.BUY, 5.0)

    def hook(ctx: Context) -> Intent | None:
        return Orders([buy]) if ctx.now == d(1) else None

    cfg = replace(CFG, max_drawdown_kill=0.2)
    res = run_engine(Hooked((a, b), hook), MemoryFeed((a, b), bars), broker, pf, log, cfg)
    assert res.killed_at == d(2)
    kills = [(x.order.id, x.ts, x.status, x.reason) for x in res.orders if x.order.tag]
    assert kills == [
        ("bt-kill-AUSDT-202401020000", d(2), OrderStatus.NEW, ""),
        ("bt-kill-AUSDT-202401020000", d(5), OrderStatus.CANCELED, "ttl_expired"),
        ("bt-kill-AUSDT-202401050000", d(5), OrderStatus.NEW, ""),
        ("bt-kill-AUSDT-202401050000", d(6), OrderStatus.FILLED, ""),
    ]
    assert res.fills[-1].price == pytest.approx(49.95, abs=TOL)
    assert res.final_positions == ()
    # 1000 - 5 * 100.1 + 5 * 49.95
    assert res.equity[-1].equity == pytest.approx(749.25, abs=TOL)


def test_perp_kill_closes_dust_below_min_qty() -> None:
    dust = replace(P, min_qty=0.01)
    log = EventLog()
    pf = Portfolio(1.0, (dust,), margin_leverage=2.0)
    pf.apply_fill(
        Fill("pre", PS, d(1) - timedelta(days=1), Side.BUY, 0.005, 100.0, 0.0, 0.0, False)
    )
    broker = BrokerSim((dust,), VenueFees(), FixedBps(10), pf.view(), log)
    bars = [bar(PS, 1, 100, 100, 80, 80), flat(PS, 2, 80)]
    cfg = replace(CFG, max_drawdown_kill=0.05)
    res = run_engine(Hooked((dust,), None), MemoryFeed((dust,), bars), broker, pf, log, cfg)
    assert res.killed_at == d(1)
    (fill,) = res.fills
    assert (fill.ts, fill.side) == (d(2), Side.SELL)
    assert fill.qty == pytest.approx(0.005, abs=1e-12)
    assert fill.price == pytest.approx(79.92, abs=TOL)
    assert not any(x.status == OrderStatus.REJECTED for x in res.orders)
    assert res.final_positions == ()
    # 1 + .005 * (79.92 - 100) - .005 * 79.92 * .0005
    assert res.equity[-1].equity == pytest.approx(0.8994002, abs=TOL)


def test_credit_sale_uses_the_snapshot_taken_at_reserve() -> None:
    pf = Portfolio(1000.0, (P,), margin_leverage=2.0)
    view = bt_loop._ReservingView(pf.view(), {PS: P}, {PS: 100.0})  # pyright: ignore[reportPrivateUsage]
    opener = Order("buy5", PS, Side.BUY, 5.0)
    flipper = Order("sell8", PS, Side.SELL, 8.0)
    view.reserve(opener)
    view.reserve(flipper)
    before = view.available_cash
    view.credit_sale(opener, 0.001)  # opens only: closes nothing, so no credit
    assert view.available_cash == pytest.approx(before, abs=TOL)
    view.credit_sale(flipper, 0.001)  # closes the 5 the opener adds
    # posted 250 + 5 * (99.9 - 100) - 5 * 99.9 * .0005
    assert view.available_cash - before == pytest.approx(249.25025, abs=TOL)
    with pytest.raises(EngineError):
        view.credit_sale(Order("never", PS, Side.SELL, 1.0), 0.001)
