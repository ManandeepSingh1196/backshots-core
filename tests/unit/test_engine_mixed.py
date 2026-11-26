"""run_engine on a mixed spot + perp account against hand-computed numbers (T104).

Spot SUSDT and TUSDT, perp SUSDT-PERP; every fee and slippage is 0, perp leverage 2, maintenance
0.05, step 0.001. Bars are (open, high, low, close); day i is 2024-01-i.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pytest

from bt.core.errors import EngineError, StrategyError
from bt.core.events import EventLog
from bt.core.types import (
    Bar,
    FundingEvent,
    Instrument,
    InstrumentKind,
    Order,
    OrderStatus,
    Side,
)
from bt.engine.loop import EngineConfig, EngineResult, run_engine
from bt.execution.broker_sim import BrokerSim
from bt.execution.fees import VenueFees
from bt.execution.slippage import FixedBps
from bt.portfolio.mixed import MixedPortfolio
from bt.portfolio.portfolio import Portfolio
from bt.strategy.base import Intent, NoAction, Orders, TargetWeights, Transfer
from bt.strategy.context import Context
from tests.support.memory_feed import MemoryFeed
from tests.support.scripted import ScriptedStrategy

T0 = datetime(2024, 1, 1, tzinfo=UTC)
TOL = 1e-9
CFG = EngineConfig(max_drawdown_kill=None, buy_buffer=0.0, close_at_end=False)
HookFn = Callable[[Context], Intent | None]


def d(i: int) -> datetime:
    return T0 + timedelta(days=i - 1)


def spot(name: str) -> Instrument:
    return Instrument(
        name + "USDT", name + "USDT", InstrumentKind.SPOT, name, "USDT",
        0.001, 0.001, 5.0, 0.01, 0.0, 0.0,
    )  # fmt: skip


def perp(name: str) -> Instrument:
    return Instrument(
        name + "USDT-PERP", name + "USDT", InstrumentKind.PERP, name, "USDT",
        0.001, 0.001, 5.0, 0.01, 0.0, 0.0, 20.0, 0.05,
    )  # fmt: skip


S, T, P = spot("S"), spot("T"), perp("S")
SS, TS, PS = S.symbol, T.symbol, P.symbol
INSTS = (S, T, P)


def bar(sym: str, i: int, o: float, h: float, lo: float, c: float) -> Bar:
    return Bar(sym, d(i), o, h, lo, c, 1.0, 1.0)


def flat(sym: str, i: int, p: float = 100.0) -> Bar:
    return bar(sym, i, p, p, p, p)


def days(n: int, p: float = 100.0, syms: Sequence[str] = (SS, PS)) -> list[Bar]:
    return [flat(s, i, p) for i in range(1, n + 1) for s in syms]


class EndFeed(MemoryFeed):
    """MemoryFeed that also knows where each symbol's data ends (like ParquetFeed)."""

    def __init__(self, insts: Sequence[Instrument], bars: Sequence[Bar]) -> None:
        super().__init__(insts, bars)
        self._ends = {i.symbol: max(b.ts for b in bars if b.symbol == i.symbol) for i in insts}

    def last_bar_ts(self, symbol: str) -> datetime:
        return self._ends[symbol]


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
    pf: MixedPortfolio
    log: EventLog


def run(
    bars: Sequence[Bar],
    hook: HookFn | None = None,
    *,
    insts: Sequence[Instrument] = (S, P),
    config: EngineConfig = CFG,
    spot_cash: float = 1000.0,
    wallet: float = 1000.0,
    feed_cls: type[MemoryFeed] = MemoryFeed,
) -> Run:
    log = EventLog()
    pf = MixedPortfolio(
        spot_cash,
        wallet,
        [i for i in insts if i.kind == InstrumentKind.SPOT],
        [i for i in insts if i.kind == InstrumentKind.PERP],
        margin_leverage=2.0,
    )
    broker = BrokerSim(insts, VenueFees(), FixedBps(0), pf.view(), log)
    feed = feed_cls(insts, bars)
    res = run_engine(Hooked(insts, hook), feed, broker, pf, log, config)
    return Run(res, pf, log)


def at(day: int, intent: Intent) -> HookFn:
    return lambda ctx: intent if ctx.now == d(day) else None


def order(oid: str, sym: str, side: Side, qty: float) -> Order:
    return Order(oid, sym, side, qty)


def status(r: Run, oid: str) -> list[tuple[OrderStatus, str]]:
    return [(x.status, x.reason) for x in r.result.orders if x.order.id == oid]


def pos_qty(r: Run, sym: str) -> float:
    return r.pf.position(sym).qty


# -- wiring -----------------------------------------------------------------------------


def test_mixed_feed_needs_a_mixed_portfolio() -> None:
    log = EventLog()
    pf = Portfolio(1000.0, [S])
    mixed = MixedPortfolio(1000.0, 1000.0, [S, T], [P], margin_leverage=2.0)
    broker = BrokerSim(INSTS, VenueFees(), FixedBps(0), mixed.view(), log)
    with pytest.raises(EngineError, match="MixedPortfolio"):
        run_engine(Hooked(INSTS, None), MemoryFeed(INSTS, days(2)), broker, pf, log, CFG)


def test_mixed_portfolio_needs_a_mixed_feed() -> None:
    log = EventLog()
    pf = MixedPortfolio(1000.0, 1000.0, [S], [P], margin_leverage=2.0)
    broker = BrokerSim([S], VenueFees(), FixedBps(0), pf.view(), log)
    feed = MemoryFeed([S], [flat(SS, 1), flat(SS, 2)])
    with pytest.raises(EngineError, match="MixedPortfolio"):
        run_engine(Hooked([S], None), feed, broker, pf, log, CFG)


def test_result_flags_a_perp_book_and_lists_the_books() -> None:
    r = run(days(2))
    assert r.result.perp is True
    assert r.result.perp_symbols == (PS,)
    assert r.result.books_end is not None
    assert r.result.books_end.spot_cash == pytest.approx(1000.0, abs=TOL)
    assert r.result.books_end.perp_wallet == pytest.approx(1000.0, abs=TOL)
    assert r.result.transfers == ()


# -- orders route to their own book ------------------------------------------------------


def test_orders_fill_in_their_own_books() -> None:
    hook = at(1, Orders([order("a", SS, Side.BUY, 2.0), order("b", PS, Side.SELL, 3.0)]))
    r = run(days(3), hook)
    assert pos_qty(r, SS) == pytest.approx(2.0, abs=TOL)
    assert pos_qty(r, PS) == pytest.approx(-3.0, abs=TOL)
    assert r.pf.book_cash("spot") == pytest.approx(800.0, abs=TOL)  # 1000 - 2 x 100
    assert r.pf.view_for("perp").position(PS).posted_margin == pytest.approx(150.0, abs=TOL)
    assert r.pf.book_cash("perp") == pytest.approx(850.0, abs=TOL)  # 1000 - 150 posted
    assert r.result.books_end is not None
    assert r.result.books_end.perp_margin == pytest.approx(150.0, abs=TOL)
    assert r.result.books_end.perp_wallet == pytest.approx(1000.0, abs=TOL)


def test_reservations_are_per_book() -> None:
    # spot cash 1000: BUY 6 x 100 = 600, then BUY 6 again does not fit; the perp book (wallet
    # 100, margin 50 per unit) takes two opens and refuses the third. Neither book borrows.
    orders = [
        order("s1", SS, Side.BUY, 6.0),
        order("s2", SS, Side.BUY, 6.0),
        order("p1", PS, Side.BUY, 1.0),
        order("p2", PS, Side.BUY, 1.0),
        order("p3", PS, Side.BUY, 1.0),
    ]
    r = run(days(3), at(1, Orders(orders)), wallet=100.0, spot_cash=1000.0)
    assert status(r, "s1")[-1] == (OrderStatus.FILLED, "")
    assert status(r, "s2") == [(OrderStatus.REJECTED, "insufficient_cash")]
    assert status(r, "p1")[-1] == (OrderStatus.FILLED, "")
    assert status(r, "p2")[-1] == (OrderStatus.FILLED, "")
    assert status(r, "p3") == [(OrderStatus.REJECTED, "insufficient_margin")]


def test_spot_cash_never_funds_perp_margin() -> None:
    r = run(days(3), at(1, Orders([order("p", PS, Side.BUY, 1.0)])), wallet=40.0)
    assert status(r, "p") == [(OrderStatus.REJECTED, "insufficient_margin")]  # needs 50, has 40


def test_same_step_spot_proceeds_do_not_fund_a_perp_open() -> None:
    cfg = EngineConfig(
        max_drawdown_kill=None, buy_buffer=0.0, close_at_end=False, same_step_proceeds=True
    )
    bars = days(4)
    buy = at(1, Orders([order("buy", SS, Side.BUY, 10.0)]))  # spends all 1000 of spot cash

    def hook(ctx: Context) -> Intent | None:
        if ctx.now == d(2):
            # the market sell is credited to spot, not to the perp book (wallet 10 < margin 50)
            return Orders(
                [
                    order("p", PS, Side.BUY, 1.0),
                    order("sell", SS, Side.SELL, 10.0),
                    order("again", SS, Side.BUY, 5.0),  # spot buy funded by the spot sale
                ]
            )
        return buy(ctx)

    r = run(bars, hook, config=cfg, wallet=10.0)
    assert status(r, "p") == [(OrderStatus.REJECTED, "insufficient_margin")]
    assert status(r, "again")[-1] == (OrderStatus.FILLED, "")


# -- transfers ---------------------------------------------------------------------------


def test_transfer_runs_before_the_orders_it_funds() -> None:
    intent = Orders([order("p", PS, Side.BUY, 1.0)], (Transfer(100.0, "perp"),))
    r = run(days(3), at(1, intent), wallet=10.0)
    assert status(r, "p")[-1] == (OrderStatus.FILLED, "")
    (rec,) = r.result.transfers
    assert (rec.ts, rec.amount, rec.to, rec.status, rec.reason) == (d(1), 100.0, "perp", "done", "")
    assert r.pf.book_cash("spot") == pytest.approx(900.0, abs=TOL)
    assert r.pf.view_for("perp").cash == pytest.approx(110.0, abs=TOL)
    (msg,) = [m for m in r.result.messages if m.message == "transfer"]
    assert dict(msg.fields) == {"amount": 100.0, "reason": "", "status": "done", "to": "perp"}
    assert r.result.books_end is not None
    assert r.result.books_end.perp_wallet == pytest.approx(110.0, abs=TOL)


def test_same_order_without_the_transfer_is_rejected() -> None:
    r = run(days(3), at(1, Orders([order("p", PS, Side.BUY, 1.0)])), wallet=10.0)
    assert status(r, "p") == [(OrderStatus.REJECTED, "insufficient_margin")]
    assert r.result.transfers == ()


def test_transfers_run_in_order_and_equity_is_unchanged() -> None:
    intent = Orders([], (Transfer(300.0, "perp"), Transfer(100.0, "spot")))
    r = run(days(3), at(1, intent))
    a, b = r.result.transfers
    assert (a.to, a.amount, b.to, b.amount) == ("perp", 300.0, "spot", 100.0)
    assert r.pf.book_cash("spot") == pytest.approx(800.0, abs=TOL)
    assert r.pf.view_for("perp").cash == pytest.approx(1200.0, abs=TOL)
    assert all(e.equity == pytest.approx(2000.0, abs=TOL) for e in r.result.equity)


def test_oversized_transfer_is_rejected_and_the_run_goes_on() -> None:
    hooks = {1: Orders([], (Transfer(1000.1, "perp"),)), 2: Orders([order("a", SS, Side.BUY, 1.0)])}
    r = run(days(4), lambda ctx: hooks.get((ctx.now - T0).days + 1))
    (rec,) = r.result.transfers
    assert (rec.status, rec.reason, rec.amount) == ("rejected", "insufficient_funds", 1000.1)
    assert r.pf.book_cash("spot") == pytest.approx(900.0, abs=TOL)  # the later order still ran
    assert r.pf.view_for("perp").cash == pytest.approx(1000.0, abs=TOL)
    (msg,) = [m for m in r.result.messages if m.message == "transfer"]
    assert dict(msg.fields)["status"] == "rejected"


def test_transfer_cannot_spend_cash_reserved_by_an_open_order() -> None:
    from bt.core.types import OrderType

    limit = Order("lim", SS, Side.BUY, 9.0, OrderType.LIMIT, limit_price=50.0)  # never reached
    hooks = {1: Orders([limit]), 2: Orders([], (Transfer(900.0, "perp"), Transfer(100.0, "perp")))}
    bars = [bar(s, i, 100, 100, 100, 100) for i in range(1, 5) for s in (SS, PS)]
    cfg = EngineConfig(max_drawdown_kill=None, buy_buffer=0.0, close_at_end=False)
    r = run(bars, lambda ctx: hooks.get((ctx.now - T0).days + 1), config=cfg)
    assert status(r, "lim")[0] == (OrderStatus.NEW, "")  # reserves 9 x 50 = 450 of 1000
    big, small = r.result.transfers
    assert (big.status, big.reason, big.amount) == ("rejected", "insufficient_funds", 900.0)
    assert (small.status, small.reason) == ("done", "")  # 100 <= 1000 - 450
    assert r.pf.view_for("perp").cash == pytest.approx(1100.0, abs=TOL)


def test_transfer_cannot_move_margin_that_is_posted() -> None:
    hooks = {
        1: Orders([order("p", PS, Side.SELL, 10.0)]),  # posts 500 of the 1000 wallet
        2: Orders([], (Transfer(600.0, "spot"),)),  # only 500 is available
    }
    r = run(days(4), lambda ctx: hooks.get((ctx.now - T0).days + 1))
    (rec,) = r.result.transfers
    assert (rec.status, rec.reason) == ("rejected", "insufficient_funds")


def test_book_cash_is_readable_in_a_mixed_run() -> None:
    seen: list[tuple[float, float]] = []

    def hook(ctx: Context) -> Intent | None:
        seen.append((ctx.book_cash("spot"), ctx.book_cash("perp")))
        return Orders([], (Transfer(200.0, "perp"),)) if ctx.now == d(1) else None

    run(days(3), hook)
    assert seen[0] == pytest.approx((1000.0, 1000.0), abs=TOL)
    assert seen[1] == pytest.approx((800.0, 1200.0), abs=TOL)


def test_transfers_need_a_mixed_run() -> None:
    log = EventLog()
    pf = Portfolio(1000.0, [S])
    broker = BrokerSim([S], VenueFees(), FixedBps(0), pf.view(), log)
    feed = MemoryFeed([S], [flat(SS, 1), flat(SS, 2)])
    hook = at(1, Orders([], (Transfer(1.0, "perp"),)))
    with pytest.raises(StrategyError, match="mixed"):
        run_engine(Hooked([S], hook), feed, broker, pf, log, CFG)


def test_target_weights_are_refused_in_a_mixed_run() -> None:
    with pytest.raises(StrategyError, match="use Orders in mixed books"):
        run(days(3), at(1, TargetWeights({SS: 0.5})))


# -- the engine's own orders: kill switch and close at end --------------------------------


def test_close_at_end_flattens_both_books() -> None:
    hook = at(1, Orders([order("a", SS, Side.BUY, 2.0), order("b", PS, Side.SELL, 3.0)]))
    cfg = EngineConfig(max_drawdown_kill=None, buy_buffer=0.0, close_at_end=True)
    bars = [flat(SS, 1), flat(PS, 1), flat(SS, 2), flat(PS, 2), flat(SS, 3, 110), flat(PS, 3, 110)]
    r = run(bars, hook, config=cfg)
    assert r.result.final_positions == ()
    closes = {f.symbol: f for f in r.result.fills if f.order_id.startswith("bt-close-")}
    assert closes[SS].side == Side.SELL
    assert closes[PS].side == Side.BUY  # the short is bought back
    tags = {x.order.symbol: x.order.tag for x in r.result.orders if x.order.id.startswith("bt-")}
    assert tags == {SS: "close_at_end", PS: "close_at_end"}
    assert r.pf.book_cash("spot") == pytest.approx(1020.0, abs=TOL)  # 2 x 10 gain
    assert r.pf.view_for("perp").cash == pytest.approx(970.0, abs=TOL)  # short 3 x -10


def test_kill_switch_closes_both_books() -> None:
    hook = at(1, Orders([order("a", SS, Side.BUY, 5.0), order("b", PS, Side.BUY, 5.0)]))
    cfg = EngineConfig(max_drawdown_kill=0.04, buy_buffer=0.0, close_at_end=False)
    bars = [
        *days(2),
        *days(3, 90.0)[-2:],  # d3: both at 90 -> equity 1900 of a 2000 peak (5% down)
        *days(4, 90.0)[-2:],
    ]
    r = run(bars, hook, config=cfg)
    assert r.result.killed_at == d(3)
    kills = {x.order.symbol: x.order for x in r.result.orders if x.order.id.startswith("bt-kill")}
    assert set(kills) == {SS, PS}
    assert kills[SS].side == Side.SELL
    assert kills[PS].side == Side.SELL  # the long perp is sold
    assert kills[PS].reduce_only is True
    assert r.result.final_positions == ()


# -- delisting, liquidation, funding ------------------------------------------------------


def test_delisted_spot_is_written_off_in_the_spot_book_only() -> None:
    insts = (S, T, P)
    bars = [
        *[flat(TS, i, 10.0) for i in range(1, 4)],  # T trades d1-d3, then stops
        *days(6),
    ]
    hook = at(1, Orders([order("t", TS, Side.BUY, 5.0), order("p", PS, Side.SELL, 1.0)]))
    r = run(bars, hook, insts=insts, feed_cls=EndFeed)
    (rec,) = r.result.delistings
    assert (rec.symbol, rec.qty, rec.mark) == (TS, 5.0, "zero")
    assert rec.value_lost == pytest.approx(50.0, abs=TOL)  # 5 x 10
    assert pos_qty(r, TS) == pytest.approx(0.0, abs=TOL)
    assert pos_qty(r, PS) == pytest.approx(-1.0, abs=TOL)  # the perp is untouched
    assert r.pf.view_for("perp").equity == pytest.approx(1000.0, abs=TOL)
    assert r.pf.view_for("spot").equity == pytest.approx(950.0, abs=TOL)  # 1000 - 50 written off
    assert r.pf.view_for("spot").cash == pytest.approx(950.0, abs=TOL)  # 5 x 10 paid, no refund


def test_liquidation_only_touches_the_perp_book() -> None:
    # short 1 @100 posts 50: liquidation at (100 + 50) / 1.05 = 142.857; d3 high 150 reaches it
    bars = [
        *days(2),
        bar(SS, 3, 100, 150, 100, 100),
        bar(PS, 3, 100, 150, 100, 100),
    ]
    hook = at(1, Orders([order("a", SS, Side.BUY, 1.0), order("p", PS, Side.SELL, 1.0)]))
    r = run(bars, hook)
    (liq,) = r.result.liquidations
    assert liq.symbol == PS
    assert liq.margin_lost == pytest.approx(50.0, abs=TOL)
    assert r.pf.view_for("perp").cash == pytest.approx(950.0, abs=TOL)
    assert r.pf.view_for("spot").cash == pytest.approx(900.0, abs=TOL)
    assert pos_qty(r, SS) == pytest.approx(1.0, abs=TOL)


def test_funding_goes_to_the_perp_wallet() -> None:
    bars = days(3)
    log = EventLog()
    insts = (S, P)
    pf = MixedPortfolio(1000.0, 1000.0, [S], [P], margin_leverage=2.0)
    broker = BrokerSim(insts, VenueFees(), FixedBps(0), pf.view(), log)
    feed = MemoryFeed(insts, bars, [FundingEvent(PS, d(3), 0.01)])
    hook = at(1, Orders([order("p", PS, Side.BUY, 1.0), order("s", SS, Side.BUY, 1.0)]))
    res = run_engine(Hooked(insts, hook), feed, broker, pf, log, CFG)
    (f,) = res.funding
    assert f.amount == pytest.approx(-1.0, abs=TOL)  # long pays 1 x 100 x 0.01
    assert pf.view_for("perp").cash == pytest.approx(999.0, abs=TOL)
    assert pf.view_for("spot").cash == pytest.approx(900.0, abs=TOL)
