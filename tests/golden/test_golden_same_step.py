"""T101: a SELL and a BUY sent in the same step fund each other; every number worked out by hand.

Spot, daily bars, instruments A and B, qty_step 0.001, min_notional 5.

    step  A open  A close  B open/close  strategy decides
    d0    100     100      50            market buy 10 A -> fills d1 open
    d1    100     105      50
    d2    105     110      50            Orders([SELL 10 A, BUY n B]) (or the reverse order)
    d3    110     110      50            both fill at this open (A open 100 in the gap case)

No costs, initial 1000: credit = 10 * 110 = 1100 >= 22 * 50 = 1100, so BUY 22 B is accepted;
cash after d3 = 0 + 1100 - 1100 = 0 and B qty = 22.

Costs (fee 0.001, slippage 5 bps, gap_buffer 0.005 -> buy_buffer 0.0055), initial 1010:
  d1 buy 10 @ 100 * 1.0005 = 100.05: cost 1000.5 + fee 1.0005 = 1001.5005; cash 8.4995.
  credit = 1100 * 0.999 * 0.9945 = 1092.85605; BUY 21.835 B costs 21.835 * 50 * 1.001 = 1092.84175.
  d3: A sells at 110 * 0.9995 = 109.945: 1099.45 - fee 1.09945 = 1098.35055;
      B buys at 50.025: 21.835 * 50.025 = 1092.295875 + fee 1.092295875 = 1093.388170875;
      cash = 8.4995 + 1098.35055 - 1093.388170875 = 13.461879125.
  Without same_step_proceeds the BUY is rejected insufficient_cash (8.4995 < 1092.84175).

per_disposal (30% + 4% surcharge = 31.2%, withholding 1%), no costs, initial 1000, A cost 100, sale
110:
  withholding = 0.312 * 100 + 0.01 * 1100 = 42.2; credit 1057.8; BUY 21.156 B = 1057.8 accepted.
  After d3: cash 1000 ... 1100 - 31.2 - 11 - 1057.8 = 0, withheld_held 11, tax_paid 31.2.

Gap (no costs): d3 A opens 100: proceeds 1000 < 1100, so B is rejected insufficient_cash_at_fill
and A is still sold (sells fill first).
"""

from datetime import UTC, datetime, timedelta

import pytest

from bt.core.events import EventLog
from bt.core.types import Bar, Instrument, InstrumentKind, Order, OrderStatus, Side
from bt.engine.loop import EngineConfig, EngineResult, run_engine
from bt.execution.broker_sim import BrokerSim
from bt.execution.fees import VenueFees
from bt.execution.slippage import FixedBps
from bt.portfolio.lots import FifoLotBook
from bt.portfolio.portfolio import Portfolio
from bt.strategy.base import Intent
from bt.strategy.context import Context
from tests.support.memory_feed import MemoryFeed
from tests.support.scripted import ScriptedStrategy
from tests.support.tax_settings import per_disposal

TOL = 1e-9
D = [datetime(2025, 3, 27, tzinfo=UTC) + timedelta(days=i) for i in range(4)]
A, B = "AAAUSDT", "BBBUSDT"
A_OPEN = [100.0, 100.0, 105.0, 110.0]
A_CLOSE = [100.0, 105.0, 110.0, 110.0]


def _inst(sym: str, fee: float) -> Instrument:
    return Instrument(
        symbol=sym + "USDT",
        venue_symbol=sym + "USDT",
        kind=InstrumentKind.SPOT,
        base=sym,
        quote="USDT",
        min_qty=0.001,
        qty_step=0.001,
        min_notional=5.0,
        price_tick=0.01,
        maker_fee=fee,
        taker_fee=fee,
    )


class _Probe(ScriptedStrategy):
    """ScriptedStrategy that records ctx.sale_credit("AAAUSDT", 10) at every step."""

    def __init__(self, insts: tuple[Instrument, ...], script: dict[datetime, list[Order]]) -> None:
        super().__init__(ScriptedStrategy.Params(), insts, script)
        self.credit: dict[datetime, float] = {}

    def on_bar(self, ctx: Context) -> Intent:
        self.credit[ctx.now] = ctx.sale_credit(A, 10.0)
        return super().on_bar(ctx)


def _run(
    *,
    b_qty: float,
    buy_first: bool = False,
    initial: float = 1000.0,
    fee: float = 0.0,
    slip_bps: float = 0.0,
    buffer: float = 0.0,
    flag: bool = True,
    taxed: bool = False,
    a_open_d3: float = 110.0,
) -> tuple[EngineResult, _Probe]:
    insts = (_inst("AAA", fee), _inst("BBB", fee))
    a_open = [*A_OPEN[:3], a_open_d3]
    bars = [
        Bar(
            A,
            D[i],
            a_open[i],
            max(a_open[i], A_CLOSE[i]),
            min(a_open[i], A_CLOSE[i]),
            A_CLOSE[i],
            1,
            1,
        )
        for i in range(4)
    ] + [Bar(B, D[i], 50.0, 50.0, 50.0, 50.0, 1, 1) for i in range(4)]
    sell = Order("sell", A, Side.SELL, 10.0)
    buy = Order("buy", B, Side.BUY, b_qty)
    script = {
        D[0]: [Order("a0", A, Side.BUY, 10.0)],
        D[2]: [buy, sell] if buy_first else [sell, buy],
    }
    strat = _Probe(insts, script)
    log = EventLog()
    pf = Portfolio(initial, insts)
    model = per_disposal(0.30, 0.04, 0.01) if taxed else None
    lots = FifoLotBook() if taxed else None
    broker = BrokerSim(insts, VenueFees(), FixedBps(slip_bps), pf.view(), log, tax=model, lots=lots)
    cfg = EngineConfig(close_at_end=False, buy_buffer=buffer, same_step_proceeds=flag)
    feed = MemoryFeed(insts, bars)
    res = run_engine(strat, feed, broker, pf, log, cfg, tax=model, lots=lots)
    return res, strat


def _reason(res: EngineResult, oid: str) -> list[tuple[OrderStatus, str]]:
    return [(r.status, r.reason) for r in res.orders if r.order.id == oid]


def _b_qty(res: EngineResult) -> float:
    return sum(f.qty for f in res.fills if f.symbol == B)


@pytest.mark.parametrize("buy_first", [False, True])
def test_no_costs_sell_funds_buy_either_listing_order(buy_first: bool) -> None:
    res, strat = _run(b_qty=22.0, buy_first=buy_first)
    assert _reason(res, "buy") == [(OrderStatus.NEW, ""), (OrderStatus.FILLED, "")]
    assert _reason(res, "sell") == [(OrderStatus.NEW, ""), (OrderStatus.FILLED, "")]
    assert [r.order.id for r in res.orders if r.ts == D[2]][:2] == [
        "sell",
        "buy",
    ]  # validation order
    assert res.equity[3].cash == pytest.approx(0.0, abs=TOL)
    assert _b_qty(res) == pytest.approx(22.0, abs=TOL)
    assert strat.credit[D[2]] == pytest.approx(1100.0, abs=TOL)
    assert strat.credit[D[1]] == pytest.approx(1050.0, abs=TOL)


def test_with_costs() -> None:
    res, strat = _run(b_qty=21.835, initial=1010.0, fee=0.001, slip_bps=5.0, buffer=0.0055)
    assert res.equity[1].cash == pytest.approx(8.4995, abs=TOL)
    assert strat.credit[D[2]] == pytest.approx(1092.85605, abs=TOL)
    assert _reason(res, "buy") == [(OrderStatus.NEW, ""), (OrderStatus.FILLED, "")]
    assert res.equity[3].cash == pytest.approx(13.461879125, abs=TOL)
    assert _b_qty(res) == pytest.approx(21.835, abs=TOL)


def test_with_costs_flag_off_rejects_buy() -> None:
    res, _ = _run(b_qty=21.835, initial=1010.0, fee=0.001, slip_bps=5.0, buffer=0.0055, flag=False)
    assert _reason(res, "buy") == [(OrderStatus.REJECTED, "insufficient_cash")]
    assert res.equity[1].cash == pytest.approx(8.4995, abs=TOL)


def test_per_disposal_credit_is_net_of_withholding() -> None:
    res, strat = _run(b_qty=21.156, taxed=True)
    assert strat.credit[D[2]] == pytest.approx(1057.8, abs=TOL)
    assert _reason(res, "buy") == [(OrderStatus.NEW, ""), (OrderStatus.FILLED, "")]
    last = res.equity[3]
    assert last.cash == pytest.approx(0.0, abs=TOL)
    assert last.withheld_held == pytest.approx(11.0, abs=TOL)
    assert last.tax_paid == pytest.approx(31.2, abs=TOL)


def test_flag_off_no_costs_rejects_buy() -> None:
    res, strat = _run(b_qty=22.0, flag=False)
    assert _reason(res, "buy") == [(OrderStatus.REJECTED, "insufficient_cash")]
    assert _reason(res, "sell") == [(OrderStatus.NEW, ""), (OrderStatus.FILLED, "")]
    assert strat.credit[D[2]] == pytest.approx(1100.0, abs=TOL)  # independent of the flag


def test_gap_rejects_buy_at_fill_but_sale_happens() -> None:
    res, _ = _run(b_qty=22.0, a_open_d3=100.0)
    assert _reason(res, "buy") == [
        (OrderStatus.NEW, ""),
        (OrderStatus.REJECTED, "insufficient_cash_at_fill"),
    ]
    assert _reason(res, "sell") == [(OrderStatus.NEW, ""), (OrderStatus.FILLED, "")]
    assert res.equity[3].cash == pytest.approx(1000.0, abs=TOL)


def test_with_costs_haircut_rejects_buy_above_credit() -> None:
    # 22.1 B costs 22.1 * 50 * 1.001 = 1106.105 > credit 1092.85605 (> the 1100 gross sale)
    res, _ = _run(b_qty=22.1, initial=1010.0, fee=0.001, slip_bps=5.0, buffer=0.0055)
    assert _reason(res, "buy") == [(OrderStatus.REJECTED, "insufficient_cash")]
    assert _reason(res, "sell") == [(OrderStatus.NEW, ""), (OrderStatus.FILLED, "")]
