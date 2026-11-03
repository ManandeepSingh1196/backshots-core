"""run_engine with a tax model (T071). Expected numbers are hand-computed.

BTC and ETH spot, fees 0, slippage 0, unless stated. Daily bars; `bar` is flat at its price.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pytest

from bt.core.errors import EngineError
from bt.core.events import EventLog
from bt.core.tax import LotBook, TaxEvent, TaxModel
from bt.core.types import (
    Bar,
    Fill,
    Instrument,
    InstrumentKind,
    Order,
    OrderStatus,
    Side,
)
from bt.costs.tax import IndiaVDA, NoTax
from bt.engine.loop import EngineConfig, EngineResult, run_engine
from bt.execution.broker_sim import BrokerSim
from bt.execution.fees import VenueFees
from bt.execution.slippage import FixedBps
from bt.portfolio.lots import FifoLotBook
from bt.portfolio.portfolio import Portfolio
from bt.strategy.base import Strategy
from tests.support.memory_feed import MemoryFeed
from tests.support.scripted import ScriptedStrategy
from tests.support.target_weights import TestWeights, WeightsParams

BTC, ETH = "BTCUSDT", "ETHUSDT"
TOL = 1e-9
CFG = EngineConfig(max_drawdown_kill=None, rebalance_band=0.0, buy_buffer=0.0, close_at_end=False)


def spot(name: str, fee: float = 0.0) -> Instrument:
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
        fee,
        fee,
    )


INSTS = (spot("BTC"), spot("ETH"))


def day(i: int, start: datetime) -> datetime:
    return start + timedelta(days=i)


def flat(sym: str, ts: datetime, p: float) -> Bar:
    return Bar(sym, ts, p, p, p, p, 1.0, 1.0)


def oc(sym: str, ts: datetime, o: float, c: float) -> Bar:
    return Bar(sym, ts, o, max(o, c), min(o, c), c, 1.0, 1.0)


class SeqLog(EventLog):
    """EventLog that also keeps one combined sequence of fills and tax events."""

    def __init__(self) -> None:
        super().__init__()
        self.seq: list[tuple[str, str]] = []

    def record_fill(self, fill: Fill) -> None:
        self.seq.append(("fill", fill.order_id))
        super().record_fill(fill)

    def record_tax(self, event: TaxEvent) -> None:
        self.seq.append((event.kind, event.symbol))
        super().record_tax(event)


@dataclass
class Out:
    result: EngineResult
    log: SeqLog


def go(
    bars: Sequence[Bar],
    strategy: Strategy,
    *,
    cash: float,
    config: EngineConfig = CFG,
    tax: TaxModel | None = None,
    lots: LotBook | None = None,
    insts: Sequence[Instrument] = INSTS,
) -> Out:
    log = SeqLog()
    pf = Portfolio(cash, insts)
    both = tax is not None and lots is not None
    broker = BrokerSim(
        insts,
        VenueFees(),
        FixedBps(0),
        pf.view(),
        log,
        tax=tax if both else None,
        lots=lots if both else None,
    )
    result = run_engine(
        strategy, MemoryFeed(insts, bars), broker, pf, log, config, tax=tax, lots=lots
    )
    return Out(result, log)


def taxed(
    bars: Sequence[Bar], strategy: Strategy, *, cash: float, config: EngineConfig = CFG
) -> Out:
    return go(bars, strategy, cash=cash, config=config, tax=IndiaVDA(), lots=FifoLotBook())


def weights(*targets: Mapping[str, float]) -> TestWeights:
    return TestWeights(WeightsParams(targets=[dict(t) for t in targets]), INSTS)


def scripted(script: Mapping[datetime, Sequence[Order]]) -> ScriptedStrategy:
    return ScriptedStrategy(ScriptedStrategy.Params(), INSTS, script)


def rotation_bars(t0: datetime, btc: Sequence[float], eth: Sequence[float]) -> list[Bar]:
    return [flat(BTC, day(i, t0), p) for i, p in enumerate(btc)] + [
        flat(ETH, day(i, t0), p) for i, p in enumerate(eth)
    ]


T0 = datetime(2024, 1, 1, tzinfo=UTC)


def test_same_step_sell_then_buy_hand_numbers() -> None:
    # Step 0: buy 1 BTC (cash 100 -> 0 at step 1's open 100, lot @100). Step 1 close BTC 130:
    # rotate to ETH. Sale at step 2's open 130: gain 30, tax 9.36, TDS 1.30, withheld 10.66,
    # running cash 119.34.
    # The rebalancer sizes ETH (ref 100) with the same 10.66: k = 119.34/130, qty 1.193 (119.30).
    bars = rotation_bars(T0, [100, 130, 130], [100, 100, 100])
    bars[1] = oc(BTC, day(1, T0), 100, 130)
    out = taxed(bars, weights({BTC: 1.0}, {BTC: 0.0, ETH: 1.0}), cash=100.0)
    res = out.result
    assert [r.reason for r in res.orders if r.status == OrderStatus.REJECTED] == []
    assert [(f.symbol, f.side, f.qty) for f in res.fills[1:]] == [
        (BTC, Side.SELL, pytest.approx(1.0, abs=TOL)),
        (ETH, Side.BUY, pytest.approx(1.193, abs=TOL)),
    ]
    assert res.equity[-1].cash == pytest.approx(130 - 10.66 - 119.3, abs=TOL)
    assert res.equity[-1].cash >= 0.0
    assert res.equity[-1].tds_held == pytest.approx(1.30, abs=TOL)


def test_event_order_fill_disposal_tds_fill() -> None:
    bars = rotation_bars(T0, [100, 130, 130], [100, 100, 100])
    bars[1] = oc(BTC, day(1, T0), 100, 130)
    out = taxed(bars, weights({BTC: 1.0}, {BTC: 0.0, ETH: 1.0}), cash=100.0)
    assert out.log.seq[-4:] == [
        ("fill", "bt-rb-BTCUSDT-202401020000"),
        ("disposal", BTC),
        ("tds_withheld", BTC),
        ("fill", "bt-rb-ETHUSDT-202401020000"),
    ]
    disposal, withheld = out.result.taxes
    assert disposal.taxable_amount == pytest.approx(30.0, abs=TOL)
    assert disposal.tax == pytest.approx(9.36, abs=TOL)
    assert withheld.taxable_amount == pytest.approx(130.0, abs=TOL)
    assert withheld.tax == pytest.approx(1.30, abs=TOL)


def test_rebalancer_hand_numbers_through_the_engine() -> None:
    # Hold 1 BTC (lot @100); step 1 close BTC 150, ETH 10. Sell: gain 50, tax 15.60, TDS 1.50,
    # withheld 17.10. Budget 132.90, k = 0.886, ETH buy 13.29 (not 15). Both fill, cash 0.
    bars = rotation_bars(T0, [100, 150, 150], [10, 10, 10])
    bars[1] = oc(BTC, day(1, T0), 100, 150)
    out = taxed(bars, weights({BTC: 1.0}, {BTC: 0.0, ETH: 1.0}), cash=100.0)
    res = out.result
    assert [r for r in res.orders if r.status == OrderStatus.REJECTED] == []
    sell, buy_eth = res.fills[1], res.fills[2]
    assert (sell.symbol, sell.qty) == (BTC, pytest.approx(1.0, abs=TOL))
    assert (buy_eth.symbol, buy_eth.qty) == (ETH, pytest.approx(13.29, abs=TOL))
    assert res.equity[-1].cash == pytest.approx(0.0, abs=1e-9)
    assert res.taxes[0].tax == pytest.approx(15.60, abs=TOL)
    assert res.taxes[1].tax == pytest.approx(1.50, abs=TOL)


def test_tds_release_before_any_fill_of_the_first_step_after_year_end() -> None:
    t0 = datetime(2025, 3, 27, tzinfo=UTC)
    bars = [
        flat(BTC, day(0, t0), 100),
        flat(BTC, day(1, t0), 100),
        flat(BTC, day(2, t0), 130),
        flat(BTC, day(3, t0), 130),  # 2025-03-30: the sale fills at its open 130
        flat(BTC, day(4, t0), 130),  # 2025-03-31T00:00Z: before FY end (18:30Z)
        flat(BTC, day(5, t0), 130),  # 2025-04-01T00:00Z: release, then the ETH buy fills
    ] + [flat(ETH, day(i, t0), 50) for i in range(6)]
    script = {
        day(0, t0): [Order("b", BTC, Side.BUY, 1.0)],
        day(2, t0): [Order("s", BTC, Side.SELL, 1.0)],
        day(4, t0): [Order("e", ETH, Side.BUY, 1.0)],
    }
    insts = INSTS
    out = go(
        bars,
        ScriptedStrategy(ScriptedStrategy.Params(), insts, script),
        cash=1000.0,
        tax=IndiaVDA(),
        lots=FifoLotBook(),
    )
    res = out.result
    assert out.log.seq == [
        ("fill", "b"),
        ("fill", "s"),
        ("disposal", BTC),
        ("tds_withheld", BTC),
        ("tds_released", BTC),
        ("fill", "e"),
    ]
    withheld, released = res.taxes[1], res.taxes[2]
    assert withheld.tax == pytest.approx(1.30, abs=TOL)
    assert released.ts == day(5, t0)
    assert released.tax == pytest.approx(-1.30, abs=TOL)
    assert released.fy == 2024
    by_ts = {row.ts: row for row in res.equity}
    # 2025-03-30 and 03-31: held. 2025-04-01: released (cash +1.30, then 50 spent on ETH).
    assert by_ts[day(3, t0)].tds_held == pytest.approx(1.30, abs=TOL)
    assert by_ts[day(4, t0)].tds_held == pytest.approx(1.30, abs=TOL)
    assert by_ts[day(4, t0)].cash == pytest.approx(1000 - 100 + 130 - 9.36 - 1.30, abs=TOL)
    assert by_ts[day(5, t0)].tds_held == pytest.approx(0.0, abs=TOL)
    assert by_ts[day(5, t0)].cash == pytest.approx(1019.34 + 1.30 - 50, abs=TOL)


def test_close_at_end_loss_pays_no_tax_but_holds_tds() -> None:
    bars = rotation_bars(T0, [100, 100, 90], [50, 50, 50])
    cfg = EngineConfig(max_drawdown_kill=None, close_at_end=True)
    out = taxed(bars, scripted({T0: [Order("b", BTC, Side.BUY, 1.0)]}), cash=1000.0, config=cfg)
    res = out.result
    disposal, withheld = res.taxes
    assert disposal.kind == "disposal"
    assert disposal.tax == 0.0
    assert disposal.taxable_amount == pytest.approx(-10.0, abs=TOL)
    assert withheld.tax == pytest.approx(0.90, abs=TOL)
    last = res.equity[-1]
    assert last.tax_paid == 0.0
    assert last.tds_held == pytest.approx(0.90, abs=TOL)
    assert last.cash == pytest.approx(1000 - 100 + 90 - 0.90, abs=TOL)
    assert res.final_positions == ()


def test_result_taxes_and_snapshots_match_cumulative_events() -> None:
    t0 = datetime(2025, 3, 27, tzinfo=UTC)
    bars = [flat(BTC, day(i, t0), p) for i, p in enumerate([100, 100, 130, 130, 130, 130])]
    bars += [flat(ETH, day(i, t0), 50) for i in range(6)]
    script = {
        day(0, t0): [Order("b", BTC, Side.BUY, 2.0)],
        day(2, t0): [Order("s", BTC, Side.SELL, 1.0)],
    }
    cfg = EngineConfig(max_drawdown_kill=None, close_at_end=True)
    out = taxed(bars, scripted(script), cash=1000.0, config=cfg)
    res = out.result
    assert res.taxes == out.log.taxes()
    assert len(res.taxes) >= 5
    for row in res.equity:
        seen = [e for e in res.taxes if e.ts <= row.ts]
        paid = sum(e.tax for e in seen if e.kind == "disposal")
        held = sum(e.tax for e in seen if e.kind in ("tds_withheld", "tds_released"))
        assert row.tax_paid == pytest.approx(paid, abs=TOL)
        assert row.tds_held == pytest.approx(held, abs=TOL)


def test_tax_and_lots_must_come_together() -> None:
    bars = rotation_bars(T0, [100, 100], [50, 50])
    with pytest.raises(EngineError):
        go(bars, scripted({}), cash=100.0, tax=IndiaVDA(), lots=None)
    with pytest.raises(EngineError):
        go(bars, scripted({}), cash=100.0, tax=None, lots=FifoLotBook())


def test_perp_run_refuses_a_real_tax_model() -> None:
    perp = Instrument(
        "PUSDT", "PUSDT", InstrumentKind.PERP, "P", "USDT", 0.0, 0.001, 0.0, 0.01, 0.0002, 0.0005,
        20.0, 0.025,
    )  # fmt: skip
    bars = [flat("PUSDT", day(i, T0), 100) for i in range(2)]
    strat = ScriptedStrategy(ScriptedStrategy.Params(), (perp,), {})
    with pytest.raises(EngineError):
        go(bars, strat, cash=100.0, tax=IndiaVDA(), lots=FifoLotBook(), insts=(perp,))
    go(bars, strat, cash=100.0, tax=NoTax(), lots=FifoLotBook(), insts=(perp,))


def _mixed_run(tax: TaxModel | None) -> EngineResult:
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    bars = rotation_bars(t0, [100, 100, 150, 150, 120, 120], [10, 10, 10, 12, 12, 12])
    strat = weights({BTC: 1.0}, {BTC: 0.0, ETH: 1.0}, {BTC: 0.5, ETH: 0.5}, {BTC: 0.0})
    cfg = EngineConfig(max_drawdown_kill=None, rebalance_band=0.0, close_at_end=True)
    lots = None if tax is None else FifoLotBook()
    return go(bars, strat, cash=100.0, config=cfg, tax=tax, lots=lots).result


def test_no_tax_and_none_give_identical_results() -> None:
    a, b = _mixed_run(None), _mixed_run(NoTax())
    assert a == b
    assert a.taxes == ()
    assert b.taxes == ()


def test_determinism_with_india_vda() -> None:
    a, b = _mixed_run(IndiaVDA()), _mixed_run(IndiaVDA())
    assert a == b
    assert len(a.taxes) > 0


def test_drawdown_kill_counts_held_tds() -> None:
    # T076's bars and fills with max_drawdown_kill = 0.0007. Peak at d3 = 1049.80; d4 equity
    # 1049.01 + TDS 1.30 = 1050.31 is a new peak (without the TDS it is a 0.075% drawdown and
    # would trip). d5: 919.01 + 95 + 1.30 = 1015.31, drawdown 3.33%: killed at d5.
    t0 = datetime(2025, 3, 27, tzinfo=UTC)
    btc = [(100, 100), (100, 110), (120, 125), (130, 130), (100, 95), (90, 90)]
    bars = [oc(BTC, day(i, t0), o, c) for i, (o, c) in enumerate(btc)]
    insts = (spot("BTC", 0.001),)
    script = {
        day(0, t0): [Order("b", BTC, Side.BUY, 2.0)],
        day(2, t0): [Order("s", BTC, Side.SELL, 1.0)],
    }
    cfg = EngineConfig(max_drawdown_kill=0.0007, close_at_end=True)
    out = go(
        bars,
        ScriptedStrategy(ScriptedStrategy.Params(), insts, script),
        cash=1000.0,
        config=cfg,
        tax=IndiaVDA(),
        lots=FifoLotBook(),
        insts=insts,
    )
    res = out.result
    eq = {row.ts: row for row in res.equity}
    assert eq[day(2, t0)].equity == pytest.approx(1049.80, abs=1e-9)
    assert eq[day(3, t0)].equity == pytest.approx(1049.01, abs=1e-9)
    assert eq[day(3, t0)].tds_held == pytest.approx(1.30, abs=1e-9)
    assert eq[day(4, t0)].equity + eq[day(4, t0)].tds_held == pytest.approx(1015.31, abs=1e-9)
    assert res.killed_at == day(4, t0)
