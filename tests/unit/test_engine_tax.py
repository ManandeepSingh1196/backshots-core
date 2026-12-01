"""run_engine with a tax model (T071). Expected numbers are hand-computed.

BTC and ETH spot, fees 0, slippage 0, unless stated. Daily bars; `bar` is flat at its price.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from bt.core.errors import ConfigError, EngineError
from bt.core.events import EventLog, OrderRecord
from bt.core.tax import LotBook, TaxEvent, TaxModel, TaxYear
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
from bt.costs.tax import NoTax, load_tax_plugin
from bt.engine.loop import EngineConfig, EngineResult, _ReservingView, run_engine  # pyright: ignore[reportPrivateUsage]
from bt.execution.broker_sim import BrokerSim
from bt.execution.fees import VenueFees
from bt.execution.slippage import FixedBps
from bt.portfolio.lots import FifoLotBook
from bt.portfolio.portfolio import Portfolio
from bt.runs.frames import trades_frame
from bt.strategy.base import Strategy
from tests.support.memory_feed import MemoryFeed
from tests.support.scripted import ScriptedStrategy
from tests.support.target_weights import TestWeights, WeightsParams
from tests.support.tax_settings import per_disposal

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


class SpotOnlyTax(NoTax):
    """A tax model that satisfies TaxModel but has no on_liquidation (so it cannot run on perps)."""

    on_liquidation = None  # pyright: ignore[reportAssignmentType]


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
    return go(bars, strategy, cash=cash, config=config, tax=per_disposal(), lots=FifoLotBook())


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
    # rotate to ETH. Sale at step 2's open 130: gain 30, tax 9.36, withholding 1.30, withheld 10.66,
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
    assert res.equity[-1].withheld_held == pytest.approx(1.30, abs=TOL)


def test_event_order_fill_disposal_tds_fill() -> None:
    bars = rotation_bars(T0, [100, 130, 130], [100, 100, 100])
    bars[1] = oc(BTC, day(1, T0), 100, 130)
    out = taxed(bars, weights({BTC: 1.0}, {BTC: 0.0, ETH: 1.0}), cash=100.0)
    assert out.log.seq[-4:] == [
        ("fill", "bt-rb-BTCUSDT-202401020000"),
        ("disposal", BTC),
        ("withheld", BTC),
        ("fill", "bt-rb-ETHUSDT-202401020000"),
    ]
    disposal, withheld = out.result.taxes
    assert disposal.taxable_amount == pytest.approx(30.0, abs=TOL)
    assert disposal.tax == pytest.approx(9.36, abs=TOL)
    assert withheld.taxable_amount == pytest.approx(130.0, abs=TOL)
    assert withheld.tax == pytest.approx(1.30, abs=TOL)


def test_rebalancer_hand_numbers_through_the_engine() -> None:
    # Hold 1 BTC (lot @100); step 1 close BTC 150, ETH 10. Sell: gain 50, tax 15.60, withholding
    # 1.50,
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


def test_calendar_year_withholding_released_at_the_first_bar_after_1_january_utc() -> None:
    # Default tax year (1 January, UTC). Buy 1 @100, sell 1 @130 at the open of 2024-12-31:
    # gain 30, tax 30 * 0.30 * 1.04 = 9.36, withholding 1% of 130 = 1.30 (tax year 2024).
    # 2024-12-31 is still held; the first bar at or after 2025-01-01T00:00Z releases it, and
    # that bar's ETH buy fills after the release.
    t0 = datetime(2024, 12, 28, tzinfo=UTC)
    bars = [
        flat(BTC, day(0, t0), 100),
        flat(BTC, day(1, t0), 100),
        flat(BTC, day(2, t0), 130),
        flat(BTC, day(3, t0), 130),  # 2024-12-31: the sale fills at its open 130
        flat(BTC, day(4, t0), 130),  # 2025-01-01T00:00Z: release, then the ETH buy fills
        flat(BTC, day(5, t0), 130),
    ] + [flat(ETH, day(i, t0), 50) for i in range(6)]
    script = {
        day(0, t0): [Order("b", BTC, Side.BUY, 1.0)],
        day(2, t0): [Order("s", BTC, Side.SELL, 1.0)],
        day(3, t0): [Order("e", ETH, Side.BUY, 1.0)],
    }
    out = go(
        bars,
        ScriptedStrategy(ScriptedStrategy.Params(), INSTS, script),
        cash=1000.0,
        tax=per_disposal(tax_year=TaxYear()),
        lots=FifoLotBook(),
    )
    assert out.log.seq == [
        ("fill", "b"),
        ("fill", "s"),
        ("disposal", BTC),
        ("withheld", BTC),
        ("withholding_released", BTC),
        ("fill", "e"),
    ]
    disposal, withheld, released = out.result.taxes
    assert disposal.tax == pytest.approx(9.36, abs=TOL)
    assert disposal.tax_year == 2024
    assert withheld.tax == pytest.approx(1.30, abs=TOL)
    assert released.ts == day(4, t0)
    assert released.tax == pytest.approx(-1.30, abs=TOL)
    assert released.tax_year == 2024
    by_ts = {row.ts: row for row in out.result.equity}
    assert by_ts[day(3, t0)].withheld_held == pytest.approx(1.30, abs=TOL)
    assert by_ts[day(3, t0)].cash == pytest.approx(1000 - 100 + 130 - 9.36 - 1.30, abs=TOL)
    assert by_ts[day(4, t0)].withheld_held == pytest.approx(0.0, abs=TOL)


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
        tax=per_disposal(),
        lots=FifoLotBook(),
    )
    res = out.result
    assert out.log.seq == [
        ("fill", "b"),
        ("fill", "s"),
        ("disposal", BTC),
        ("withheld", BTC),
        ("withholding_released", BTC),
        ("fill", "e"),
    ]
    withheld, released = res.taxes[1], res.taxes[2]
    assert withheld.tax == pytest.approx(1.30, abs=TOL)
    assert released.ts == day(5, t0)
    assert released.tax == pytest.approx(-1.30, abs=TOL)
    assert released.tax_year == 2024
    by_ts = {row.ts: row for row in res.equity}
    # 2025-03-30 and 03-31: held. 2025-04-01: released (cash +1.30, then 50 spent on ETH).
    assert by_ts[day(3, t0)].withheld_held == pytest.approx(1.30, abs=TOL)
    assert by_ts[day(4, t0)].withheld_held == pytest.approx(1.30, abs=TOL)
    assert by_ts[day(4, t0)].cash == pytest.approx(1000 - 100 + 130 - 9.36 - 1.30, abs=TOL)
    assert by_ts[day(5, t0)].withheld_held == pytest.approx(0.0, abs=TOL)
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
    assert last.withheld_held == pytest.approx(0.90, abs=TOL)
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
    # Hand numbers: each sale of 1 @130 against cost 100 has gain 30, tax 30 * 0.312 = 9.36 and
    # withholding 1% of 130 = 1.30. The first (2025-03-30, tax year 2024) is released at the
    # 2025-04-01 step, where the close-at-end sale (tax year 2025) withholds 1.30 again.
    by_ts = {row.ts: row for row in res.equity}
    first, last = by_ts[day(3, t0)], by_ts[day(5, t0)]
    assert first.tax_paid == pytest.approx(9.36, abs=TOL)
    assert first.withheld_held == pytest.approx(1.30, abs=TOL)
    assert last.tax_paid == pytest.approx(18.72, abs=TOL)
    assert last.withheld_held == pytest.approx(1.30, abs=TOL)
    for row in res.equity:
        seen = [e for e in res.taxes if e.ts <= row.ts]
        paid = sum(e.tax for e in seen if e.kind == "disposal")
        held = sum(e.tax for e in seen if e.kind in ("withheld", "withholding_released"))
        assert row.tax_paid == pytest.approx(paid, abs=TOL)
        assert row.withheld_held == pytest.approx(held, abs=TOL)


def test_tax_and_lots_must_come_together() -> None:
    bars = rotation_bars(T0, [100, 100], [50, 50])
    with pytest.raises(EngineError):
        go(bars, scripted({}), cash=100.0, tax=per_disposal(), lots=None)
    with pytest.raises(EngineError):
        go(bars, scripted({}), cash=100.0, tax=None, lots=FifoLotBook())


def test_perp_run_needs_a_perp_tax_model() -> None:
    perp = Instrument(
        "PUSDT", "PUSDT", InstrumentKind.PERP, "P", "USDT", 0.0, 0.001, 0.0, 0.01, 0.0002, 0.0005,
        20.0, 0.025,
    )  # fmt: skip
    bars = [flat("PUSDT", day(i, T0), 100) for i in range(2)]
    strat = ScriptedStrategy(ScriptedStrategy.Params(), (perp,), {})
    with pytest.raises(EngineError, match="on_liquidation"):
        go(bars, strat, cash=100.0, tax=SpotOnlyTax(), lots=FifoLotBook(), insts=(perp,))
    go(bars, strat, cash=100.0, tax=per_disposal(), lots=FifoLotBook(), insts=(perp,))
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


def test_determinism_with_per_disposal() -> None:
    a, b = _mixed_run(per_disposal()), _mixed_run(per_disposal())
    assert a == b
    assert len(a.taxes) > 0


def test_drawdown_kill_counts_held_tds() -> None:
    # T076's bars and fills with max_drawdown_kill = 0.0007. Peak at d3 = 1049.80; d4 equity
    # 1049.01 + withholding 1.30 = 1050.31 is a new peak (without the withholding it is a 0.075%
    # drawdown and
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
        tax=per_disposal(),
        lots=FifoLotBook(),
        insts=insts,
    )
    res = out.result
    eq = {row.ts: row for row in res.equity}
    assert eq[day(2, t0)].equity == pytest.approx(1049.80, abs=1e-9)
    assert eq[day(3, t0)].equity == pytest.approx(1049.01, abs=1e-9)
    assert eq[day(3, t0)].withheld_held == pytest.approx(1.30, abs=1e-9)
    assert eq[day(4, t0)].equity + eq[day(4, t0)].withheld_held == pytest.approx(1015.31, abs=1e-9)
    assert res.killed_at == day(4, t0)


# --- perps (T095) -------------------------------------------------------------------------
PP = Instrument(
    "PUSDT", "PUSDT", InstrumentKind.PERP, "P", "USDT", 0.001, 0.001, 5.0, 0.01, 0.0, 0.0,
    20.0, 0.05,
)  # fmt: skip


def dd(i: int) -> datetime:
    """Bar i, 1-based: dd(1) is 2024-01-01."""
    return day(i - 1, T0)


PERP_CFG = EngineConfig(
    max_drawdown_kill=None, rebalance_band=0.0, buy_buffer=0.0, close_at_end=True
)


def pbar(
    i: int, o: float, h: float | None = None, lo: float | None = None, c: float | None = None
) -> Bar:
    close = o if c is None else c
    return Bar("PUSDT", dd(i), o, o if h is None else h, o if lo is None else lo, close, 1.0, 1.0)


def perp_run(
    bars: Sequence[Bar],
    script: Mapping[datetime, Sequence[Order]],
    tax: TaxModel,
    *,
    cash: float = 1000.0,
    leverage: float = 2.0,
    funding: Sequence[FundingEvent] = (),
    strategy: Strategy | None = None,
    config: EngineConfig = PERP_CFG,
) -> Out:
    log = SeqLog()
    pf = Portfolio(cash, (PP,), margin_leverage=leverage)
    lots = FifoLotBook()
    broker = BrokerSim((PP,), VenueFees(), FixedBps(0), pf.view(), log, tax=tax, lots=lots)
    strat = strategy or ScriptedStrategy(ScriptedStrategy.Params(), (PP,), script)
    feed = MemoryFeed((PP,), bars, funding)
    return Out(run_engine(strat, feed, broker, pf, log, config, tax=tax, lots=lots), log)


def mkt(oid: str, side: Side, qty: float) -> Order:
    return Order(oid, "PUSDT", side, qty, OrderType.MARKET)


def test_perp_close_is_taxed_at_the_next_open_and_after_the_fill() -> None:
    # Buy 1 @100 (fills d2), sell 1 @120 (fills d4): gain 20, tax 6.24; cash 1000 + 20 - 6.24.
    bars = [pbar(1, 100), pbar(2, 100), pbar(3, 110), pbar(4, 120), pbar(5, 120)]
    script = {dd(1): [mkt("b", Side.BUY, 1.0)], dd(3): [mkt("s", Side.SELL, 1.0)]}
    out = perp_run(bars, script, per_disposal())
    (disposal,) = out.result.taxes
    assert disposal.taxable_amount == pytest.approx(20.0, abs=TOL)
    assert disposal.tax == pytest.approx(6.24, abs=TOL)
    assert out.log.seq[-2:] == [("fill", "s"), ("disposal", "PUSDT")]
    assert out.result.equity[-1].cash == pytest.approx(1013.76, abs=TOL)
    assert out.result.equity[-1].tax_paid == pytest.approx(6.24, abs=TOL)


def test_perp_close_at_end_is_taxed_too() -> None:
    bars = [pbar(1, 100), pbar(2, 100), pbar(3, 90)]
    out = perp_run(
        bars, {dd(1): [mkt("b", Side.BUY, 1.0)]}, per_disposal(perp_withholding_rate=0.01)
    )
    d1, w = out.result.taxes
    assert (d1.kind, d1.taxable_amount, d1.tax) == ("disposal", pytest.approx(-10.0), 0.0)
    assert w.kind == "withheld"
    assert w.tax == pytest.approx(0.9, abs=TOL)
    assert out.result.equity[-1].withheld_held == pytest.approx(0.9, abs=TOL)


def test_perp_funding_received_is_taxed_and_paid_is_not_through_the_engine() -> None:
    # Long 1 from d2 (open 100, closes at 100). d2 mark 100: events at d3 00:00 (rate +0.001
    # pays 0.1) and d4 00:00 (rate -0.002 receives 0.2). Tax only on the received 0.2.
    bars = [pbar(i, 100) for i in range(1, 6)]
    fund = [FundingEvent("PUSDT", dd(3), 0.001), FundingEvent("PUSDT", dd(4), -0.002)]
    script = {dd(1): [mkt("b", Side.BUY, 1.0)]}
    out = perp_run(bars, script, per_disposal(), funding=fund)
    kinds = [(e.kind, e.tax) for e in out.result.taxes]
    assert kinds[0] == ("funding", pytest.approx(0.312 * 0.2, abs=TOL))
    assert [k for k, _ in kinds] == ["funding", "disposal"]
    assert out.result.taxes[0].ts == dd(4)
    assert out.result.taxes[0].taxable_amount == pytest.approx(0.2, abs=TOL)
    off = perp_run(bars, script, per_disposal(funding_taxable=False), funding=fund)
    assert [e.kind for e in off.result.taxes] == ["disposal"]
    none = perp_run(bars, script, NoTax(), funding=fund)
    assert none.result.taxes == ()


def test_perp_liquidation_calls_on_liquidation() -> None:
    # Buy 1 @100 (leverage 2, posted 50): liq price 52.6316; d3 low 50 liquidates at 50.
    bars = [pbar(1, 100), pbar(2, 100), pbar(3, 100, 100, 50, 60), pbar(4, 60)]
    script = {dd(1): [mkt("b", Side.BUY, 1.0)]}
    out = perp_run(bars, script, per_disposal(perp_withholding_rate=0.01))
    res = out.result
    assert res.liquidated
    disposal, withheld = res.taxes
    assert disposal.taxable_amount == pytest.approx(-50.0, abs=TOL)
    assert disposal.tax == 0.0
    assert withheld.taxable_amount == pytest.approx(50.0, abs=TOL)
    assert withheld.tax == pytest.approx(0.5, abs=TOL)
    assert out.log.seq.index(("disposal", "PUSDT")) > out.log.seq.index(("fill", "b"))
    assert res.equity[-1].cash == pytest.approx(950.0 - 0.5, abs=TOL)


def test_perp_run_with_a_plugin_calls_on_liquidation() -> None:
    plugin = load_tax_plugin("tests.support.tax_plugin:flat_tax", {"rate": 0.1})
    bars = [pbar(1, 100), pbar(2, 100), pbar(3, 100, 100, 50, 60), pbar(4, 60)]
    out = perp_run(bars, {dd(1): [mkt("b", Side.BUY, 1.0)]}, plugin)
    assert out.result.liquidated
    assert out.result.taxes == ()


def _flip(cash: float, rate: float) -> tuple[list[Fill], list[OrderRecord], Portfolio]:
    """Hold long 1 @100 (leverage 1); one SELL 2 @130 closes it and opens a short 1."""
    log = SeqLog()
    pf = Portfolio(cash, (PP,), margin_leverage=1.0)
    tax, lots = per_disposal(perp_withholding_rate=rate), FifoLotBook()
    broker = BrokerSim((PP,), VenueFees(), FixedBps(0), pf.view(), log, tax=tax, lots=lots)
    feed = MemoryFeed((PP,), [pbar(1, 100), pbar(2, 100), pbar(3, 130), pbar(4, 130)])
    fills: list[Fill] = []
    for i, step in enumerate(feed.steps()):
        for f in broker.process(step):
            pf.apply_fill(f)
            for e in tax.on_fill(f, lots, PP):
                pf.apply_tax(e)
            fills.append(f)
        pf.mark(step.ts, {"PUSDT": step.bars["PUSDT"].close})
        if i == 0:
            broker.submit([mkt("b", Side.BUY, 1.0)])
        if i == 1:
            broker.submit([mkt("flip", Side.SELL, 2.0)])
    return fills, list(log.orders()), pf


def test_perp_flip_open_half_cannot_spend_the_close_halfs_tax() -> None:
    # Close 1 @130: gain 30, tax 9.36. Cash 100 leaves 130 free after the close, exactly the
    # short's margin, so the tax is unaffordable and the flip is rejected; 109.36 affords it.
    fills, orders, _ = _flip(100.0, 0.0)
    assert [f.order_id for f in fills] == ["b"]
    assert [r.reason for r in orders if r.status == OrderStatus.REJECTED] == [
        "insufficient_margin_at_fill"
    ]
    fills, orders, pf = _flip(109.36, 0.0)
    assert [f.order_id for f in fills] == ["b", "flip"]
    assert pf.available_cash == pytest.approx(0.0, abs=TOL)
    # withholding counts too: 1% of the closed 130 is 1.30 more
    fills, _, _ = _flip(109.36, 0.01)
    assert [f.order_id for f in fills] == ["b"]
    fills, _, pf = _flip(110.66, 0.01)
    assert [f.order_id for f in fills] == ["b", "flip"]
    assert pf.available_cash == pytest.approx(0.0, abs=TOL)


def _same_step(cash: float, qty: float) -> tuple[list[Fill], list[OrderRecord], Portfolio]:
    """Hold long 1 @100 (leverage 1); next step both close it @130 and open `qty` @130."""
    log = SeqLog()
    pf = Portfolio(cash, (PP,), margin_leverage=1.0)
    tax, lots = per_disposal(), FifoLotBook()
    broker = BrokerSim((PP,), VenueFees(), FixedBps(0), pf.view(), log, tax=tax, lots=lots)
    feed = MemoryFeed((PP,), [pbar(1, 100), pbar(2, 100), pbar(3, 130), pbar(4, 130)])
    fills: list[Fill] = []
    for i, step in enumerate(feed.steps()):
        for f in broker.process(step):
            pf.apply_fill(f)  # never raises: the broker withheld the tax first
            for e in tax.on_fill(f, lots, PP):
                pf.apply_tax(e)
            fills.append(f)
        pf.mark(step.ts, {"PUSDT": step.bars["PUSDT"].close})
        if i == 0:
            broker.submit([mkt("b", Side.BUY, 1.0)])
        if i == 1:
            broker.submit([mkt("close", Side.SELL, 1.0), mkt("open", Side.BUY, qty)])
    return fills, list(log.orders()), pf


def test_perp_same_step_close_then_open_cannot_spend_the_withheld_tax() -> None:
    # Close 1 @130 releases 100 margin and 30 gain, tax 9.36: wallet after = cash + 20.64.
    # Opening 1 @130 at leverage 1 needs 130, so cash must be >= 109.36 to afford it.
    fills, orders, pf = _same_step(100.0, 1.0)
    assert [f.order_id for f in fills] == ["b", "close"]
    rejected = [r.reason for r in orders if r.status == OrderStatus.REJECTED]
    assert rejected == ["insufficient_margin_at_fill"]
    assert pf.cash == pytest.approx(100.0 + 30.0 - 9.36, abs=TOL)

    fills, orders, pf = _same_step(109.35, 1.0)  # a cent short of exact
    assert [r.reason for r in orders if r.status == OrderStatus.REJECTED] == [
        "insufficient_margin_at_fill"
    ]
    fills, orders, pf = _same_step(109.36, 1.0)  # exact: accepted, wallet keeps exactly 0 free
    assert [f.order_id for f in fills] == ["b", "close", "open"]
    assert [r for r in orders if r.status == OrderStatus.REJECTED] == []
    assert pf.available_cash == pytest.approx(0.0, abs=TOL)
    fills, orders, pf = _same_step(110.36, 1.0)  # one unit of slack
    assert [f.order_id for f in fills] == ["b", "close", "open"]
    assert pf.available_cash == pytest.approx(1.0, abs=TOL)


def test_perp_reserving_view_credits_a_close_net_of_withholding_on_the_closing_qty() -> None:
    pf = Portfolio(1000.0, (PP,), margin_leverage=1.0)
    pf.apply_fill(Fill("b", "PUSDT", dd(1), Side.BUY, 10.0, 100.0, 0.0, 0.0, False))
    pf.mark(dd(2), {"PUSDT": 130.0})
    calls: list[tuple[str, float, float, float]] = []

    def withholding(sym: str, qty: float, price: float, skip: float) -> float:
        calls.append((sym, qty, price, skip))
        return 50.0

    view = _ReservingView(pf.view(), {"PUSDT": PP}, {"PUSDT": 130.0}, withholding)
    close = mkt("c1", Side.SELL, 4.0)
    view.reserve(close)
    view.credit_sale(close, 0.0)
    # closing 4 of 10: margin 400 released + gain 4 * 30 = 120, less the 50 withheld
    assert view.available_cash == pytest.approx(0.0 + 400.0 + 120.0 - 50.0, abs=TOL)
    flip = mkt("c2", Side.SELL, 8.0)  # closes the remaining 6, opens 2 short: closing qty only
    view.reserve(flip)
    view.credit_sale(flip, 0.0)
    assert calls == [("PUSDT", 4.0, 130.0, 0.0), ("PUSDT", 6.0, 130.0, 4.0)]


def test_perp_target_weights_run_with_tax_has_no_rejected_orders() -> None:
    bars = [pbar(1, 100), pbar(2, 100), pbar(3, 130), pbar(4, 130), pbar(5, 130)]
    targets = [{"PUSDT": 1.0}, {"PUSDT": 1.0}, {"PUSDT": 0.0}]
    strat = TestWeights(WeightsParams(targets=targets), (PP,))
    out = perp_run(bars, {}, per_disposal(perp_withholding_rate=0.01), leverage=1.0, strategy=strat)
    res = out.result
    assert [r.reason for r in res.orders if r.status == OrderStatus.REJECTED] == []
    assert [e.kind for e in res.taxes] == ["disposal", "withheld"]
    assert res.taxes[0].tax == pytest.approx(0.312 * 300.0, abs=TOL)
    assert res.taxes[1].tax == pytest.approx(0.01 * 1300.0, abs=TOL)
    assert res.equity[-1].cash == pytest.approx(1300.0 - 93.6 - 13.0, abs=TOL)


def _tds_run(
    cash: float, bars: Sequence[Bar], rate: float, script: Mapping[datetime, Sequence[Order]]
) -> Out:
    return perp_run(bars, script, per_disposal(perp_withholding_rate=rate), cash=cash)


def test_perp_liquidation_tds_is_capped_at_the_cash_left() -> None:
    # cash 100, leverage 2, BUY 2 @100 posts 100; liquidation at 50 loses it all: cash 0.
    # withholding due 0.01 * 2 * 50 = 1.0 cannot be withheld: it is capped at 0 and logged, no
    # crash.
    bars = [pbar(1, 100), pbar(2, 100), pbar(3, 100, 100, 50, 60), pbar(4, 60)]
    out = _tds_run(100.0, bars, 0.01, {dd(1): [mkt("b", Side.BUY, 2.0)]})
    res = out.result
    assert res.liquidated
    disposal, withheld = res.taxes
    assert disposal.taxable_amount == pytest.approx(-100.0, abs=TOL)
    assert withheld.taxable_amount == pytest.approx(100.0, abs=TOL)
    assert withheld.tax == pytest.approx(0.0, abs=TOL)
    assert res.equity[-1].cash == pytest.approx(0.0, abs=TOL)
    assert res.equity[-1].withheld_held == pytest.approx(0.0, abs=TOL)
    (msg,) = [m for m in res.messages if m.message == "withholding_shortfall"]
    assert dict(msg.fields)["due"] == pytest.approx(1.0, abs=TOL)


def test_perp_close_near_liquidation_with_tds_is_accepted_and_capped() -> None:
    # BUY 2 @100 (cash 100, leverage 2, liq price 52.63), SELL 2 @53: realised -94, wallet 6.
    # withholding due 0.1 * 106 = 10.6 > 6: the close is accepted, the withholding is capped at 6.
    bars = [pbar(1, 100), pbar(2, 100), pbar(3, 53), pbar(4, 53)]
    script = {dd(1): [mkt("b", Side.BUY, 2.0)], dd(3): [mkt("s", Side.SELL, 2.0)]}
    out = _tds_run(100.0, bars, 0.1, script)
    res = out.result
    assert [r for r in res.orders if r.status == OrderStatus.REJECTED] == []
    assert [f.order_id for f in res.fills] == ["b", "s"]
    withheld = [e for e in res.taxes if e.kind == "withheld"]
    assert [e.tax for e in withheld] == [pytest.approx(6.0, abs=TOL)]
    assert res.equity[-1].cash == pytest.approx(0.0, abs=TOL)
    # at 0.01 nothing is capped
    ok = _tds_run(100.0, bars, 0.01, script)
    assert ok.result.equity[-1].withheld_held == pytest.approx(1.06, abs=TOL)


def test_perp_withholding_shortfall_is_not_released_at_fy_end() -> None:
    # Liquidated on 2024-03-31 (FY 2023) with withholding 1.0 due and 0 cash: nothing is held, so
    # the
    # model's release at the 2024-04-01 step (1.0) is netted to nothing and does not raise.
    d0 = datetime(2024, 3, 29, tzinfo=UTC)
    ohlc = [(100, 100, 100, 100), (100, 100, 100, 100), (100, 100, 50, 60), (60,) * 4, (60,) * 4]
    bars = [
        Bar("PUSDT", d0 + timedelta(days=i), o, h, lo, c, 1.0, 1.0)
        for i, (o, h, lo, c) in enumerate(ohlc)
    ]
    out = perp_run(
        bars, {d0: [mkt("b", Side.BUY, 2.0)]}, per_disposal(perp_withholding_rate=0.01), cash=100.0
    )
    res = out.result
    assert res.liquidated
    assert [e.kind for e in res.taxes] == ["disposal", "withheld"]  # no release event
    assert res.equity[-1].withheld_held == pytest.approx(0.0, abs=TOL)
    assert res.equity[-1].cash == pytest.approx(0.0, abs=TOL)


def test_untagged_plugin_withholding_shortfall_nets_a_release_in_the_next_calendar_year() -> None:
    # The plugin labels no event, so the shortfall and its release match on the same (None) label
    # although they fall in different calendar years. BUY 2 @100 on cash 100 (leverage 2 posts
    # 100); SELL 2 @53 on 2024-12-30: realised -94, wallet 6. Withholding due 0.1 * 2 * 53 =
    # 10.6, only 6 can be paid, shortfall 4.6. On 2025-01-01 the model releases 10.6; the engine
    # releases 10.6 - 4.6 = 6, so the wallet ends with the 6 back and nothing is held.
    d0 = datetime(2024, 12, 27, tzinfo=UTC)
    prices = [100, 100, 100, 53, 53, 53, 53]  # 12-27 .. 2025-01-02
    bars = [
        Bar("PUSDT", d0 + timedelta(days=i), p, p, p, p, 1.0, 1.0) for i, p in enumerate(prices)
    ]
    model = load_tax_plugin("tests.support.tax_plugin:untagged_perp_withholding", {"rate": 0.1})
    script = {d0: [mkt("b", Side.BUY, 2.0)], d0 + timedelta(days=2): [mkt("s", Side.SELL, 2.0)]}
    res = perp_run(bars, script, model, cash=100.0).result
    assert [e.kind for e in res.taxes] == ["disposal", "withheld", "withholding_released"]
    withheld, released = res.taxes[1], res.taxes[2]
    assert withheld.tax == pytest.approx(6.0, abs=TOL)
    assert released.ts == d0 + timedelta(days=5)
    assert released.tax == pytest.approx(-6.0, abs=TOL)
    assert [e.tax_year for e in res.taxes] == [2024, 2024, 2025]  # labelled for the record
    by_ts = {row.ts: row for row in res.equity}
    assert by_ts[d0 + timedelta(days=4)].withheld_held == pytest.approx(6.0, abs=TOL)
    assert res.equity[-1].withheld_held == pytest.approx(0.0, abs=TOL)
    assert res.equity[-1].cash == pytest.approx(6.0, abs=TOL)


def _seq(out: Out, day_ts: datetime) -> list[tuple[str, str]]:
    t = trades_frame(out.result).filter(pl.col("ts") == day_ts)
    return [(e, tag) for e, tag in zip(t["event"].to_list(), t["tag"].to_list(), strict=True)]


def test_perp_trades_frame_puts_a_buy_close_disposal_behind_its_own_fill() -> None:
    bars = [pbar(i, 100 if i < 4 else 90) for i in range(1, 6)]
    script = {
        dd(1): [mkt("s", Side.SELL, 1.0)],
        dd(3): [mkt("c", Side.BUY, 1.0), mkt("o", Side.BUY, 1.0)],
    }
    out = perp_run(bars, script, per_disposal(perp_withholding_rate=0.01))
    assert [f.order_id for f in out.result.fills[:3]] == ["s", "c", "o"]
    assert _seq(out, dd(4)) == [
        ("fill", ""),
        ("tax", "disposal"),
        ("tax", "withheld"),
        ("fill", ""),
    ]


def test_perp_trades_frame_orders_liquidation_and_funding_tax_rows_with_their_source() -> None:
    bars = [pbar(1, 100), pbar(2, 100), pbar(3, 100, 100, 50, 60), pbar(4, 60)]
    out = perp_run(
        bars, {dd(1): [mkt("b", Side.BUY, 1.0)]}, per_disposal(perp_withholding_rate=0.01)
    )
    assert _seq(out, dd(3)) == [
        ("liquidation", "liquidation"),
        ("tax", "disposal"),
        ("tax", "withheld"),
    ]
    bars = [pbar(i, 100) for i in range(1, 5)]
    fund = [FundingEvent("PUSDT", dd(3), -0.002)]
    out = perp_run(bars, {dd(1): [mkt("b", Side.BUY, 1.0)]}, per_disposal(), funding=fund)
    assert _seq(out, dd(3)) == [("funding", "funding"), ("tax", "funding")]


# --- deferred tax and tax payable (T105) --------------------------------------------------
OPEN_CFG = EngineConfig(
    max_drawdown_kill=None, rebalance_band=0.0, buy_buffer=0.0, close_at_end=False
)


def test_spot_open_position_deferred_tax_hand_numbers() -> None:
    # Buy 2 @100 (fills d2 open), last close 150: G = 2 x 50 = 100, deferred 0.312 x 100.
    bars = rotation_bars(T0, [100, 100, 150], [50, 50, 50])
    script = {T0: [Order("b", BTC, Side.BUY, 2.0)]}
    out = taxed(bars, scripted(script), cash=1000.0)
    res = out.result
    assert res.deferred_tax == pytest.approx(31.2, abs=TOL)
    last = res.equity[-1]
    assert last.equity == pytest.approx(1000 - 200 + 300, abs=TOL)  # mark-to-market 1100
    assert last.equity - res.deferred_tax == pytest.approx(1068.8, abs=TOL)
    assert len(res.final_positions) == 1  # nothing was sold, no tax event
    assert res.taxes == ()


def test_two_symbols_gain_and_loss_do_not_offset() -> None:
    bars = rotation_bars(T0, [100, 100, 150], [100, 100, 60])
    script = {T0: [Order("a", BTC, Side.BUY, 2.0), Order("b", ETH, Side.BUY, 1.0)]}
    res = taxed(bars, scripted(script), cash=1000.0).result
    assert res.deferred_tax == pytest.approx(0.312 * 100.0, abs=TOL)  # BTC +100, ETH -40


def test_close_at_end_true_has_zero_deferred_tax() -> None:
    bars = rotation_bars(T0, [100, 100, 150], [50, 50, 50])
    cfg = EngineConfig(max_drawdown_kill=None, close_at_end=True)
    res = taxed(bars, scripted({T0: [Order("b", BTC, Side.BUY, 2.0)]}), cash=1000.0, config=cfg)
    assert res.result.deferred_tax == 0.0


def test_no_tax_model_has_zero_deferred_tax() -> None:
    bars = rotation_bars(T0, [100, 100, 150], [50, 50, 50])
    res = go(bars, scripted({T0: [Order("b", BTC, Side.BUY, 2.0)]}), cash=1000.0).result
    assert res.deferred_tax == 0.0
    res = go(
        bars,
        scripted({T0: [Order("b", BTC, Side.BUY, 2.0)]}),
        cash=1000.0,
        tax=NoTax(),
        lots=FifoLotBook(),
    ).result
    assert res.deferred_tax == 0.0


def test_perp_short_deferred_tax() -> None:
    # Short 1 @110 (fills at d2 open), last close 100: gain 10, deferred 0.312 x 10.
    bars = [pbar(1, 110), pbar(2, 110), pbar(3, 100)]
    script = {dd(1): [mkt("s", Side.SELL, 1.0)]}
    out = perp_run(bars, script, per_disposal(), config=OPEN_CFG)
    assert out.result.deferred_tax == pytest.approx(3.12, abs=TOL)


def test_plugin_without_deferred_tax_is_a_config_error_only_when_positions_stay_open() -> None:
    target = "tests.support.tax_plugin:flat_tax_no_deferred"
    bars = rotation_bars(T0, [100, 100, 150], [50, 50, 50])
    strat = scripted({T0: [Order("b", BTC, Side.BUY, 2.0)]})
    with pytest.raises(ConfigError, match=target) as err:
        go(
            bars,
            strat,
            cash=1000.0,
            tax=load_tax_plugin(target, {"rate": 0.3}),
            lots=FifoLotBook(),
        )
    assert "close_at_end = true" in str(err.value)
    closing = EngineConfig(max_drawdown_kill=None, close_at_end=True)
    go(
        bars,
        scripted({T0: [Order("b", BTC, Side.BUY, 2.0)]}),
        cash=1000.0,
        config=closing,
        tax=load_tax_plugin(target, {"rate": 0.3}),
        lots=FifoLotBook(),
    )


def test_plugin_with_deferred_tax_runs() -> None:
    target = "tests.support.tax_plugin:flat_tax"
    bars = rotation_bars(T0, [100, 100, 150], [50, 50, 50])
    res = go(
        bars,
        scripted({T0: [Order("b", BTC, Side.BUY, 2.0)]}),
        cash=1000.0,
        tax=load_tax_plugin(target, {"rate": 0.3}),
        lots=FifoLotBook(),
    ).result
    assert res.deferred_tax == pytest.approx(30.0, abs=TOL)


def test_perp_tax_payable_repro_through_the_engine() -> None:
    # initial 1100, leverage 10: buy 10 @100, buy 10 @1000, sell 10 @550 (FIFO tax 1404 > the 550
    # margin released): payable 854, logged once, tax_paid 1404, the run does not abort.
    bars = [pbar(1, 100), pbar(2, 100), pbar(3, 1000), pbar(4, 550), pbar(5, 550)]
    script = {
        dd(1): [mkt("b1", Side.BUY, 10.0)],
        dd(2): [mkt("b2", Side.BUY, 10.0)],
        dd(3): [mkt("s1", Side.SELL, 10.0)],
    }
    out = perp_run(bars, script, per_disposal(withholding_rate=0.0), cash=1100.0, leverage=10.0)
    last = out.result.equity[-1]
    # the remaining 10 @550 is closed at the end at 550: FIFO loss (550-1000) x 10, no tax
    assert last.tax_paid == pytest.approx(1404.0, abs=TOL)
    assert last.tax_payable == pytest.approx(854.0 - 550.0, abs=TOL)
    notes = [m for m in out.result.messages if m.message == "tax_payable"]
    assert len(notes) == 1
    assert dict(notes[0].fields)["amount"] == pytest.approx(854.0, abs=TOL)
    assert dict(notes[0].fields)["symbol"] == "PUSDT"


def test_perp_tds_never_pushes_available_cash_below_zero() -> None:
    # The tax-payable repro with perp withholding on: withholding is capped at available cash, not
    # wallet cash.
    bars = [pbar(1, 100), pbar(2, 100), pbar(3, 1000), pbar(4, 550), pbar(5, 550)]
    script = {
        dd(1): [mkt("b1", Side.BUY, 10.0)],
        dd(2): [mkt("b2", Side.BUY, 10.0)],
        dd(3): [mkt("s1", Side.SELL, 10.0)],
    }
    pf = Portfolio(1100.0, (PP,), margin_leverage=10.0)
    tax, lots = per_disposal(perp_withholding_rate=0.01), FifoLotBook()
    strat = ScriptedStrategy(ScriptedStrategy.Params(), (PP,), script)
    seen: list[float] = []

    class Watch(EventLog):
        def record_equity(self, snap: object) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]
            seen.append(pf.available_cash)
            super().record_equity(snap)  # pyright: ignore[reportArgumentType]

    watch = Watch()
    broker = BrokerSim((PP,), VenueFees(), FixedBps(0), pf.view(), watch, tax=tax, lots=lots)
    run_engine(strat, MemoryFeed((PP,), bars), broker, pf, watch, PERP_CFG, tax=tax, lots=lots)
    assert seen
    assert min(seen) >= -1e-6
    assert pf.available_cash >= -1e-6
