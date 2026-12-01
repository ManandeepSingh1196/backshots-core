"""M8 exit check: per_disposal tax through the engine, every number worked out by hand (T076).

BTCUSDT spot, fee 0.001 both ways, no slippage, 1000 USDT, daily bars (ts = open):

    step  date        open  close  strategy decides
    d1    2025-03-27  100   100    market buy 2   -> fills d2 open 100
    d2    2025-03-28  100   110
    d3    2025-03-29  120   125    market sell 1  -> fills d4 open 130
    d4    2025-03-30  130   130
    d5    2025-03-31  100   95
    d6    2025-04-01  90    90     close_at_end sells 1 at 90

Hand arithmetic (rate 0.30, surcharge 0.04 -> 0.312; withholding 1% of gross):
  d2 buy 2 @100: fee 0.20, cash 800 - 0.20 = 799.80, lot (2, 100).
  d4 sell 1 @130: fee 0.13, gain 30, tax 30 * 0.312 = 9.36, withholding 1.30 (FY 2024-25 = fy 2024);
     cash 799.80 + 130 - 0.13 - 9.36 - 1.30 = 919.01; equity 919.01 + 130 = 1049.01;
     after-tax equity adds the withholding receivable: 1050.31.
  d5 ts 2025-03-31T00:00Z is before FY end (18:30Z): no release.
  d6 step start: withholding 1.30 released (still filed under fy 2024): cash 920.31.
     close sell 1 @90: fee 0.09, gain -10 -> tax 0, withholding 0.90 (fy 2025); cash 920.31 + 90 -
     0.09
     - 0.90 = 1009.32; after-tax equity 1009.32 + 0.90 = 1010.22.
  Pre-tax pass: 799.80 -> 799.80 + 130 - 0.13 = 929.67 -> 929.67 + 90 - 0.09 = 1019.58;
     d4 equity 929.67 + 130 = 1059.67; 1019.58 - 1010.22 = 9.36 = total tax.
  fees_deductible: unit cost 100 + 0.20/2 = 100.1; d4 gain 130 - 0.13 - 100.1 = 29.77, tax
     29.77 * 0.312 = 9.28824; d6 gain 90 - 0.09 - 100.1 = -10.19 -> 0; cash d4 919.08176;
     final cash 919.08176 + 1.30 + 90 - 0.09 - 0.90 = 1009.39176, after-tax 1010.29176.
"""

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from bt.analytics.metrics import tax_by_fiscal_year
from bt.core.events import EventLog
from bt.core.types import Bar, Instrument, InstrumentKind, Order, Side
from bt.engine.loop import EngineConfig, EngineResult, run_engine
from bt.execution.broker_sim import BrokerSim
from bt.execution.fees import VenueFees
from bt.execution.slippage import FixedBps
from bt.portfolio.lots import FifoLotBook
from bt.portfolio.portfolio import Portfolio
from bt.runs.frames import trades_frame
from bt.strategy.base import Intent
from bt.strategy.context import Context
from tests.support.memory_feed import MemoryFeed
from tests.support.scripted import ScriptedStrategy
from tests.support.tax_settings import per_disposal

TOL = 1e-9
D = [datetime(2025, 3, 27, tzinfo=UTC) + timedelta(days=i) for i in range(6)]
OPEN = [100.0, 100.0, 120.0, 130.0, 100.0, 90.0]
CLOSE = [100.0, 110.0, 125.0, 130.0, 95.0, 90.0]
BTC = Instrument(
    symbol="BTCUSDT",
    venue_symbol="BTCUSDT",
    kind=InstrumentKind.SPOT,
    base="BTC",
    quote="USDT",
    min_qty=0.001,
    qty_step=0.001,
    min_notional=0.0,
    price_tick=0.01,
    maker_fee=0.001,
    taker_fee=0.001,
)


class _CashProbe(ScriptedStrategy):
    """ScriptedStrategy that also records ctx.cash at every on_bar call."""

    def __init__(self, script: dict[datetime, list[Order]]) -> None:
        super().__init__(ScriptedStrategy.Params(), (BTC,), script)
        self.cash_seen: dict[datetime, float] = {}

    def on_bar(self, ctx: Context) -> Intent:
        self.cash_seen[ctx.now] = ctx.cash
        return super().on_bar(ctx)


def _run(*, taxed: bool, fees_deductible: bool = False) -> tuple[EngineResult, _CashProbe]:
    bars = [
        Bar(
            "BTCUSDT", D[i], OPEN[i], max(OPEN[i], CLOSE[i]), min(OPEN[i], CLOSE[i]), CLOSE[i], 1, 1
        )
        for i in range(6)
    ]
    script = {
        D[0]: [Order("buy", "BTCUSDT", Side.BUY, 2.0)],
        D[2]: [Order("sell", "BTCUSDT", Side.SELL, 1.0)],
    }
    strategy = _CashProbe(script)
    log = EventLog()
    pf = Portfolio(1000.0, (BTC,))
    model = per_disposal(0.30, 0.04, 0.01, fees_deductible=fees_deductible) if taxed else None
    lots = FifoLotBook() if taxed else None
    broker = BrokerSim((BTC,), VenueFees(), FixedBps(0), pf.view(), log, tax=model, lots=lots)
    cfg = EngineConfig(close_at_end=True)
    feed = MemoryFeed((BTC,), bars)
    if model is None:
        return run_engine(strategy, feed, broker, pf, log, cfg), strategy
    return run_engine(strategy, feed, broker, pf, log, cfg, tax=model, lots=lots), strategy


def test_d2_buy_cash_and_lot() -> None:
    res, _ = _run(taxed=True)
    assert [(f.ts, f.qty, f.price) for f in res.fills[:1]] == [(D[1], 2.0, 100.0)]
    assert res.fills[0].fee == pytest.approx(0.20, abs=TOL)
    assert res.equity[1].cash == pytest.approx(799.80, abs=TOL)
    assert res.equity[1].equity == pytest.approx(799.80 + 2 * 110.0, abs=TOL)
    assert all(t.ts != D[1] for t in res.taxes)


def test_d4_sell_disposal_tds_and_equity() -> None:
    res, _ = _run(taxed=True)
    sell = res.fills[1]
    assert (sell.ts, sell.qty, sell.price) == (D[3], 1.0, 130.0)
    assert sell.fee == pytest.approx(0.13, abs=TOL)
    d4 = [t for t in res.taxes if t.ts == D[3]]
    assert [t.kind for t in d4] == ["disposal", "withheld"]
    assert d4[0].tax == pytest.approx(9.36, abs=TOL)
    assert d4[1].tax == pytest.approx(1.30, abs=TOL)
    snap = res.equity[3]
    assert snap.cash == pytest.approx(919.01, abs=TOL)
    assert snap.withheld_held == pytest.approx(1.30, abs=TOL)
    assert snap.equity == pytest.approx(1049.01, abs=TOL)
    assert snap.equity + snap.withheld_held == pytest.approx(1050.31, abs=TOL)


def test_d5_no_release_d6_release_before_any_fill() -> None:
    res, strat = _run(taxed=True)
    assert all(t.kind != "withholding_released" or t.ts == D[5] for t in res.taxes)
    assert res.equity[4].withheld_held == pytest.approx(1.30, abs=TOL)
    assert res.equity[4].cash == pytest.approx(919.01, abs=TOL)
    assert strat.cash_seen[D[5]] == pytest.approx(920.31, abs=TOL)
    released = [t for t in res.taxes if t.kind == "withholding_released"]
    assert len(released) == 1
    assert released[0].tax == pytest.approx(-1.30, abs=TOL)
    rows = trades_frame(res).filter(pl.col("ts") == D[5])
    assert rows["tag"].to_list()[0] == "withholding_released"


def test_d6_close_at_end_loss_and_final_balances() -> None:
    res, _ = _run(taxed=True)
    close = res.fills[2]
    assert (close.ts, close.qty, close.price) == (D[5], 1.0, 90.0)
    assert close.fee == pytest.approx(0.09, abs=TOL)
    d6 = [t for t in res.taxes if t.ts == D[5] and t.kind != "withholding_released"]
    assert [t.kind for t in d6] == ["disposal", "withheld"]
    assert d6[0].tax == pytest.approx(0.0, abs=TOL)
    assert d6[1].tax == pytest.approx(0.90, abs=TOL)
    assert d6[1].tax_year == 2025
    last = res.equity[-1]
    assert last.cash == pytest.approx(1009.32, abs=TOL)
    assert last.withheld_held == pytest.approx(0.90, abs=TOL)
    assert last.equity == pytest.approx(1009.32, abs=TOL)
    assert last.equity + last.withheld_held == pytest.approx(1010.22, abs=TOL)


def test_pre_tax_pass_and_total_tax() -> None:
    taxed, _ = _run(taxed=True)
    pre, _ = _run(taxed=False)
    assert pre.equity[1].cash == pytest.approx(799.80, abs=TOL)
    assert pre.equity[3].cash == pytest.approx(929.67, abs=TOL)
    assert pre.equity[3].equity == pytest.approx(1059.67, abs=TOL)
    assert pre.equity[-1].cash == pytest.approx(1019.58, abs=TOL)
    after = taxed.equity[-1].equity + taxed.equity[-1].withheld_held
    assert pre.equity[-1].equity - after == pytest.approx(9.36, abs=TOL)


def test_tax_paid_and_fiscal_year_table_in_usdt_and_report_currency() -> None:
    res, _ = _run(taxed=True)
    assert res.equity[-1].tax_paid == pytest.approx(9.36, abs=TOL)
    table = tax_by_fiscal_year(res.taxes)
    assert [row[0] for row in table] == [2024, 2025]
    expected = [(2024, 9.36, 1.30, 1.30), (2025, 0.0, 0.90, 0.0)]
    for got, want in zip(table, expected, strict=True):
        assert got == pytest.approx(want, abs=TOL)
    inr = 85.0
    assert table[0][1] * inr == pytest.approx(795.60, abs=1e-7)
    assert table[0][2] * inr == pytest.approx(110.50, abs=1e-7)
    assert table[1][2] * inr == pytest.approx(76.50, abs=1e-7)


def test_event_order() -> None:
    res, _ = _run(taxed=True)
    rows = trades_frame(res)
    seq = [(r["ts"], r["event"], r["tag"]) for r in rows.iter_rows(named=True)]
    assert seq == [
        (D[1], "fill", ""),
        (D[3], "fill", ""),
        (D[3], "tax", "disposal"),
        (D[3], "tax", "withheld"),
        (D[5], "tax", "withholding_released"),
        (D[5], "fill", "close_at_end"),
        (D[5], "tax", "disposal"),
        (D[5], "tax", "withheld"),
    ]


def test_fees_deductible_variant() -> None:
    res, _ = _run(taxed=True, fees_deductible=True)
    pre, _ = _run(taxed=False)
    d4 = [t for t in res.taxes if t.ts == D[3]]
    assert d4[0].tax == pytest.approx(9.28824, abs=TOL)
    assert d4[1].tax == pytest.approx(1.30, abs=TOL)
    d6 = [t for t in res.taxes if t.ts == D[5] and t.kind == "disposal"]
    assert d6[0].tax == pytest.approx(0.0, abs=TOL)
    assert res.equity[3].cash == pytest.approx(919.08176, abs=TOL)
    last = res.equity[-1]
    assert last.cash == pytest.approx(1009.39176, abs=TOL)
    assert last.equity + last.withheld_held == pytest.approx(1010.29176, abs=TOL)
    assert pre.equity[-1].equity - (last.equity + last.withheld_held) == pytest.approx(
        9.28824, abs=TOL
    )
