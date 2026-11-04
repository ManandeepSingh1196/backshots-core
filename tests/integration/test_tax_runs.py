"""india_vda spot runs end to end through run_backtest, simulate and run_gate (ticket T073).

The two-FY run uses a tiny synthetic catalog (zero fees, zero slippage, flat daily bars) with
numbers worked out by hand in the comments; the golden_m2 runs check structure.
"""

import math
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from bt.core.events import EventLog
from bt.core.types import Bar, Instrument, InstrumentKind, Order, Side
from bt.costs.tax import IndiaVDA
from bt.data.catalog import Catalog
from bt.data.validate import KLINE_SCHEMA
from bt.engine.backtest import run_backtest
from bt.engine.loop import EngineConfig, run_engine
from bt.execution.broker_sim import BrokerSim
from bt.execution.fees import VenueFees
from bt.execution.slippage import FixedBps
from bt.portfolio.lots import FifoLotBook
from bt.portfolio.portfolio import Portfolio
from bt.research.gate_run import GatePlan, run_gate
from bt.research.grid import ParamGrid
from bt.research.simulate import simulate
from bt.runs.config import RunConfig, load_config
from bt.runs.reader import read_run
from bt.runs.writer import DETERMINISTIC_FILES
from tests.support.buy_once import BuyOnce
from tests.support.make_crosscheck_fixture import CROSSCHECK_DIR
from tests.support.make_golden_fixture import FIXTURE_DIR
from tests.support.memory_feed import MemoryFeed
from tests.support.scripted import ScriptedStrategy
from tests.support.target_weights import TestWeights

TOL = 1e-9
REGISTERED = (BuyOnce, TestWeights)  # importing them registers the test strategies


def golden(tax: str) -> RunConfig:
    return RunConfig.model_validate(
        {
            "run": {
                "strategy": "test_buy_once",
                "start": "2024-01-01",
                "end": "2024-01-05",
                "initial_equity_inr": 85000,
                "inr_per_usdt": 85,
            },
            "universe": {"symbols": ["BBBUSDT", "AAAUSDT"], "kind": "spot"},
            "params": {"buys": {"AAAUSDT": 5.0, "BBBUSDT": 100.0}},
            "costs": {"slippage": {"model": "fixed_bps", "bps": 10}, "tax": {"model": tax}},
        }
    )


def run(tax: str, tmp: Path, name: str = "r"):
    return run_backtest(golden(tax), data_dir=FIXTURE_DIR, runs_dir=tmp / name)


def test_pre_tax_metrics_equal_the_tax_none_run(tmp_path: Path) -> None:
    taxed = run("india_vda", tmp_path, "a").metrics
    none = run("none", tmp_path, "b").metrics
    keys = [k for k in none if k.endswith("_pre_tax")]
    assert keys
    for k in keys:
        assert taxed[k] == none[k] or (math.isnan(taxed[k]) and math.isnan(none[k])), k
    assert (tmp_path / "a").is_dir()


def test_cost_tax_is_the_sum_of_disposal_cash_flows(tmp_path: Path) -> None:
    res = run("india_vda", tmp_path)
    data = read_run(res.run_dir)
    disposals = data.trades.filter(pl.col("tag") == "disposal")
    assert disposals.height >= 1
    assert res.metrics["cost_tax_usdt"] == pytest.approx(-disposals["cash_flow"].sum(), abs=TOL)
    assert res.metrics["cost_tax_usdt"] > 0
    assert (
        res.metrics["final_equity_usdt_after_tax"] <= res.metrics["final_equity_usdt_pre_tax"] + TOL
    )
    assert "n_rejected" in res.metrics


def test_every_sell_has_exactly_one_disposal_row(tmp_path: Path) -> None:
    trades = read_run(run("india_vda", tmp_path).run_dir).trades
    sells = trades.filter((pl.col("tag") == "close_at_end") | (pl.col("side") == "sell"))
    disposals = trades.filter(pl.col("tag") == "disposal")
    assert sells.height >= 1
    assert disposals.height == sells.height
    assert sorted(disposals["symbol"].to_list()) == sorted(sells["symbol"].to_list())


def test_two_india_vda_runs_are_byte_identical(tmp_path: Path) -> None:
    a = run("india_vda", tmp_path, "a").run_dir
    b = run("india_vda", tmp_path, "b").run_dir
    for name in DETERMINISTIC_FILES:
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_simulate_matches_run_backtest_with_india_vda(tmp_path: Path) -> None:
    cfg = golden("india_vda")
    sim = simulate(cfg, data_dir=FIXTURE_DIR, access="validation")
    res = run_backtest(cfg, data_dir=FIXTURE_DIR, runs_dir=tmp_path)
    for k, v in sim.metrics.items():
        w = res.metrics[k]
        assert v == w or (math.isnan(v) and math.isnan(w)), k
    eq = read_run(res.run_dir).equity
    assert list(sim.equity_pre_tax) == eq["equity_pre_tax"].to_list()
    assert list(sim.equity_after_tax) == eq["equity_after_tax"].to_list()


# --- two fiscal years, hand numbers -------------------------------------------------------
# ZZZ daily bars, flat at: 03-29 100, 03-30 100, 03-31 120, 04-01 120, 04-02 150, 04-03 150.
# Equity 100 USDT (8500 INR at 85). test_weights targets decided at each bar's close:
#   03-29: 0.5 -> buys 0.5 at 03-30 open 100 (cash 50).
#   03-30: 0   -> sells 0.5 at 03-31 open 120, before FY2024 ends (31 Mar 18:30Z). Proceeds 60,
#                 gain 10, tax 10 * 0.30 * 1.04 = 3.12, TDS 1% of 60 = 0.60; cash 106.28.
#   03-31: 0.5 -> 04-01: TDS 0.60 released (filed under FY2024); buys q = floor(0.5 * 106.28 /
#                 120 / 0.001) * 0.001 = 0.442 at 120 (cost 53.04).
#   04-02: 0   -> sells 0.442 at 04-03 open 150. Proceeds 66.30, gain 0.442 * 30 = 13.26,
#                 tax 13.26 * 0.312 = 4.13712 (FY2025), TDS 0.663 withheld, not yet released.
PRICES = [100.0, 100.0, 120.0, 120.0, 150.0, 150.0]
T0 = datetime(2025, 3, 29, tzinfo=UTC)


def zzz() -> Instrument:
    return Instrument(
        symbol="ZZZUSDT",
        venue_symbol="ZZZUSDT",
        kind=InstrumentKind.SPOT,
        base="ZZZ",
        quote="USDT",
        min_qty=0.001,
        qty_step=0.001,
        min_notional=5.0,
        price_tick=0.01,
        maker_fee=0.0,
        taker_fee=0.0,
    )


def two_fy_data(root: Path) -> Path:
    n = len(PRICES)
    frame = pl.DataFrame(
        {
            "ts": [T0 + timedelta(days=i) for i in range(n)],
            "open": PRICES,
            "high": PRICES,
            "low": PRICES,
            "close": PRICES,
            "volume": [10.0] * n,
            "quote_volume": [10.0 * p for p in PRICES],
            "trades": [1] * n,
        },
        schema=dict(KLINE_SCHEMA),
    )
    cat = Catalog(root)
    ingested = datetime(2025, 5, 1, tzinfo=UTC)
    cat.write_klines("spot", "1d", "ZZZUSDT", frame, ("t",), {}, ingested)
    cat.write_instruments([zzz()], ingested)
    return root


def two_fy_config() -> RunConfig:
    return RunConfig.model_validate(
        {
            "run": {
                "strategy": "test_weights",
                "start": "2025-03-29",
                "end": "2025-04-03",
                "initial_equity_inr": 8500,
                "inr_per_usdt": 85,
                "close_at_end": False,
            },
            "universe": {"symbols": ["ZZZUSDT"], "kind": "spot"},
            "params": {
                "targets": [
                    {"ZZZUSDT": 0.5},
                    {"ZZZUSDT": 0.0},
                    {"ZZZUSDT": 0.5},
                    {"ZZZUSDT": 0.5},
                    {"ZZZUSDT": 0.0},
                ]
            },
            "costs": {"slippage": {"model": "fixed_bps", "bps": 0}, "tax": {"model": "india_vda"}},
            "engine": {"gap_buffer": 0, "max_drawdown_kill": "off"},
        }
    )


def test_two_fiscal_years_metrics_and_report(tmp_path: Path) -> None:
    data = two_fy_data(tmp_path / "d")
    res = run_backtest(two_fy_config(), data_dir=data, runs_dir=tmp_path / "r")
    m = res.metrics
    assert m["tax_fy_2024_usdt"] == pytest.approx(3.12, abs=TOL)
    assert m["tds_withheld_fy_2024_usdt"] == pytest.approx(0.60, abs=TOL)
    assert m["tds_released_fy_2024_usdt"] == pytest.approx(0.60, abs=TOL)
    assert m["tax_fy_2025_usdt"] == pytest.approx(4.13712, abs=TOL)
    assert m["tds_withheld_fy_2025_usdt"] == pytest.approx(0.663, abs=TOL)
    assert m["tds_released_fy_2025_usdt"] == pytest.approx(0.0, abs=TOL)
    assert m["cost_tax_usdt"] == pytest.approx(3.12 + 4.13712, abs=TOL)
    report = read_run(res.run_dir).report
    assert "2024-25  tax ₹265.20  TDS withheld ₹51.00  TDS released (for this FY) ₹51.00" in report
    assert "2025-26  tax ₹351.66  TDS withheld ₹56.36  TDS released (for this FY) ₹0.00" in report


def test_gate_with_india_vda_evaluates_items_2_to_7(tmp_path: Path) -> None:
    base = [
        "run.strategy=ma_cross",
        "run.start=2023-01-01",
        "run.end=2023-12-31",
        'universe.symbols=["BTCUSDT", "ETHUSDT"]',
        "universe.kind=spot",
        "costs.slippage.model=fixed_bps",
        "costs.slippage.bps=5",
        "costs.tax.model=india_vda",
    ]
    out = run_gate(
        load_config(None, base),
        ParamGrid(axes=(("fast", (10, 20)), ("slow", (50, 100)))),
        prior_trials=1,
        access="design",
        plan=GatePlan(date(2023, 1, 1), date(2023, 12, 31), 6, 2),
        data_dir=CROSSCHECK_DIR,
        research_dir=tmp_path,
    )
    assert out.result.items[0].status == "n/a"
    assert [i.status for i in out.result.items[1:]] != []
    assert all(i.status in ("pass", "fail") for i in out.result.items[1:])
    assert out.result.verdict in ("pass", "fail")


# --- Orders path: a buy that spends all the cash, in the same step as a taxed sale ----------
# BTC and ETH flat daily bars, zero fees and slippage, 200 USDT. Day 0: buy 1 BTC at 100 (cash
# 100). Day 2: one Orders step sells 1 BTC at 130 and buys 2 ETH at 50 (cost 100: the buy
# spends every USDT held at submit, so the running cash is 0 once it fills; the broker works in
# order-id order, so the sale fills first). A buy that needs the sale to fund it is refused at
# submit (insufficient_cash), so it cannot be tested on this path.
#   cash: 100 + 130 (sale) - 9.36 (tax) - 1.30 (TDS held) - 100 (buy) = 119.34.
def test_orders_path_buy_funded_by_same_step_sale_ends_at_hand_cash() -> None:
    btc, eth = (
        replace(zzz(), symbol=s + "USDT", venue_symbol=s + "USDT", base=s) for s in ("BTC", "ETH")
    )
    insts = (btc, eth)
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    px = {"BTCUSDT": [100.0, 100.0, 130.0, 130.0], "ETHUSDT": [50.0] * 4}
    bars = [
        Bar(s, t0 + timedelta(days=i), p, p, p, p, 1.0, 1.0)
        for s, ps in px.items()
        for i, p in enumerate(ps)
    ]
    script = {
        t0: [Order("b", "BTCUSDT", Side.BUY, 1.0)],
        t0 + timedelta(days=1): [
            Order("a-sell", "BTCUSDT", Side.SELL, 1.0),
            Order("b-buy", "ETHUSDT", Side.BUY, 2.0),
        ],
    }
    log = EventLog()
    pf = Portfolio(200.0, insts)
    model, lots = IndiaVDA(), FifoLotBook()
    broker = BrokerSim(insts, VenueFees(), FixedBps(0), pf.view(), log, tax=model, lots=lots)
    res = run_engine(
        ScriptedStrategy(ScriptedStrategy.Params(), insts, script),
        MemoryFeed(insts, bars),
        broker,
        pf,
        log,
        EngineConfig(max_drawdown_kill=None, close_at_end=False),
        tax=model,
        lots=lots,
    )
    assert res.equity[1].cash == pytest.approx(100.0, abs=TOL)
    assert [f.order_id for f in res.fills] == ["b", "a-sell", "b-buy"]
    assert res.equity[2].cash == pytest.approx(119.34, abs=TOL)
    assert res.equity[2].tds_held == pytest.approx(1.30, abs=TOL)
    assert pf.cash == pytest.approx(119.34, abs=TOL)
