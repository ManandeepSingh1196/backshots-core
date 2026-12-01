"""per_disposal spot runs end to end through run_backtest, simulate and run_gate (ticket T073).

The two-FY run uses a tiny synthetic catalog (zero fees, zero slippage, flat daily bars) with
numbers worked out by hand in the comments; the golden_m2 runs check structure.
"""

import hashlib
import math
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from bt.core.events import EventLog
from bt.core.types import Bar, Instrument, InstrumentKind, Order, Side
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
from bt.research.simulate import SimJob, run_jobs, simulate
from bt.runs.config import NoTaxConfig, RunConfig, load_config
from bt.runs.reader import read_run
from bt.runs.writer import DETERMINISTIC_FILES
from tests.support import tax_plugin
from tests.support.buy_once import BuyOnce
from tests.support.examples import EXAMPLES_SOURCE
from tests.support.make_crosscheck_fixture import CROSSCHECK_DIR
from tests.support.make_golden_fixture import FIXTURE_DIR
from tests.support.memory_feed import MemoryFeed
from tests.support.scripted import ScriptedStrategy
from tests.support.target_weights import TestWeights
from tests.support.tax_settings import PER_DISPOSAL_DICT, PER_DISPOSAL_SET, per_disposal, tax_dict

TOL = 1e-9
REGISTERED = (BuyOnce, TestWeights)  # importing them registers the test strategies


def golden(tax: str) -> RunConfig:
    return RunConfig.model_validate(
        {
            "run": {
                "strategy": "test_buy_once",
                "start": "2024-01-01",
                "end": "2024-01-05",
                "initial_equity": 1000,
                "report_currency": "INR",
                "report_fx": 85,
            },
            "universe": {"symbols": ["BBBUSDT", "AAAUSDT"], "kind": "spot"},
            "params": {"buys": {"AAAUSDT": 5.0, "BBBUSDT": 100.0}},
            "costs": {"slippage": {"model": "fixed_bps", "bps": 10}, "tax": tax_dict(tax)},
        }
    )


def run(tax: str, tmp: Path, name: str = "r"):
    return run_backtest(golden(tax), data_dir=FIXTURE_DIR, runs_dir=tmp / name)


def test_pre_tax_metrics_equal_the_tax_none_run(tmp_path: Path) -> None:
    taxed = run("per_disposal", tmp_path, "a").metrics
    none = run("none", tmp_path, "b").metrics
    keys = [k for k in none if k.endswith("_pre_tax")]
    assert keys
    for k in keys:
        assert taxed[k] == none[k] or (math.isnan(taxed[k]) and math.isnan(none[k])), k
    assert (tmp_path / "a").is_dir()


def test_cost_tax_is_the_sum_of_disposal_cash_flows(tmp_path: Path) -> None:
    res = run("per_disposal", tmp_path)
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
    trades = read_run(run("per_disposal", tmp_path).run_dir).trades
    sells = trades.filter((pl.col("tag") == "close_at_end") | (pl.col("side") == "sell"))
    disposals = trades.filter(pl.col("tag") == "disposal")
    assert sells.height >= 1
    assert disposals.height == sells.height
    assert sorted(disposals["symbol"].to_list()) == sorted(sells["symbol"].to_list())


def test_two_per_disposal_runs_are_byte_identical(tmp_path: Path) -> None:
    a = run("per_disposal", tmp_path, "a").run_dir
    b = run("per_disposal", tmp_path, "b").run_dir
    for name in DETERMINISTIC_FILES:
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_simulate_matches_run_backtest_with_per_disposal(tmp_path: Path) -> None:
    cfg = golden("per_disposal")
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
#                 gain 10, tax 10 * 0.30 * 1.04 = 3.12, withholding 1% of 60 = 0.60; cash 106.28.
# 03-31: 0.5 -> 04-01: withholding 0.60 released (filed under FY2024); buys q = floor(0.5 * 106.28 /
#                 120 / 0.001) * 0.001 = 0.442 at 120 (cost 53.04).
#   04-02: 0   -> sells 0.442 at 04-03 open 150. Proceeds 66.30, gain 0.442 * 30 = 13.26,
# tax 13.26 * 0.312 = 4.13712 (FY2025), withholding 0.663 withheld, not yet released.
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
                "initial_equity": 100,
                "report_currency": "INR",
                "report_fx": 85,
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
            "costs": {
                "slippage": {"model": "fixed_bps", "bps": 0},
                "tax": PER_DISPOSAL_DICT,
                "ramp": {"model": "assumed"},
            },
            "engine": {"gap_buffer": 0, "max_drawdown_kill": "off"},
        }
    )


def test_two_fiscal_years_metrics_and_report(tmp_path: Path) -> None:
    data = two_fy_data(tmp_path / "d")
    res = run_backtest(two_fy_config(), data_dir=data, runs_dir=tmp_path / "r")
    m = res.metrics
    assert m["tax_period_2024_usdt"] == pytest.approx(3.12, abs=TOL)
    assert m["withheld_period_2024_usdt"] == pytest.approx(0.60, abs=TOL)
    assert m["withheld_released_period_2024_usdt"] == pytest.approx(0.60, abs=TOL)
    assert m["tax_period_2025_usdt"] == pytest.approx(4.13712, abs=TOL)
    assert m["withheld_period_2025_usdt"] == pytest.approx(0.663, abs=TOL)
    assert m["withheld_released_period_2025_usdt"] == pytest.approx(0.0, abs=TOL)
    assert m["cost_tax_usdt"] == pytest.approx(3.12 + 4.13712, abs=TOL)
    report = read_run(res.run_dir).report
    assert (
        "2024-25  tax 265.20 INR  withheld 51.00 INR"
        "  withholding released (for this year) 51.00 INR" in report
    )
    assert (
        "2025-26  tax 351.66 INR  withheld 56.36 INR"
        "  withholding released (for this year) 0.00 INR" in report
    )


def test_default_ramp_on_tax_none_fiat_keys(tmp_path: Path) -> None:
    # Tax none, default assumed ramp 1% each way. Without tax the day-3 buy is sized from 110:
    # q = floor(0.5 * 110 / 120 / 0.001) * 0.001 = 0.458 (cost 54.96, cash 55.04), sold at 150
    # for 68.70 -> final 123.74 USDT = 10517.90 INR; start 8500.
    # fiat in 8500 / 0.99 = 8585.8586; out 10517.90 * 0.99 = 10412.721;
    # ramp cost 85.8586 + 105.179 = 191.0376; return after ramp 10412.721 / 8585.8586 - 1.
    cfg = two_fy_config()
    cfg = cfg.model_copy(update={"costs": cfg.costs.model_copy(update={"tax": NoTaxConfig()})})
    m = run_backtest(cfg, data_dir=two_fy_data(tmp_path / "d"), runs_dir=tmp_path / "r").metrics
    assert m["ramp_on_frac"] == pytest.approx(0.01, abs=TOL)
    assert m["final_equity_report_after_tax"] == pytest.approx(10517.90, abs=1e-6)
    assert m["fiat_in_report"] == pytest.approx(8585.858585858, abs=1e-6)
    assert m["fiat_out_report_after_tax"] == pytest.approx(10412.721, abs=1e-6)
    assert m["cost_ramp_report"] == pytest.approx(191.0376, abs=1e-4)
    assert m["return_after_ramp_after_tax"] == pytest.approx(0.2127757, abs=1e-6)


def test_per_disposal_simulate_worker_parity() -> None:
    # Spawned workers only know the shipped strategies, so use ma_cross on the crosscheck data.
    def job(fast: int) -> SimJob:
        c = load_config(
            None,
            [
                "run.strategy=ma_cross",
                f'run.strategies=["{EXAMPLES_SOURCE}"]',
                "run.start=2023-01-01",
                "run.end=2023-12-31",
                'universe.symbols=["BTCUSDT", "ETHUSDT"]',
                "universe.kind=spot",
                PER_DISPOSAL_SET,
                f"params.fast={fast}",
                "params.slow=50",
            ],
        )
        return SimJob(c)

    jobs = [job(10), job(20)]
    a = run_jobs(jobs, data_dir=CROSSCHECK_DIR, workers=1)
    b = run_jobs(jobs, data_dir=CROSSCHECK_DIR, workers=2)
    assert repr(a) == repr(b)  # repr: metrics may hold NaN, which never compares equal
    assert a[0].metrics["cost_tax_usdt"] > 0


def test_gate_with_per_disposal_evaluates_items_2_to_7(tmp_path: Path) -> None:
    base = [
        "run.strategy=ma_cross",
        "run.start=2023-01-01",
        "run.end=2023-12-31",
        'universe.symbols=["BTCUSDT", "ETHUSDT"]',
        "universe.kind=spot",
        "costs.slippage.model=fixed_bps",
        "costs.slippage.bps=5",
        PER_DISPOSAL_SET,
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
#   cash: 100 + 130 (sale) - 9.36 (tax) - 1.30 (withholding held) - 100 (buy) = 119.34.
def test_orders_path_all_cash_buy_beside_taxed_sale_ends_at_hand_cash() -> None:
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
    model, lots = per_disposal(), FifoLotBook()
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
    assert res.equity[2].withheld_held == pytest.approx(1.30, abs=TOL)
    assert pf.cash == pytest.approx(119.34, abs=TOL)


# --- plugin tax models ------------------------------------------------------------------
PLUGIN = "tests.support.tax_plugin:flat_tax"


def plugin_data(root: Path, t0: datetime, prices: list[float]) -> Path:
    n = len(prices)
    frame = pl.DataFrame(
        {
            "ts": [t0 + timedelta(days=i) for i in range(n)],
            "open": prices,
            "high": prices,
            "low": prices,
            "close": prices,
            "volume": [10.0] * n,
            "quote_volume": [10.0 * p for p in prices],
            "trades": [1] * n,
        },
        schema=dict(KLINE_SCHEMA),
    )
    cat = Catalog(root)
    ingested = datetime(2025, 5, 1, tzinfo=UTC)
    cat.write_klines("spot", "1d", "ZZZUSDT", frame, ("t",), {}, ingested)
    cat.write_instruments([zzz()], ingested)
    return root


def plugin_config(base: Mapping[str, object], target: str = PLUGIN) -> RunConfig:
    tax = {"model": "plugin", "target": target, "params": {"rate": 0.1}}
    return RunConfig.model_validate(
        {
            **base,
            "universe": {"symbols": ["ZZZUSDT"], "kind": "spot"},
            "costs": {"slippage": {"model": "fixed_bps", "bps": 0}, "tax": tax},
            "engine": {"gap_buffer": 0, "max_drawdown_kill": "off"},
        }
    )


# Buy 1 ZZZ at 100 (day 1 open), close_at_end sells at the last close 120: gain 20, tax 2.0.
BUY_SELL_RUN = {
    "run": {
        "strategy": "test_buy_once",
        "start": "2024-01-01",
        "end": "2024-01-04",
        "initial_equity": 200,
        "report_currency": "INR",
        "report_fx": 85,
    },
    "params": {"buys": {"ZZZUSDT": 1.0}},
}
BUY_SELL_PRICES = [100.0, 100.0, 120.0, 120.0]


def test_plugin_flat_tax_costs_exactly_the_hand_number(tmp_path: Path) -> None:
    data = plugin_data(tmp_path / "d", datetime(2024, 1, 1, tzinfo=UTC), BUY_SELL_PRICES)
    res = run_backtest(plugin_config(BUY_SELL_RUN), data_dir=data, runs_dir=tmp_path / "r")
    m = res.metrics
    assert m["final_equity_usdt_pre_tax"] == pytest.approx(220.0, abs=TOL)
    assert m["final_equity_usdt_after_tax"] == pytest.approx(218.0, abs=TOL)
    assert m["cost_tax_usdt"] == pytest.approx(2.0, abs=TOL)
    report = read_run(res.run_dir).report
    assert f"tax: plugin {PLUGIN}" in report.splitlines()
    assert "tax year" in report.splitlines()


def test_plugin_file_hash_in_meta(tmp_path: Path) -> None:
    data = plugin_data(tmp_path / "d", datetime(2024, 1, 1, tzinfo=UTC), BUY_SELL_PRICES)
    res = run_backtest(plugin_config(BUY_SELL_RUN), data_dir=data, runs_dir=tmp_path / "r")
    files = read_run(res.run_dir).meta.strategy_files
    plugin_file = Path(tax_plugin.__file__).resolve()
    (entry,) = [f for f in files if f.module == "tests.support.tax_plugin"]
    assert entry.path == str(plugin_file)
    assert entry.sha256 == hashlib.sha256(plugin_file.read_bytes()).hexdigest()


# Calendar-year periods, hand numbers (no fees, no slippage, 100 USDT at start):
#   12-20 target 0.5 -> buys 0.5 at 12-21 open 100 (cash 50).
#   12-22 target 0   -> sells 0.5 at 12-23 open 120 (2023): gain 10, tax 1.0, cash 109.
#   12-23 target 0.5 -> 12-24 buys q = floor(0.5 * 109 / 120 / 0.001) * 0.001 = 0.454 at 120.
#   01-02 target 0   -> sells 0.454 at 01-03 open 150 (2024): gain 13.62, tax 1.362.
CAL_PRICES = [100.0] * 3 + [120.0] * 11 + [150.0] * 8
CAL_TARGETS = [0.5, 0.5, 0.0, 0.5] + [0.5] * 9 + [0.0] * 9
CAL_RUN = {
    "run": {
        "strategy": "test_weights",
        "start": "2023-12-20",
        "end": "2024-01-10",
        "initial_equity": 100,
        "report_currency": "INR",
        "report_fx": 85,
        "close_at_end": False,
    },
    "params": {"targets": [{"ZZZUSDT": w} for w in CAL_TARGETS]},
}


def test_plugin_calendar_year_periods(tmp_path: Path) -> None:
    assert len(CAL_PRICES) == len(CAL_TARGETS) == 22
    data = plugin_data(tmp_path / "d", datetime(2023, 12, 20, tzinfo=UTC), CAL_PRICES)
    res = run_backtest(plugin_config(CAL_RUN), data_dir=data, runs_dir=tmp_path / "r")
    m = res.metrics
    assert m["tax_period_2023_usdt"] == pytest.approx(1.0, abs=TOL)
    assert m["tax_period_2024_usdt"] == pytest.approx(1.362, abs=TOL)
    assert m["cost_tax_usdt"] == pytest.approx(2.362, abs=TOL)
    lines = read_run(res.run_dir).report.splitlines()
    assert "tax year" in lines
    assert any(ln.startswith("2023  tax") for ln in lines)
    assert any(ln.startswith("2024  tax") for ln in lines)


def test_untagged_plugin_events_group_by_calendar_year(tmp_path: Path) -> None:
    data = plugin_data(tmp_path / "d", datetime(2024, 1, 1, tzinfo=UTC), BUY_SELL_PRICES)
    cfg = plugin_config(BUY_SELL_RUN, "tests.support.tax_plugin:untagged_flat_tax")
    res = run_backtest(cfg, data_dir=data, runs_dir=tmp_path / "r")
    assert res.metrics["tax_period_2024_usdt"] == pytest.approx(2.0, abs=TOL)
    lines = read_run(res.run_dir).report.splitlines()
    assert any(ln.startswith("2024  tax") for ln in lines)


def test_plugin_with_a_split_tax_year_gets_split_year_labels(tmp_path: Path) -> None:
    data = plugin_data(tmp_path / "d", datetime(2024, 1, 1, tzinfo=UTC), BUY_SELL_PRICES)
    cfg = plugin_config(BUY_SELL_RUN, "tests.support.tax_plugin:year_flat_tax")
    res = run_backtest(cfg, data_dir=data, runs_dir=tmp_path / "r")
    # the sale is in January 2024: in a tax year that starts on 1 April that is year 2023
    assert res.metrics["tax_period_2023_usdt"] == pytest.approx(2.0, abs=TOL)
    assert res.metrics["tax_year_split"] == 1.0
    lines = read_run(res.run_dir).report.splitlines()
    assert any(ln.startswith("2023-24  tax") for ln in lines)


def test_per_disposal_report_labels_split_tax_years(tmp_path: Path) -> None:
    res = run("per_disposal", tmp_path)
    assert "tax year" in read_run(res.run_dir).report.splitlines()


def test_close_at_end_true_has_zero_deferred_tax_and_equal_finals(tmp_path: Path) -> None:
    m = run("per_disposal", tmp_path).metrics
    assert m["deferred_tax_usdt"] == 0.0
    assert m["final_equity_usdt_after_tax_liquidation"] == m["final_equity_usdt_after_tax"]
    assert m["final_equity_report_after_tax_liquidation"] == m["final_equity_report_after_tax"]


def test_open_positions_report_the_liquidation_value(tmp_path: Path) -> None:
    cfg = golden("per_disposal")
    cfg = cfg.model_copy(update={"run": cfg.run.model_copy(update={"close_at_end": False})})
    res = run_backtest(cfg, data_dir=FIXTURE_DIR, runs_dir=tmp_path / "open")
    m = res.metrics
    assert res.metrics["cost_tax_usdt"] == 0.0  # nothing was sold, nothing taxed yet
    assert m["deferred_tax_usdt"] > 0.0
    assert m["final_equity_usdt_after_tax_liquidation"] == pytest.approx(
        m["final_equity_usdt_after_tax"] - m["deferred_tax_usdt"], abs=TOL
    )
    text = (res.run_dir / "report.txt").read_text()
    assert "if closed at last price" in text
