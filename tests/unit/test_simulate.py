"""research.simulate: parity with run_backtest, stress scenarios, DelayedStrategy (ticket T057)."""

import math
import os
import pickle
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest

import bt.engine.backtest as bt_backtest
from bt.analytics.metrics import BENCHMARK_KEYS
from bt.core.errors import ConfigError, DataSplitError, LookAheadError
from bt.core.events import EventLog
from bt.core.types import Fill, Instrument, Order, Side
from bt.data.catalog import Catalog
from bt.data.feed import DataFeed
from bt.engine.backtest import run_backtest
from bt.engine.loop import EngineConfig, EngineResult
from bt.execution.broker import BacktestBroker
from bt.execution.broker_sim import BrokerSim
from bt.portfolio.portfolio import Portfolio
from bt.research.simulate import (
    BASELINE,
    DelayedStrategy,
    SimJob,
    SimResult,
    StressScenario,
    benchmark_curve,
    default_workers,
    run_jobs,
    simulate,
)
from bt.runs.config import (
    EngineSection,
    PluginTaxConfig,
    RunConfig,
    YearlyNetTaxConfig,
    load_config,
)
from bt.runs.reader import read_run
from bt.strategy import registry
from bt.strategy.base import Strategy
from tests.golden.test_golden_run import golden_config
from tests.golden.test_lookahead_canary import CUTOFFS, INST, TABLE, execute, mem, perturbed
from tests.support.canary import SneakyStrategy, TrendCanary
from tests.support.make_crosscheck_fixture import CROSSCHECK_DIR
from tests.support.make_golden_fixture import (
    AAA,
    AAA_BARS,
    FIXTURE_DIR,
    INGESTED_AT,
    day,
    frame,
)
from tests.support.make_perp_tax_fixture import FIXTURE_DIR as PERP_TAX_DIR
from tests.support.make_perp_tax_fixture import SCRIPT as _PERP_TAX_SCRIPT
from tests.support.script_orders import ScriptOrders
from tests.support.scripted import ScriptedStrategy

PERP_TAX_SCRIPT = "[" + ", ".join(f'"{x}"' for x in _PERP_TAX_SCRIPT) + "]"

REQUIRED_SPOT_KEYS = (
    "sharpe_pre_tax",
    "sharpe_after_tax",
    "max_drawdown_pre_tax",
    "max_drawdown_after_tax",
    "total_return_pre_tax",
    "total_return_after_tax",
    "cost_fees_usdt",
    "cost_slippage_usdt",
    "cost_funding_usdt",
    "cost_tax_usdt",
    "n_fills",
    "n_rejected",
    "missing_bars",
    "killed",
    "liquidated",
    *BENCHMARK_KEYS,
)
TOL = 1e-12

MA_CROSS = [
    "run.strategy=ma_cross",
    "run.start=2023-03-01",
    "run.end=2023-12-31",
    'universe.symbols=["BTCUSDT", "ETHUSDT"]',
    "universe.kind=spot",
    "params.fast=5",
    "params.slow=20",
    "costs.slippage.model=fixed_bps",
    "costs.slippage.bps=5",
]
EQUAL_WEIGHT = [
    "run.strategy=equal_weight",
    "run.start=2023-06-01",
    "run.end=2023-12-31",
    'universe.symbols=["BTCUSDT", "ETHUSDT"]',
    "universe.kind=spot",
    "params.gross=0.9",
    "params.rebalance_every=1",
    "engine.rebalance_band=0.05",
    "engine.max_drawdown_kill=0.15",
    "engine.order_ttl_bars=1",
    "engine.gap_buffer=0.01",
    "costs.slippage.model=fixed_bps",
    "costs.slippage.bps=7",
]


def assert_required_keys(metrics: Mapping[str, float]) -> None:
    missing = [k for k in REQUIRED_SPOT_KEYS if k not in metrics]
    assert not missing, f"missing metric keys: {missing}"


def same(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


def assert_parity(cfg: RunConfig, data_dir: Path, tmp: Path, access: str = "design") -> None:
    res = simulate(cfg, data_dir=data_dir, access=access)  # pyright: ignore[reportArgumentType]
    assert_required_keys(res.metrics)
    run = read_run(run_backtest(cfg, data_dir=data_dir, runs_dir=tmp).run_dir)
    for key, value in res.metrics.items():
        assert key in run.metrics, key
        assert same(value, run.metrics[key]), key
    eq = run.equity
    assert list(res.ts) == eq["ts"].to_list()
    assert list(res.equity_pre_tax) == eq["equity_pre_tax"].to_list()
    assert list(res.equity_after_tax) == eq["equity_after_tax"].to_list()
    assert res.liquidated is False
    assert res.killed is (res.metrics["killed"] == 1.0)


def test_parity_ma_cross(tmp_path: Path) -> None:
    assert_parity(load_config(None, MA_CROSS), CROSSCHECK_DIR, tmp_path)


def test_parity_golden(tmp_path: Path) -> None:
    assert_parity(golden_config(), FIXTURE_DIR, tmp_path, access="validation")


def test_parity_equal_weight_nondefault_knobs(tmp_path: Path) -> None:
    assert_parity(load_config(None, EQUAL_WEIGHT), CROSSCHECK_DIR, tmp_path)


def test_rebalance_band_reduces_fills(tmp_path: Path) -> None:
    def n_fills(band: str, sub: str) -> float:
        cfg = load_config(None, [*EQUAL_WEIGHT, f"engine.rebalance_band={band}"])
        return read_run(
            run_backtest(cfg, data_dir=CROSSCHECK_DIR, runs_dir=tmp_path / sub).run_dir
        ).metrics["n_fills"]

    assert n_fills("0.05", "a") < n_fills("0.0", "b")


def test_required_keys_rejects_empty() -> None:
    with pytest.raises(AssertionError):
        assert_required_keys({})


class _Spy:
    def __init__(self) -> None:
        self.engine_cfg: EngineConfig | None = None
        self.ttl: int | None = None


def _install_spy(monkeypatch: pytest.MonkeyPatch, module: object) -> _Spy:
    s = _Spy()
    real_engine = getattr(module, "run_engine")  # noqa: B009
    real_broker = getattr(module, "BrokerSim")  # noqa: B009

    def fake_engine(
        strategy: Strategy,
        feed: DataFeed,
        broker: BacktestBroker,
        portfolio: Portfolio,
        log: EventLog,
        config: EngineConfig,
        **kwargs: object,
    ) -> EngineResult:
        s.engine_cfg = config
        return real_engine(strategy, feed, broker, portfolio, log, config, **kwargs)

    def fake_broker(
        instruments: Sequence[Instrument], *args: object, ttl_bars: int, **kwargs: object
    ) -> BrokerSim:
        s.ttl = ttl_bars
        return real_broker(instruments, *args, ttl_bars=ttl_bars, **kwargs)

    monkeypatch.setattr(module, "run_engine", fake_engine)
    monkeypatch.setattr(module, "BrokerSim", fake_broker)
    return s


def test_engine_config_and_ttl_match_run_backtest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config(None, EQUAL_WEIGHT)
    # simulate and run_backtest share bt.engine.backtest._engine_pass, so one spy sees both.
    spy = _install_spy(monkeypatch, bt_backtest)
    simulate(cfg, data_dir=CROSSCHECK_DIR)
    sim_cfg, sim_ttl = spy.engine_cfg, spy.ttl
    spy.engine_cfg = spy.ttl = None
    run_backtest(cfg, data_dir=CROSSCHECK_DIR, runs_dir=tmp_path)
    assert sim_cfg is not None
    assert sim_cfg == spy.engine_cfg
    assert sim_cfg.buy_buffer == pytest.approx(0.0107, abs=1e-15)
    assert sim_ttl == 1
    assert spy.ttl == 1


def test_same_step_proceeds_reaches_the_engine_from_simulate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config(None, [*EQUAL_WEIGHT, "engine.same_step_proceeds=true"])
    spy = _install_spy(monkeypatch, bt_backtest)
    simulate(cfg, data_dir=CROSSCHECK_DIR)
    sim_cfg = spy.engine_cfg
    spy.engine_cfg = None
    run_backtest(cfg, data_dir=CROSSCHECK_DIR, runs_dir=tmp_path)
    assert sim_cfg is not None
    assert sim_cfg.same_step_proceeds is True
    assert sim_cfg == spy.engine_cfg


def test_simulate_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    simulate(load_config(None, MA_CROSS), data_dir=CROSSCHECK_DIR)
    assert list(tmp_path.iterdir()) == []


def with_window(start: str, end: str) -> RunConfig:
    return load_config(None, [*MA_CROSS, f"run.start={start}", f"run.end={end}"])


def test_refusals_happen_before_data(tmp_path: Path) -> None:
    missing = tmp_path / "nope"
    with pytest.raises(DataSplitError):
        simulate(with_window("2023-06-01", "2024-01-01"), data_dir=missing)
    with pytest.raises(DataSplitError):
        simulate(with_window("2025-06-01", "2026-01-01"), data_dir=missing, access="validation")
    with pytest.raises(DataSplitError):
        simulate(
            with_window("2023-06-01", "2023-12-31"),
            data_dir=missing,
            access="holdout",  # pyright: ignore[reportArgumentType]
        )
    with pytest.raises(DataSplitError):
        benchmark_curve(with_window("2023-06-01", "2024-01-01"), data_dir=missing)


PERP_TAX_TOML = """
[run]
strategy = "test_script_orders"
start = 2024-03-01
end = 2024-04-03
initial_equity = 1000

[universe]
symbols = ["AAAUSDT"]
kind = "perp"

[params]
script = {script}

[costs.slippage]
model = "fixed_bps"
bps = 0

[costs.tax]
model = "per_disposal"
rate = 0.30
surcharge = 0.04

[engine]
gap_buffer = 0
perp_leverage = 2
max_drawdown_kill = "off"
"""


@pytest.fixture
def perp_tax_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunConfig:
    """The T095 golden perp config; test_script_orders is registered for this test only."""
    reg = dict(registry._REGISTRY)  # pyright: ignore[reportPrivateUsage]
    reg["test_script_orders"] = ScriptOrders
    monkeypatch.setattr(registry, "_REGISTRY", reg)
    path = tmp_path / "perp.toml"
    path.write_text(PERP_TAX_TOML.format(script=PERP_TAX_SCRIPT))
    return load_config(path)


def test_simulate_runs_perps_like_run_backtest(perp_tax_config: RunConfig, tmp_path: Path) -> None:
    sim = simulate(perp_tax_config, data_dir=PERP_TAX_DIR, access="validation")
    run = run_backtest(perp_tax_config, data_dir=PERP_TAX_DIR, runs_dir=tmp_path / "runs")
    data = read_run(run.run_dir)
    # hand-computed in tests/golden/test_golden_perp_tax.py: 1015.01 - 23.40624
    assert sim.equity_after_tax[-1] == pytest.approx(991.60376, abs=1e-6)
    assert sim.equity_pre_tax[-1] == pytest.approx(1015.01, abs=1e-6)
    assert list(sim.equity_after_tax) == data.equity["equity_after_tax"].to_list()
    assert sim.liquidated
    assert run.liquidated
    assert sim.metrics["missing_funding"] == run.metrics["missing_funding"]
    assert sim.metrics["maint_margin_rate"] == pytest.approx(0.05, abs=1e-12)
    for key, want in run.metrics.items():
        got = sim.metrics[key]
        assert got == want or (math.isnan(got) and math.isnan(want)), key
    assert sim.metrics["cost_tax_usdt"] == pytest.approx(23.40624, abs=1e-9)


def test_simulate_perp_spec_business_matches_run_backtest(
    perp_tax_config: RunConfig, tmp_path: Path
) -> None:
    cfg = perp_tax_config.model_copy(  # the golden config with the business model
        update={
            "costs": perp_tax_config.costs.model_copy(
                update={
                    "tax": YearlyNetTaxConfig(
                        rate=0.30,
                        surcharge=0.04,
                        withholding_rate=0.0,
                        carry_forward_years=4,
                        tax_year_start="04-01",
                        tax_year_tz="Asia/Kolkata",
                    )
                }
            )
        }
    )
    sim = simulate(cfg, data_dir=PERP_TAX_DIR, access="validation")
    run = run_backtest(cfg, data_dir=PERP_TAX_DIR, runs_dir=tmp_path / "runs")
    data = read_run(run.run_dir)
    assert list(sim.equity_after_tax) == data.equity["equity_after_tax"].to_list()
    # Net of FY2023, fees 0: realised 15 + funding 0.01 = 15.01 -> 0.312 * 15.01 = 4.68312,
    # paid as the sum of the accruals.
    assert sim.equity_pre_tax[-1] == pytest.approx(1015.01, abs=1e-6)
    assert sim.equity_after_tax[-1] == pytest.approx(1015.01 - 4.68312, abs=1e-6)
    accruals = data.trades.filter(pl.col("tag") == "business_accrual")
    assert accruals["notional"].sum() == pytest.approx(15.01, abs=1e-9)
    assert -accruals["cash_flow"].sum() == pytest.approx(4.68312, abs=1e-9)
    assert sim.metrics["tax_period_2023_usdt"] == pytest.approx(4.68312, abs=1e-9)
    assert "tax: yearly_net (sensitivity: contested reading)" in data.report
    assert "tax year" in data.report
    assert "2023-24" in data.report


def test_simulate_perp_checks_margin_and_plugin(perp_tax_config: RunConfig) -> None:
    too_much = perp_tax_config.model_copy(
        update={"engine": perp_tax_config.engine.model_copy(update={"perp_leverage": 50.0})}
    )
    with pytest.raises(ConfigError, match="max_leverage"):
        simulate(too_much, data_dir=PERP_TAX_DIR, access="validation")
    plugin = perp_tax_config.model_copy(
        update={
            "costs": perp_tax_config.costs.model_copy(
                update={
                    "tax": PluginTaxConfig(
                        target="tests.support.tax_plugin:flat_tax_no_liquidation",
                        params={"rate": 0.1},
                    )
                }
            )
        }
    )
    with pytest.raises(ConfigError, match="on_liquidation"):
        simulate(plugin, data_dir=Path("does-not-exist"), access="validation")


def run_golden(scenario: StressScenario, **params: object) -> SimResult:
    cfg = golden_config()
    if params:
        cfg = cfg.model_copy(update={"params": params})
    return simulate(cfg, data_dir=FIXTURE_DIR, access="validation", scenario=scenario)


def test_fee_mult_doubles_fees() -> None:
    base = run_golden(BASELINE)
    res = run_golden(StressScenario("f2", fee_mult=2.0))
    assert base.metrics["cost_fees_usdt"] == pytest.approx(1.07994, abs=1e-9)
    assert res.metrics["cost_fees_usdt"] == pytest.approx(2.15988, abs=1e-9)
    assert res.metrics["cost_fees_usdt"] == pytest.approx(
        2 * base.metrics["cost_fees_usdt"], rel=TOL
    )
    assert res.metrics["n_fills"] == 2.0
    assert res.metrics["traded_notional_usdt"] == pytest.approx(
        base.metrics["traded_notional_usdt"], rel=TOL
    )


def test_fee_mult_keeps_fill_quantities(monkeypatch: pytest.MonkeyPatch) -> None:
    got: list[EngineResult] = []
    real = bt_backtest.run_engine

    def spy(*args: object, **kwargs: object) -> EngineResult:
        r = real(*args, **kwargs)  # pyright: ignore[reportArgumentType]
        got.append(r)
        return r

    monkeypatch.setattr(bt_backtest, "run_engine", spy)
    run_golden(StressScenario("f2", fee_mult=2.0))
    assert [f.qty for f in got[0].fills] == [5.0, 5.0]
    assert [f.price for f in got[0].fills] == pytest.approx([102.102, 113.886], abs=1e-9)


def test_slippage_mult_doubles_slippage() -> None:
    base = run_golden(BASELINE)
    res = run_golden(StressScenario("s2", slippage_mult=2.0))
    assert base.metrics["cost_slippage_usdt"] == pytest.approx(1.08, abs=1e-9)
    assert res.metrics["cost_slippage_usdt"] == pytest.approx(2.16, abs=1e-9)
    assert res.metrics["cost_slippage_usdt"] == pytest.approx(
        2 * base.metrics["cost_slippage_usdt"], rel=TOL
    )


def test_taker_only_changes_nothing_for_market_orders() -> None:
    base = run_golden(BASELINE)
    res = run_golden(StressScenario("t", taker_only=True))
    assert res.metrics.keys() == base.metrics.keys()
    for k, v in base.metrics.items():
        assert same(v, res.metrics[k]), k
    assert res.equity_after_tax == base.equity_after_tax


def test_volume_slippage_hand_value() -> None:
    # Bar volume is 10 and qty 1: frac = 0.0005 + 0.1 * sqrt(1 / 10) = 0.03212277660168379 < cap.
    # Buy at d2 open 102 and close-out at d5 close 114: (102 + 114) * 1 * frac.
    frac = 0.0005 + 0.1 * 0.31622776601683794
    res = run_golden(StressScenario("v", volume_slippage=True), buys={"AAAUSDT": 1.0})
    assert res.metrics["cost_slippage_usdt"] == pytest.approx(216 * frac, abs=1e-9)
    assert res.metrics["cost_slippage_usdt"] == pytest.approx(6.938519746, abs=1e-8)


def test_volume_slippage_cap() -> None:
    # qty 5: 0.0005 + 0.1 * sqrt(0.5) = 0.0712 is capped at 0.05; (102 + 114) * 5 * 0.05.
    res = run_golden(StressScenario("v", volume_slippage=True))
    assert res.metrics["cost_slippage_usdt"] == pytest.approx(54.0, abs=1e-9)


@pytest.mark.parametrize(
    "bad",
    [
        StressScenario("a", fee_mult=-1.0),
        StressScenario("b", fee_mult=float("nan")),
        StressScenario("c", slippage_mult=float("inf")),
        StressScenario("d", slippage_mult=-0.5),
        StressScenario("e", extra_delay_bars=-1),
        StressScenario("f", extra_delay_bars=1.5),  # pyright: ignore[reportArgumentType]
    ],
)
def test_bad_scenario_raises(bad: StressScenario) -> None:
    with pytest.raises(ConfigError):
        run_golden(bad)


def test_sim_result_pickles() -> None:
    res = simulate(load_config(None, MA_CROSS), data_dir=CROSSCHECK_DIR)
    back = pickle.loads(pickle.dumps(res))
    assert back.config == res.config
    assert back.ts == res.ts
    assert back.equity_after_tax == res.equity_after_tax
    assert back.scenario == "baseline"
    assert back.metrics.keys() == res.metrics.keys()
    assert all(same(v, back.metrics[k]) for k, v in res.metrics.items())


def test_benchmark_curve_matches_run_window() -> None:
    cfg = load_config(None, MA_CROSS)
    out = benchmark_curve(cfg, data_dir=CROSSCHECK_DIR)
    assert out is not None
    ts, curve = out
    assert len(ts) == len(curve) == 306  # 2023-03-01 .. 2023-12-31
    assert curve[0] == pytest.approx(cfg.run.initial_equity, rel=TOL)


def test_benchmark_curve_none_without_btc() -> None:
    cfg = golden_config()
    assert benchmark_curve(cfg, data_dir=FIXTURE_DIR, access="validation") is None


def test_benchmark_none_gives_nan_metrics() -> None:
    res = run_golden(BASELINE)
    assert all(math.isnan(res.metrics[k]) for k in BENCHMARK_KEYS)


# --- DelayedStrategy ---------------------------------------------------------------------


def scripted(
    bars: int | None, warmup: int = 0
) -> tuple[ScriptedStrategy, Strategy, Callable[[], EngineResult]]:
    script = {day(3): [Order("o1", INST.symbol, Side.BUY, 1.0)]}
    inner = ScriptedStrategy(Strategy.Params(), [INST], script, warmup=warmup)
    outer: Strategy = inner if bars is None else DelayedStrategy(inner, bars)
    return inner, outer, lambda: execute(outer, mem())


def buys(fills: Sequence[Fill]) -> list[Fill]:
    return [f for f in fills if f.side == Side.BUY]


def test_delay_moves_fill_one_bar_later() -> None:
    _, _, run0 = scripted(None)
    _, _, run1 = scripted(1)
    assert [f.ts for f in buys(run0().fills)] == [day(4)]
    assert [f.ts for f in buys(run1().fills)] == [day(5)]
    assert [f.price for f in buys(run0().fills)] == pytest.approx([108.9], abs=1e-9)
    assert [f.price for f in buys(run1().fills)] == pytest.approx([98.01], abs=1e-9)


def test_delay_zero_behaves_as_inner() -> None:
    _, _, run_inner = scripted(None)
    _, _, run_wrapped = scripted(0)
    a, b = run_inner(), run_wrapped()
    assert a.fills == b.fills
    assert a.equity == b.equity


def test_delay_forwards_warmup_and_on_fill() -> None:
    inner, outer, run = scripted(1, warmup=2)
    assert outer.warmup_bars() == 2
    res = run()
    assert [f.ts for f in buys(res.fills)] == [day(5)]
    assert [f.ts for f in buys(inner.fills_seen)] == [day(5)]
    plain, _, run_plain = scripted(None, warmup=2)
    run_plain()
    assert inner.calls == plain.calls  # inner.on_bar runs on every bar the engine delivers


def test_delay_wrapper_keeps_inner_params_and_instruments() -> None:
    inner, outer, _ = scripted(2)
    assert outer.params is inner.params
    assert outer.instruments == inner.instruments


def test_delay_rejects_bad_bars() -> None:
    inner, _, _ = scripted(None)
    with pytest.raises(ConfigError):
        DelayedStrategy(inner, -1)


def test_canary_sneaky_wrapped_still_raises() -> None:
    feed = mem()
    sneaky = SneakyStrategy(Strategy.Params(), [INST], feed)
    with pytest.raises(LookAheadError):
        execute(DelayedStrategy(sneaky, 1), feed)


def delayed_trend(
    table: list[tuple[int, float, float, float, float]],
) -> tuple[TrendCanary, EngineResult]:
    inner = TrendCanary(Strategy.Params(), [INST])
    return inner, execute(DelayedStrategy(inner, 1), mem(table))


def test_canary_delay_sees_no_extra_data() -> None:
    # Delay adds no look-ahead: the inner strategy's view at each step is the same as undelayed.
    inner, res = delayed_trend(TABLE)
    plain = TrendCanary(Strategy.Params(), [INST])
    execute(plain, mem())
    assert inner.snapshots == plain.snapshots
    # Hand value: buy 5 at d3 open 99 (decided d1), sell 5 at d6 open 107.811 (decided d4).
    # The delay lands on the series' period-2 alternation and the inner strategy still
    # holds a stale position view; neither is look-ahead.
    assert [f.price for f in res.fills] == pytest.approx([99.0, 107.811], abs=1e-9)
    assert res.equity[-1].equity == pytest.approx(1000 + 5 * (107.811 - 99.0), abs=1e-6)


@pytest.mark.parametrize("k", CUTOFFS)
def test_canary_delay_future_perturbation_invariance(k: int) -> None:
    cut = day(k)
    s1, r1 = delayed_trend(TABLE)
    s2, r2 = delayed_trend(perturbed(k))
    assert r1.equity[-1] != r2.equity[-1]
    assert [o for o in r1.orders if o.ts <= cut] == [o for o in r2.orders if o.ts <= cut]
    assert [e for e in r1.equity if e.ts <= cut] == [e for e in r2.equity if e.ts <= cut]
    assert [s for s in s1.snapshots if s[0] <= cut] == [s for s in s2.snapshots if s[0] <= cut]


def btc_catalog(root: Path) -> Path:
    inst = replace(AAA, symbol="BTCUSDT", venue_symbol="BTCUSDT", base="BTC")
    cat = Catalog(root)
    cat.write_klines("spot", "1d", "BTCUSDT", frame(AAA_BARS), ("t",), {}, INGESTED_AT)
    cat.write_instruments((inst,), INGESTED_AT)
    return root


def btc_config() -> RunConfig:
    g = golden_config()
    uni = g.universe.model_copy(update={"symbols": ("BTCUSDT",)})
    return g.model_copy(update={"universe": uni, "params": {}})


# Benchmark hand values: equity 1000, bars open 100,102,108,111,113 / close 100,108,110,112,114,
# qty_step 0.001, alloc 0.995, fee f, slippage s.
# Baseline f = s = 0.001: q_plan = floor(1000*0.995/(100*1.001)) = 9.940; fill price
#   102*1.001 = 102.102; affordable = floor(1000/(102.102*1.001)) = 9.784, so q = 9.784;
#   cash = 1000 - 9.784*102.102*1.001 = 0.035066032; final = cash + 9.784*114*0.999*0.999
#   = 1113.181429408, return 0.113181429408.
# Doubled f = s = 0.002: q_plan = 9.930; price 102.204; q = 9.764; cash = 0.084304288;
#   final = 1108.732372672, return 0.108732372672.
def test_benchmark_uses_instrument_fees_and_scenario_scaling(tmp_path: Path) -> None:
    root = btc_catalog(tmp_path / "cat")
    cfg = btc_config()
    out = benchmark_curve(cfg, data_dir=root, access="validation")
    assert out is not None
    assert out[1][-1] == pytest.approx(1113.181429408, abs=1e-8)
    base = simulate(cfg, data_dir=root, access="validation")
    assert base.metrics["benchmark_total_return"] == pytest.approx(0.113181429408, abs=1e-10)
    both = StressScenario("x2", fee_mult=2.0, slippage_mult=2.0)
    res = simulate(cfg, data_dir=root, access="validation", scenario=both)
    assert res.metrics["benchmark_total_return"] == pytest.approx(0.108732372672, abs=1e-10)


def test_config_delay_and_stress_delay_add_up() -> None:
    cfg = golden_config().model_copy(update={"engine": EngineSection(signal_delay_bars=1)})
    scen = StressScenario("d1", extra_delay_bars=1)
    stacked = simulate(cfg, data_dir=FIXTURE_DIR, access="validation", scenario=scen)
    total2 = run_golden(StressScenario("d2", extra_delay_bars=2))
    assert stacked.equity_after_tax == pytest.approx(total2.equity_after_tax, abs=1e-12)
    assert stacked.metrics["cost_fees_usdt"] == pytest.approx(
        total2.metrics["cost_fees_usdt"], abs=1e-12
    )
    assert stacked.equity_after_tax != run_golden(BASELINE).equity_after_tax


def test_canary_with_signal_delay_2_earns_nothing() -> None:
    # Delay can only make a decision staler: the honest trend canary stays at a loss and the
    # inner strategy still sees exactly the undelayed view at every step.
    plain = TrendCanary(Strategy.Params(), [INST])
    execute(plain, mem())
    inner = TrendCanary(Strategy.Params(), [INST])
    res = execute(DelayedStrategy(inner, 2), mem())
    assert inner.snapshots == plain.snapshots
    assert res.equity[-1].equity <= 1000.0
    feed = mem()
    with pytest.raises(LookAheadError):
        execute(DelayedStrategy(SneakyStrategy(Strategy.Params(), [INST], feed), 2), feed)


def test_canary_with_signal_delay_2_through_config() -> None:
    # Same canary, but the delay arrives via engine.signal_delay_bars and the _engine_pass path.
    cfg = golden_config().model_copy(update={"engine": EngineSection(signal_delay_bars=2)})
    seen: list[Strategy] = []
    orig = bt_backtest.DelayedStrategy

    def spy(inner: Strategy, n: int) -> Strategy:
        seen.append(inner)
        assert n == 2
        return orig(inner, n)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bt_backtest, "DelayedStrategy", spy)
        res = simulate(cfg, data_dir=FIXTURE_DIR, access="validation")
    assert seen
    base = run_golden(BASELINE)
    assert res.equity_after_tax != base.equity_after_tax
    assert res.metrics["n_fills"] == base.metrics["n_fills"]


@pytest.mark.parametrize(
    ("cpus", "n_jobs", "want"),
    [(12, 100, 8), (4, 100, 4), (12, 3, 3), (12, 1, 1), (12, 0, 1), (1, 9, 1)],
)
def test_default_workers(
    monkeypatch: pytest.MonkeyPatch, cpus: int, n_jobs: int, want: int
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    assert default_workers(n_jobs) == want


def test_default_workers_unknown_cpu_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert default_workers(5) == 1


@pytest.mark.skipif((os.cpu_count() or 1) < 4, reason="needs 4 cores for workers=4")
def test_run_jobs_none_one_and_four_workers_agree() -> None:
    cfgs = [
        load_config(
            None,
            [
                "run.strategy=ma_cross",
                'run.strategies=["bt.examples"]',
                "run.start=2023-03-01",
                "run.end=2023-12-31",
                'universe.symbols=["BTCUSDT", "ETHUSDT"]',
                "universe.kind=spot",
                "costs.slippage.model=fixed_bps",
                "costs.slippage.bps=5",
                f"params.fast={fast}",
                f"params.slow={slow}",
            ],
        )
        for fast, slow in ((5, 20), (8, 30), (10, 40))
    ]
    js = [SimJob(c) for c in cfgs]
    from tests.support.make_crosscheck_fixture import CROSSCHECK_DIR

    got = [run_jobs(js, data_dir=CROSSCHECK_DIR, workers=w) for w in (None, 1, 4)]
    assert len({tuple(r.equity_after_tax) for r in got[1]}) == 3
    for other in got[0], got[2]:
        assert [r.config for r in other] == [r.config for r in got[1]]
        assert [r.equity_after_tax for r in other] == [r.equity_after_tax for r in got[1]]
        assert [r.ts for r in other] == [r.ts for r in got[1]]
        for a, b in zip(other, got[1], strict=True):
            assert a.metrics.keys() == b.metrics.keys()
            for k, v in b.metrics.items():
                assert a.metrics[k] == v or (math.isnan(v) and math.isnan(a.metrics[k])), k
