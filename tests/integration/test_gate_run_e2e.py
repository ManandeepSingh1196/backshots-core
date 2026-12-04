"""run_gate end to end on the crosscheck fixture (ticket T063)."""

import datetime as dt
import math
from dataclasses import replace
from pathlib import Path
from shutil import copytree

import pytest

from bt.data.catalog import Catalog
from bt.research.curves import stitch_curves
from bt.research.gate_run import GatePlan, plan_runs, run_gate
from bt.research.grid import ParamGrid, grid_index
from bt.research.simulate import BASELINE, StressScenario, simulate
from bt.research.splits import walk_forward_folds
from bt.research.store import VOLATILE_FILES
from bt.research.stress import GATE_SCENARIO, get_scenario
from bt.runs.config import RunConfig, load_config
from bt.strategy import registry
from tests.support.examples import EXAMPLES_SOURCE
from tests.support.make_crosscheck_fixture import CROSSCHECK_DIR
from tests.support.perp_research import build_perp_research_catalog
from tests.support.script_mixed import HedgeOnce
from tests.support.tax_settings import PER_DISPOSAL_SET

BASE = [
    "run.strategy=ma_cross",
    f'run.strategies=["{EXAMPLES_SOURCE}"]',
    "run.start=2023-01-01",
    "run.end=2023-12-31",
    'universe.symbols=["BTCUSDT", "ETHUSDT"]',
    "universe.kind=spot",
    "costs.slippage.model=fixed_bps",
    "costs.slippage.bps=5",
    "costs.tax.model=none",
]
GRID = ParamGrid(axes=(("fast", (10, 20)), ("slow", (50, 100))))
PLAN = GatePlan(dt.date(2023, 1, 1), dt.date(2023, 12, 31), 6, 2)


def cfg() -> RunConfig:
    return load_config(None, BASE)


def window(c: RunConfig, start: dt.date, end: dt.date) -> RunConfig:
    return c.model_copy(update={"run": c.run.model_copy(update={"start": start, "end": end})})


def go(tmp: Path, workers: int = 1):
    return run_gate(
        cfg(),
        GRID,
        prior_trials=1,
        access="design",
        plan=PLAN,
        data_dir=CROSSCHECK_DIR,
        research_dir=tmp,
        workers=workers,
    )


def stitched(scn: StressScenario) -> tuple[list[float], list[float]]:
    folds = walk_forward_folds(PLAN.walk_start, PLAN.walk_end, 6, 2)
    sims = [
        simulate(window(cfg(), f.test_start, f.test_end), data_dir=CROSSCHECK_DIR, scenario=scn)
        for f in folds
    ]
    _, pre = stitch_curves([(s.ts, s.equity_pre_tax) for s in sims])
    _, post = stitch_curves([(s.ts, s.equity_after_tax) for s in sims])
    return pre, post


def test_end_to_end(tmp_path: Path) -> None:
    r = go(tmp_path)
    assert r.result.verdict in {"pass", "fail"}
    assert all(i.status in {"pass", "fail"} for i in r.result.items[1:])
    assert r.n_trials == 5
    assert len(r.walkforward.folds) == 3
    assert r.evidence.n_runs == plan_runs(4, 3, 5) == 38
    assert r.run_dir is not None
    assert r.run_dir.is_dir()
    report = (r.run_dir / "report.txt").read_text()
    assert "tax model: none" in report
    assert "not modelled; after-tax = pre-tax" in report
    assert "gate thresholds: defaults" in report
    assert r.evidence.oos_sharpe.after_tax == pytest.approx(
        r.evidence.oos_sharpe.pre_tax, abs=1e-12
    )
    assert r.oos_costs is r.fixed.costs
    assert r.stability.chosen_index == grid_index(GRID, cfg())
    assert len(r.regimes) == 4
    assert len(r.evidence.regime_returns) == 4
    assert any(math.isnan(m.pre_tax) for m in r.evidence.regime_returns)

    pre, post = stitched(BASELINE)
    assert list(r.fixed.equity_pre_tax) == pre
    assert list(r.fixed.equity_after_tax) == post
    assert r.evidence.oos_sharpe.pre_tax == r.fixed.stats_pre_tax.sharpe
    assert r.evidence.selection_sharpe.pre_tax == r.walkforward.stats_pre_tax.sharpe

    s_pre, _ = stitched(get_scenario(GATE_SCENARIO))
    curve = next(c for c in r.stressed if c.scenario == GATE_SCENARIO)
    assert list(curve.equity_pre_tax) == s_pre
    assert r.evidence.stress_sharpe.pre_tax == curve.stats_pre_tax.sharpe


def test_workers_parity(tmp_path: Path) -> None:
    a = go(tmp_path / "a", 1)
    b = go(tmp_path / "b", 2)
    assert a.run_dir is not None
    assert b.run_dir is not None
    fa = {f.name: f.read_bytes() for f in a.run_dir.iterdir() if f.name not in VOLATILE_FILES}
    fb = {f.name: f.read_bytes() for f in b.run_dir.iterdir() if f.name not in VOLATILE_FILES}
    assert fa.keys() == fb.keys()
    assert {"gate.parquet", "report.txt", "summary.json"} <= fa.keys()
    assert fa == fb


def test_gate_reports_incompatible_benchmark_quote(tmp_path: Path) -> None:
    data = tmp_path / "data"
    copytree(CROSSCHECK_DIR, data)
    catalog = Catalog(data)
    instruments, fetched_at = catalog.read_instruments()
    catalog.write_instruments(
        tuple(replace(i, quote="EUR") if i.symbol == "ETHUSDT" else i for i in instruments),
        fetched_at,
    )
    config = load_config(None, [*BASE, 'universe.symbols=["ETHUSDT"]', "run.base_currency=EUR"])
    gate = run_gate(
        config, GRID, prior_trials=1, access="design", plan=PLAN, data_dir=data,
        research_dir=tmp_path / "research",
    )  # fmt: skip
    benchmark = next(item for item in gate.result.items if item.id == "btc_relative")
    assert benchmark.status == gate.result.verdict == "fail"
    assert benchmark.note == "BTCUSDT quote 'USDT' does not match run.base_currency 'EUR'"
    assert gate.run_dir is not None
    assert benchmark.note in (gate.run_dir / "report.txt").read_text()


def test_perp_gate_with_tax_runs_end_to_end(tmp_path: Path) -> None:
    data = build_perp_research_catalog(tmp_path / "data")
    perp = load_config(
        None,
        [
            *[b for b in BASE if not b.startswith(("universe.kind", "costs.tax"))],
            "universe.kind=perp",
            "engine.perp_leverage=2",
            PER_DISPOSAL_SET,
        ],
    )
    r = run_gate(
        perp,
        GRID,
        prior_trials=1,
        access="design",
        plan=PLAN,
        data_dir=data,
        research_dir=tmp_path / "research",
    )
    assert r.evidence.n_perp_runs == r.evidence.n_runs == plan_runs(4, 3, 5)
    assert r.result.verdict in {"pass", "fail"}
    assert r.run_dir is not None
    report = (r.run_dir / "report.txt").read_text()
    assert "tax model: per_disposal" in report
    assert "tax not modelled" not in report
    assert "perp runs: 38" in report
    assert "scope: spot and perps" in report
    assert "after-tax" in report
    # the taxed curve is below the pre-tax one by the tax paid (never above it)
    assert r.fixed.equity_after_tax[-1] <= r.fixed.equity_pre_tax[-1] + 1e-9
    assert not math.isnan(r.evidence.oos_sharpe.after_tax)
    # the benchmark stays BTCUSDT spot
    assert not math.isnan(r.evidence.btc_sharpe)


def test_mixed_gate_runs_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A hedged spot + perp universe through the whole gate (T104)."""
    reg = dict(registry._REGISTRY)  # pyright: ignore[reportPrivateUsage]
    reg["test_hedge_once"] = HedgeOnce
    monkeypatch.setattr(registry, "_REGISTRY", reg)
    data = build_perp_research_catalog(tmp_path / "data")
    mixed = load_config(
        None,
        [
            "run.strategy=test_hedge_once",
            "run.start=2023-01-01",
            "run.end=2023-12-31",
            "run.initial_equity=10000",
            'universe.spot=["BTCUSDT"]',
            'universe.perp=["BTCUSDT"]',
            "engine.perp_wallet=3000",
            "engine.perp_leverage=2",
            "costs.slippage.model=fixed_bps",
            "costs.slippage.bps=5",
            PER_DISPOSAL_SET,
        ],
    )
    grid = ParamGrid(axes=(("frac", (0.1, 0.2)),))
    r = run_gate(
        mixed,
        grid,
        prior_trials=1,
        access="design",
        plan=PLAN,
        data_dir=data,
        research_dir=tmp_path / "research",
        workers=1,
    )
    assert r.evidence.n_perp_runs == r.evidence.n_runs  # a perp book counts as a perp run
    assert r.result.verdict in {"pass", "fail"}
    assert r.run_dir is not None
    report = (r.run_dir / "report.txt").read_text()
    assert "tax model: per_disposal" in report
    assert not math.isnan(r.evidence.oos_sharpe.after_tax)
    assert not math.isnan(r.evidence.btc_sharpe)  # the BTCUSDT spot benchmark still applies
