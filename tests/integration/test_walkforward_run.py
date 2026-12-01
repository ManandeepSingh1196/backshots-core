"""run_walkforward end to end on the crosscheck fixture (ticket T059)."""

import datetime as dt
import math
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import polars as pl

from bt.analytics.metrics import curve_stats
from bt.research.curves import stitch_curves
from bt.research.grid import ParamGrid
from bt.research.report import render_walkforward
from bt.research.simulate import simulate
from bt.research.splits import walk_forward_folds
from bt.research.store import VOLATILE_FILES
from bt.research.walkforward import SELECTION_METRIC, run_walkforward, select_best
from bt.runs.config import RunConfig, load_config
from tests.support.examples import EXAMPLES_SOURCE
from tests.support.make_crosscheck_fixture import CROSSCHECK_DIR
from tests.support.perp_research import build_perp_research_catalog
from tests.support.stats import same_stats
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
]
GRID = ParamGrid(axes=(("fast", (10, 20)), ("slow", (100,))))


def base() -> RunConfig:
    return load_config(None, BASE)


def window(cfg: RunConfig, start: dt.date, end: dt.date) -> RunConfig:
    return cfg.model_copy(update={"run": cfg.run.model_copy(update={"start": start, "end": end})})


def files(d: Path) -> dict[str, bytes]:
    return {f.name: f.read_bytes() for f in d.iterdir() if f.name not in VOLATILE_FILES}


def same(a: Mapping[str, float], b: Mapping[str, float]) -> bool:
    return a.keys() == b.keys() and all(
        a[k] == b[k] or (math.isnan(a[k]) and math.isnan(b[k])) for k in a
    )


def go(tmp: Path, workers: int = 1):
    return run_walkforward(
        base(),
        GRID,
        data_dir=CROSSCHECK_DIR,
        research_dir=tmp,
        train_months=6,
        test_months=2,
        workers=workers,
    )


def test_folds_runs_and_selection(tmp_path: Path) -> None:
    r = go(tmp_path)
    assert len(r.folds) == 3
    starts = [f.fold.test_start for f in r.folds]
    assert starts == [dt.date(2023, 7, 1), dt.date(2023, 9, 1), dt.date(2023, 11, 1)]
    assert r.folds[-1].fold.test_end == dt.date(2023, 12, 31)
    assert r.n_runs == 9
    folds = walk_forward_folds(dt.date(2023, 1, 1), dt.date(2023, 12, 31), 6, 2)
    for fr, f in zip(r.folds, folds, strict=True):
        scores: list[float] = []
        for fast in (10, 20):
            c = load_config(None, [*BASE, f"params.fast={fast}", "params.slow=100"])
            s = simulate(window(c, f.train_start, f.train_end), data_dir=CROSSCHECK_DIR)
            scores.append(s.metrics[SELECTION_METRIC])
        pick = select_best(scores)
        assert fr.selected_index == pick
        assert fr.train_score == scores[pick] or (
            math.isnan(fr.train_score) and math.isnan(scores[pick])
        )
        c = load_config(None, [*BASE, f"params.fast={(10, 20)[pick]}", "params.slow=100"])
        want = simulate(window(c, f.test_start, f.test_end), data_dir=CROSSCHECK_DIR)
        assert same(fr.test.metrics, want.metrics)
        assert fr.test.equity_after_tax == want.equity_after_tax


def test_stitched_and_parquet(tmp_path: Path) -> None:
    r = go(tmp_path)
    assert r.run_dir is not None
    assert (r.run_dir / "report.txt").read_text() == render_walkforward(replace(r, run_dir=None))
    ts, pre = stitch_curves([(f.test.ts, f.test.equity_pre_tax) for f in r.folds])
    assert list(r.ts) == ts
    assert list(r.equity_pre_tax) == pre
    assert same_stats(r.stats_pre_tax, curve_stats(ts, pre, "1d"))
    df = pl.read_parquet(r.run_dir / "walkforward.parquet")
    assert df.height == 3
    assert df["test_start"].to_list() == [f.fold.test_start for f in r.folds]
    assert df["selected_index"].to_list() == [f.selected_index for f in r.folds]
    assert "params" in df.columns
    assert "train_score" in df.columns
    assert set(r.benchmark) >= {"benchmark_sharpe", "benchmark_correlation"}


def test_workers_parity(tmp_path: Path) -> None:
    a = go(tmp_path / "a", 1)
    b = go(tmp_path / "b", 2)
    assert a.run_dir is not None
    assert b.run_dir is not None
    assert files(a.run_dir) == files(b.run_dir)


def test_walkforward_runs_a_perp_config_with_tax(tmp_path: Path) -> None:
    data = build_perp_research_catalog(tmp_path / "data")
    perp = load_config(
        None,
        [*BASE, "universe.kind=perp", "engine.perp_leverage=2", PER_DISPOSAL_SET],
    )
    r = run_walkforward(
        perp,
        ParamGrid(axes=(("fast", (5, 8)), ("slow", (20, 30)))),
        data_dir=data,
        research_dir=tmp_path / "research",
        train_months=6,
        test_months=2,
    )
    assert len(r.folds) == 3
    assert r.run_dir is not None
    assert r.stats_after_tax.total_return <= r.stats_pre_tax.total_return + 1e-12
    assert "  tax: " in (r.run_dir / "report.txt").read_text()
