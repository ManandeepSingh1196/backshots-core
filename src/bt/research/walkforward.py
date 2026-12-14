"""Walk-forward selection and stitched out-of-sample curve."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final

import polars as pl
from pydantic import JsonValue

from bt.analytics.benchmark import benchmark_metrics
from bt.analytics.metrics import BENCHMARK_KEYS, CurveStats, curve_stats
from bt.core.errors import ResearchError
from bt.data.catalog import Catalog, resolve_source
from bt.research.curves import stitch_curves
from bt.research.grid import MAX_RUNS, ParamGrid, check_budget, expand_grid
from bt.research.report import render_walkforward
from bt.research.simulate import (
    SimJob,
    SimResult,
    _benchmark_instrument,  # pyright: ignore[reportPrivateUsage]
    _select_instruments,  # pyright: ignore[reportPrivateUsage]
    _select_signals,  # pyright: ignore[reportPrivateUsage]
    benchmark_curve,
    check_slice_coverage,
    run_jobs,
)
from bt.research.splits import (
    Fold,
    ResearchAccess,
    Splits,
    check_research_access,
    walk_forward_folds,
)
from bt.research.store import write_research
from bt.runs.config import RunConfig, calendar_of, resolve_config, universe_symbols
from bt.runs.fingerprint import canonical_json, data_fingerprint

SELECTION_METRIC: Final = "sharpe_after_tax"
_KIND = "walkforward"


@dataclass(frozen=True, slots=True)
class FoldResult:
    """One fold's outcome.

    Invariants: selected_index and train_score come from train metrics only; test is the
    selected config simulated on the fold's test window.
    """

    fold: Fold
    selected_index: int
    train_score: float
    test: SimResult


@dataclass(frozen=True, slots=True)
class WalkForwardResult:
    """Outcome of a walk-forward run.

    Invariants: folds in order; the stitched curves are the fold test curves chained;
    n_runs counts train and test sims; run_dir is None only on a draft and a returned
    result always has an existing directory.
    """

    run_dir: Path | None
    access: ResearchAccess
    grid: ParamGrid
    folds: tuple[FoldResult, ...]
    ts: tuple[datetime, ...]
    equity_pre_tax: tuple[float, ...]
    equity_after_tax: tuple[float, ...]
    stats_pre_tax: CurveStats
    stats_after_tax: CurveStats
    benchmark: Mapping[str, float]
    n_runs: int
    n_liquidated: int
    n_killed: int
    data_sha256: str


def _utcnow() -> datetime:
    return datetime.now(UTC)


def select_best(scores: Sequence[float]) -> int:
    """Index of the highest finite score, lowest index on a tie; no finite score raises."""
    best = -1
    for i, s in enumerate(scores):
        if math.isfinite(s) and (best < 0 or s > scores[best]):
            best = i
    if best < 0:
        raise ResearchError("no finite score to select from")
    return best


def _key(grid: ParamGrid, access: ResearchAccess, train_months: int, test_months: int) -> JsonValue:
    axes: list[JsonValue] = [[name, list(values)] for name, values in grid.axes]
    return {
        "axes": axes,
        "access": access,
        "train_months": train_months,
        "test_months": test_months,
    }


def _in_window(cfg: RunConfig, start: date, end: date) -> RunConfig:
    run = cfg.run.model_copy(update={"start": start, "end": end})
    return resolve_config(cfg.model_copy(update={"run": run}))


def _score(r: SimResult) -> float:
    return float(r.metrics.get(SELECTION_METRIC, math.nan))


def _json_float(v: float) -> JsonValue:
    return v if math.isfinite(v) else None


def _stats_json(s: CurveStats) -> JsonValue:
    return {
        "total_return": _json_float(s.total_return),
        "cagr": _json_float(s.cagr),
        "vol_annual": _json_float(s.vol_annual),
        "sharpe": _json_float(s.sharpe),
        "sortino": _json_float(s.sortino),
        "max_drawdown": _json_float(s.max_drawdown),
    }


def _frame(folds: tuple[FoldResult, ...]) -> pl.DataFrame:
    keys = sorted({k for f in folds for k in f.test.metrics})
    cols: dict[str, pl.Series] = {
        "fold": pl.Series("fold", [f.fold.index for f in folds], dtype=pl.Int64),
        "train_start": pl.Series("train_start", [f.fold.train_start for f in folds]),
        "train_end": pl.Series("train_end", [f.fold.train_end for f in folds]),
        "test_start": pl.Series("test_start", [f.fold.test_start for f in folds]),
        "test_end": pl.Series("test_end", [f.fold.test_end for f in folds]),
        "selected_index": pl.Series(
            "selected_index", [f.selected_index for f in folds], dtype=pl.Int64
        ),
        "params": pl.Series("params", [canonical_json(f.test.config.params) for f in folds]),
        "train_score": pl.Series("train_score", [f.train_score for f in folds], dtype=pl.Float64),
    }
    for k in keys:
        vals = [float(f.test.metrics[k]) if k in f.test.metrics else None for f in folds]
        cols[f"test_{k}"] = pl.Series(f"test_{k}", vals, dtype=pl.Float64)
    return pl.DataFrame(cols)


def run_walkforward(
    config: RunConfig,
    grid: ParamGrid,
    *,
    data_dir: Path = Path("data"),
    research_dir: Path = Path("runs/research"),
    access: ResearchAccess = "design",
    train_months: int = 24,
    test_months: int = 6,
    workers: int = 1,
    max_runs: int = MAX_RUNS,
) -> WalkForwardResult:
    """Select on each train window, run on the next test window, stitch and write the result."""
    check_research_access(
        config.run.start, config.run.end, access, splits=Splits.from_config(config)
    )
    check_slice_coverage(config, access, data_dir)
    folds = walk_forward_folds(config.run.start, config.run.end, train_months, test_months)
    n_folds = len(folds)
    check_budget(grid.size * n_folds + n_folds, max_runs)
    base = resolve_config(config)
    started_at = _utcnow()
    configs = expand_grid(grid, base, max_runs)

    catalog = Catalog(data_dir, resolve_source(data_dir, base.data.source))
    insts = _select_instruments(catalog, base)
    bench = _benchmark_instrument(catalog, base.run)
    if bench is not None and bench.symbol not in {i.symbol for i in insts}:
        insts = (*insts, bench)
    fp_insts = (*insts, *_select_signals(catalog, base))
    fp = data_fingerprint(catalog, fp_insts, universe_symbols(base)[0][0], base.run.timeframe)

    train_jobs = [
        SimJob(_in_window(c, f.train_start, f.train_end), access=access)
        for f in folds
        for c in configs
    ]
    train = run_jobs(train_jobs, data_dir=data_dir, workers=workers)
    n = grid.size
    # every selection is made here, from train results alone, before any test job exists
    picks = [select_best([_score(r) for r in train[k * n : (k + 1) * n]]) for k in range(n_folds)]
    test_jobs = [
        SimJob(_in_window(configs[picks[k]], f.test_start, f.test_end), access=access)
        for k, f in enumerate(folds)
    ]
    tests = run_jobs(test_jobs, data_dir=data_dir, workers=workers)

    fold_results = tuple(
        FoldResult(f, picks[k], _score(train[k * n + picks[k]]), tests[k])
        for k, f in enumerate(folds)
    )
    ts, pre = stitch_curves([(t.ts, t.equity_pre_tax) for t in tests])
    _, post = stitch_curves([(t.ts, t.equity_after_tax) for t in tests])
    tf = base.run.timeframe
    cal = calendar_of(base)
    stats_pre = curve_stats(ts, pre, tf, cal)
    stats_post = curve_stats(ts, post, tf, cal)

    span = _in_window(base, folds[0].test_start, folds[-1].test_end)
    bcurve = benchmark_curve(span, data_dir=data_dir, access=access)
    bench_stats: dict[str, float]
    if bcurve is None:
        bench_stats = dict.fromkeys(BENCHMARK_KEYS, math.nan)
    else:
        bench_stats = benchmark_metrics(ts, post, bcurve[0], bcurve[1], tf, cal)

    sims = [*train, *tests]
    draft = WalkForwardResult(
        run_dir=None,
        access=access,
        grid=grid,
        folds=fold_results,
        ts=tuple(ts),
        equity_pre_tax=tuple(pre),
        equity_after_tax=tuple(post),
        stats_pre_tax=stats_pre,
        stats_after_tax=stats_post,
        benchmark=bench_stats,
        n_runs=len(sims),
        n_liquidated=sum(1 for s in sims if s.liquidated),
        n_killed=sum(1 for s in sims if s.killed),
        data_sha256=fp.sha256,
    )

    key = _key(grid, access, train_months, test_months)
    summary: JsonValue = {
        "kind": _KIND,
        "access": access,
        "n_runs": draft.n_runs,
        "n_folds": n_folds,
        "n_liquidated": draft.n_liquidated,
        "n_killed": draft.n_killed,
        "data_sha256": fp.sha256,
        "train_months": train_months,
        "test_months": test_months,
        "params_axes": [[name, list(values)] for name, values in grid.axes],
        "stats_pre_tax": _stats_json(stats_pre),
        "stats_after_tax": _stats_json(stats_post),
        "benchmark": {k: _json_float(v) for k, v in sorted(bench_stats.items())},
    }
    path = write_research(
        research_dir,
        _KIND,
        base,
        key,
        fp.sha256,
        started_at,
        frames={"walkforward": _frame(fold_results)},
        summary=summary,
        report=render_walkforward(draft),
    )
    return replace(draft, run_dir=path)
