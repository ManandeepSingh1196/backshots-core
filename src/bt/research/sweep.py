"""Bounded parameter sweep with a deterministic output directory."""

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from pydantic import JsonValue

from bt.data.catalog import Catalog, resolve_source
from bt.research.grid import MAX_RUNS, ParamGrid, expand_grid
from bt.research.report import render_sweep
from bt.research.simulate import (
    SimJob,
    SimResult,
    _benchmark_instrument,  # pyright: ignore[reportPrivateUsage]
    _select_instruments,  # pyright: ignore[reportPrivateUsage]
    _select_signals,  # pyright: ignore[reportPrivateUsage]
    check_slice_coverage,
    run_jobs,
)
from bt.research.splits import ResearchAccess, Splits, check_research_access
from bt.research.store import write_research
from bt.runs.config import RunConfig, resolve_config, universe_symbols
from bt.runs.fingerprint import canonical_json, data_fingerprint

_KIND = "sweep"


@dataclass(frozen=True, slots=True)
class SweepResult:
    """Outcome of a sweep.

    Invariants: results are in grid index order; run_dir is None only on a draft and a
    returned result always has an existing directory.
    """

    run_dir: Path | None
    access: ResearchAccess
    grid: ParamGrid
    results: tuple[SimResult, ...]
    data_sha256: str


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _key(grid: ParamGrid, access: ResearchAccess) -> JsonValue:
    axes: list[JsonValue] = [[name, list(values)] for name, values in grid.axes]
    return {"axes": axes, "access": access}


def _results_frame(results: tuple[SimResult, ...]) -> pl.DataFrame:
    keys = sorted({k for r in results for k in r.metrics})
    cols: dict[str, pl.Series] = {
        "index": pl.Series("index", range(len(results)), dtype=pl.Int64),
        "params": pl.Series("params", [canonical_json(r.config.params) for r in results]),
    }
    for k in keys:
        vals = [float(r.metrics[k]) if k in r.metrics else None for r in results]
        cols[k] = pl.Series(k, vals, dtype=pl.Float64)
    return pl.DataFrame(cols)


def run_sweep(
    config: RunConfig,
    grid: ParamGrid,
    *,
    data_dir: Path = Path("data"),
    research_dir: Path = Path("runs/research"),
    access: ResearchAccess = "design",
    workers: int = 1,
    max_runs: int = MAX_RUNS,
) -> SweepResult:
    """Run every grid point and write one research directory; returns the result with its path."""
    check_research_access(
        config.run.start, config.run.end, access, splits=Splits.from_config(config)
    )
    check_slice_coverage(config, access, data_dir)
    configs = expand_grid(grid, config, max_runs)
    base = resolve_config(config)
    started_at = _utcnow()

    catalog = Catalog(data_dir, resolve_source(data_dir, base.data.source))
    insts = _select_instruments(catalog, base)
    bench = _benchmark_instrument(catalog, base.run.timeframe)
    if bench is not None and bench.symbol not in {i.symbol for i in insts}:
        insts = (*insts, bench)
    fp_insts = (*insts, *_select_signals(catalog, base))
    fp = data_fingerprint(catalog, fp_insts, universe_symbols(base)[0][0], base.run.timeframe)

    results = tuple(
        run_jobs([SimJob(c, access=access) for c in configs], data_dir=data_dir, workers=workers)
    )
    draft = SweepResult(None, access, grid, results, fp.sha256)

    key = _key(grid, access)
    summary: JsonValue = {
        "kind": _KIND,
        "access": access,
        "n_runs": len(results),
        "data_sha256": fp.sha256,
        "params_axes": [[name, list(values)] for name, values in grid.axes],
    }
    path = write_research(
        research_dir,
        _KIND,
        base,
        key,
        fp.sha256,
        started_at,
        frames={"results": _results_frame(results)},
        summary=summary,
        report=render_sweep(draft),
    )
    return replace(draft, run_dir=path)
