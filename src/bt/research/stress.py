"""Named stress scenarios and their re-runs."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import polars as pl
from pydantic import JsonValue

from bt.analytics.metrics import CurveStats, curve_stats
from bt.core.errors import ConfigError, InvariantError
from bt.data.catalog import Catalog, resolve_source
from bt.data.validate import TIMEFRAME_DELTA, Timeframe
from bt.engine.backtest import (
    _derived_volume_note,  # pyright: ignore[reportPrivateUsage]
)
from bt.research.curves import stitch_curves
from bt.research.grid import MAX_RUNS, check_budget
from bt.research.report import render_stress
from bt.research.simulate import (
    BASELINE,
    SimJob,
    SimResult,
    StressScenario,
    _benchmark_instrument,  # pyright: ignore[reportPrivateUsage]
    _select_instruments,  # pyright: ignore[reportPrivateUsage]
    _select_signals,  # pyright: ignore[reportPrivateUsage]
    check_slice_coverage,
    run_jobs,
)
from bt.research.splits import ResearchAccess, Splits, check_research_access
from bt.research.store import write_research
from bt.runs.config import RunConfig, calendar_of, resolve_config, universe_symbols
from bt.runs.fingerprint import data_fingerprint

_KIND = "stress"
_COST_KEYS: Final = (
    "cost_fees_usdt",
    "cost_slippage_usdt",
    "cost_funding_usdt",
    "cost_tax_usdt",
)

SCENARIOS: Final[tuple[StressScenario, ...]] = (
    StressScenario("fees_2x", fee_mult=2.0),
    StressScenario("slippage_2x", slippage_mult=2.0),
    StressScenario("fees_slippage_2x", fee_mult=2.0, slippage_mult=2.0),
    StressScenario("delay_1bar", extra_delay_bars=1),
    StressScenario("volume_slippage", volume_slippage=True),
    StressScenario("taker_limit_fills", taker_only=True),
)
# Delays in wall-clock time; turned into extra_delay_bars for runs whose bars are shorter.
WALL_CLOCK_SCENARIOS: Final[tuple[tuple[str, timedelta], ...]] = (("delay_1h", timedelta(hours=1)),)
GATE_SCENARIO: Final = "fees_slippage_2x"
GATE_SCENARIOS: Final[tuple[str, ...]] = tuple(
    s.name for s in SCENARIOS if s.name != "taker_limit_fills"
)


@dataclass(frozen=True, slots=True)
class StressResult:
    """Outcome of run_stress.

    Invariants: results[0] is the baseline, then the scenarios in the order given; run_dir
    is None only on a draft and a returned result always has an existing directory.
    """

    run_dir: Path | None
    access: ResearchAccess
    results: tuple[SimResult, ...]
    data_sha256: str
    data_notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class StressedCurve:
    """One scenario's walk-forward test folds stitched into a single curve.

    Invariants: ts and both equity tuples have equal length; ts is strictly increasing;
    costs holds the four cost_*_usdt keys summed over folds.
    """

    scenario: str
    ts: tuple[datetime, ...]
    equity_pre_tax: tuple[float, ...]
    equity_after_tax: tuple[float, ...]
    stats_pre_tax: CurveStats
    stats_after_tax: CurveStats
    costs: Mapping[str, float]
    n_runs: int
    n_liquidated: int
    n_killed: int


def wall_clock_scenarios(timeframe: Timeframe) -> tuple[StressScenario, ...]:
    """Wall-clock delay scenarios for a timeframe, only where bar delta < duration.

    extra_delay_bars = ceil(duration / delta): 12 at 5m, 60 at 1m, 2 at 30m. At 1h and above
    the delay would equal delay_1bar or more, so nothing is added."""
    delta = TIMEFRAME_DELTA[timeframe]
    return tuple(
        StressScenario(name, extra_delay_bars=math.ceil(duration / delta))
        for name, duration in WALL_CLOCK_SCENARIOS
        if delta < duration
    )


def resolve_scenario(name: str, timeframe: Timeframe) -> StressScenario:
    """Like get_scenario, but also knows the wall-clock scenarios that apply at `timeframe`."""
    for s in wall_clock_scenarios(timeframe):
        if s.name == name:
            return s
    if name in {n for n, _ in WALL_CLOCK_SCENARIOS}:
        raise ConfigError(
            f"scenario {name!r} needs bars shorter than its delay; not at {timeframe}"
        )
    return get_scenario(name)


def get_scenario(name: str) -> StressScenario:
    """Return the named scenario; ConfigError if unknown."""
    for s in SCENARIOS:
        if s.name == name:
            return s
    raise ConfigError(f"unknown stress scenario {name!r}; known: {[s.name for s in SCENARIOS]}")


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _check_names(scenarios: Sequence[StressScenario]) -> None:
    seen: set[str] = set()
    for s in scenarios:
        if s.name == BASELINE.name:
            raise ConfigError("scenario name 'baseline' is reserved")
        if s.name in seen:
            raise ConfigError(f"duplicate scenario name {s.name!r}")
        seen.add(s.name)


def _stress_frame(results: tuple[SimResult, ...]) -> pl.DataFrame:
    keys = sorted({k for r in results for k in r.metrics})
    cols: dict[str, pl.Series] = {"scenario": pl.Series("scenario", [r.scenario for r in results])}
    for k in keys:
        vals = [float(r.metrics[k]) if k in r.metrics else None for r in results]
        cols[k] = pl.Series(k, vals, dtype=pl.Float64)
    return pl.DataFrame(cols)


def run_stress(
    config: RunConfig,
    *,
    scenarios: Sequence[StressScenario] = SCENARIOS,
    data_dir: Path = Path("data"),
    research_dir: Path = Path("runs/research"),
    access: ResearchAccess = "design",
    workers: int = 1,
    max_runs: int = MAX_RUNS,
) -> StressResult:
    """Run the baseline then each scenario and write one research directory."""
    check_research_access(
        config.run.start, config.run.end, access, splits=Splits.from_config(config)
    )
    check_slice_coverage(config, access, data_dir)
    if tuple(scenarios) == SCENARIOS:  # the default set also gets the wall-clock delays
        scenarios = (*SCENARIOS, *wall_clock_scenarios(config.run.timeframe))
    _check_names(scenarios)
    check_budget(len(scenarios) + 1, max_runs)
    base = resolve_config(config)
    started_at = _utcnow()

    catalog = Catalog(data_dir, resolve_source(data_dir, base.data.source))
    insts = _select_instruments(catalog, base)
    bench = _benchmark_instrument(catalog, base.run)
    if bench is not None and bench.symbol not in {i.symbol for i in insts}:
        insts = (*insts, bench)
    fp_insts = (*insts, *_select_signals(catalog, base))
    fp = data_fingerprint(catalog, fp_insts, universe_symbols(base)[0][0], base.run.timeframe)

    jobs = [SimJob(base, s, access) for s in (BASELINE, *scenarios)]
    results = tuple(run_jobs(jobs, data_dir=data_dir, workers=workers))
    draft = StressResult(None, access, results, fp.sha256, _derived_volume_note(catalog, fp))

    names: list[JsonValue] = [s.name for s in scenarios]
    key: JsonValue = {"scenarios": names, "access": access}
    summary: JsonValue = {
        "kind": _KIND,
        "access": access,
        "n_runs": len(results),
        "data_sha256": fp.sha256,
        "scenarios": ["baseline", *names],
    }
    path = write_research(
        research_dir,
        _KIND,
        base,
        key,
        fp.sha256,
        started_at,
        frames={"stress": _stress_frame(results)},
        summary=summary,
        report=render_stress(draft),
    )
    return replace(draft, run_dir=path)


def _stitched(scenario: str, runs: Sequence[SimResult], config: RunConfig) -> StressedCurve:
    tf = config.run.timeframe
    cal = calendar_of(config)
    ts, pre = stitch_curves([(r.ts, r.equity_pre_tax) for r in runs])
    ts_a, post = stitch_curves([(r.ts, r.equity_after_tax) for r in runs])
    if ts != ts_a:
        raise InvariantError("pre-tax and after-tax timestamps differ")
    costs = {k: sum(r.metrics[k] for r in runs) for k in _COST_KEYS}
    return StressedCurve(
        scenario=scenario,
        ts=tuple(ts),
        equity_pre_tax=tuple(pre),
        equity_after_tax=tuple(post),
        stats_pre_tax=curve_stats(ts, pre, tf, cal),
        stats_after_tax=curve_stats(ts, post, tf, cal),
        costs=costs,
        n_runs=len(runs),
        n_liquidated=sum(r.liquidated for r in runs),
        n_killed=sum(r.killed for r in runs),
    )


def stress_folds(
    test_configs: Sequence[RunConfig],
    scenarios: Sequence[StressScenario],
    *,
    data_dir: Path = Path("data"),
    access: ResearchAccess = "design",
    workers: int = 1,
) -> tuple[StressedCurve, ...]:
    """Replay test-fold configs under each scenario and stitch them; writes nothing."""
    if not test_configs:
        raise ConfigError("stress_folds: no test configs")
    for c in test_configs:
        check_research_access(c.run.start, c.run.end, access, splits=Splits.from_config(c))
    jobs = [SimJob(c, s, access) for s in scenarios for c in test_configs]
    results = run_jobs(jobs, data_dir=data_dir, workers=workers)
    n = len(test_configs)
    return tuple(
        _stitched(s.name, results[i * n : (i + 1) * n], test_configs[0])
        for i, s in enumerate(scenarios)
    )
