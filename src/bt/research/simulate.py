"""In-memory simulation (spot or perp) with stress scenarios."""

import math
import multiprocessing
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime, time, timedelta
from functools import partial
from pathlib import Path
from typing import Final

import polars as pl

from bt.analytics.benchmark import BENCHMARK_SYMBOL, benchmark_metrics, buy_hold_curve
from bt.analytics.metrics import compute_metrics
from bt.core.errors import ConfigError, DataError, InvariantError, ResearchError
from bt.core.types import Instrument, InstrumentKind
from bt.data.catalog import Catalog, resolve_source
from bt.data.feed import ParquetFeed
from bt.data.validate import Timeframe
from bt.engine.backtest import (
    _book_metrics,  # pyright: ignore[reportPrivateUsage]
    _check_perp_margin,  # pyright: ignore[reportPrivateUsage]
    _engine_pass,  # pyright: ignore[reportPrivateUsage]
    _fresh_tax_parts,  # pyright: ignore[reportPrivateUsage]
    _fy_metrics,  # pyright: ignore[reportPrivateUsage]
    _has_perp,  # pyright: ignore[reportPrivateUsage]
    _open_interest_notes,  # pyright: ignore[reportPrivateUsage]
    _ramp_fractions,  # pyright: ignore[reportPrivateUsage]
    _select_instruments,  # pyright: ignore[reportPrivateUsage]
    _select_signals,  # pyright: ignore[reportPrivateUsage]
    _TaxParts,  # pyright: ignore[reportPrivateUsage]
)
from bt.engine.delay import DelayedStrategy as DelayedStrategy
from bt.engine.loop import EngineConfig, EngineResult
from bt.execution.slippage import FixedBps, SlippageModel, SqrtImpact
from bt.research.splits import ResearchAccess, Splits, check_research_access
from bt.runs.config import RunConfig, resolve_config, universe_symbols
from bt.runs.fingerprint import funding_gaps, window_coverage
from bt.runs.frames import equity_frame
from bt.strategy.base import Strategy
from bt.strategy.registry import build_params, get_strategy


@dataclass(frozen=True, slots=True)
class StressScenario:
    """One cost or timing stress on top of a config.

    Invariants (checked when a scenario is used): fee_mult and slippage_mult are finite and
    >= 0; extra_delay_bars is an int >= 0.
    """

    name: str
    fee_mult: float = 1.0
    taker_only: bool = False
    slippage_mult: float = 1.0
    extra_delay_bars: int = 0
    volume_slippage: bool = False


BASELINE: Final = StressScenario("baseline")
_MAX_AUTO_WORKERS: Final = 8


@dataclass(frozen=True, slots=True)
class SimResult:
    """Outcome of one in-memory run.

    Invariants: `notes` are report lines (e.g. no open-interest data); metrics is a plain
    dict; ts and both equity tuples have equal length; the
    object is picklable; the last equity_after_tax value is the liquidation value (after the
    tax due on closing every open position), equal to the plain after-tax equity when
    close_at_end is true.
    """

    config: RunConfig
    scenario: str
    metrics: Mapping[str, float]
    ts: tuple[datetime, ...]
    equity_pre_tax: tuple[float, ...]
    equity_after_tax: tuple[float, ...]
    liquidated: bool
    killed: bool
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SimJob:
    """One simulation request: a config, a scenario and the access level to check."""

    config: RunConfig
    scenario: StressScenario = BASELINE
    access: ResearchAccess = "design"


def _check_scenario(s: StressScenario) -> None:
    for name, v in (("fee_mult", s.fee_mult), ("slippage_mult", s.slippage_mult)):
        if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) or v < 0:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ConfigError(f"scenario {s.name!r}: {name} must be finite and >= 0, got {v!r}")
    d = s.extra_delay_bars
    if isinstance(d, bool) or not isinstance(d, int) or d < 0:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ConfigError(f"scenario {s.name!r}: extra_delay_bars must be an int >= 0, got {d!r}")


def _scale_fees(inst: Instrument, s: StressScenario) -> Instrument:
    maker = inst.taker_fee if s.taker_only else inst.maker_fee
    return replace(inst, maker_fee=maker * s.fee_mult, taker_fee=inst.taker_fee * s.fee_mult)


def _benchmark_instrument(catalog: Catalog, tf: Timeframe) -> Instrument | None:
    all_insts, _ = catalog.read_instruments()
    for i in all_insts:
        usable = i.kind.value == "spot" and i.venue_symbol == BENCHMARK_SYMBOL
        if usable and catalog.klines_path("spot", tf, BENCHMARK_SYMBOL).is_file():
            return i
    return None


def _window(cfg: RunConfig) -> tuple[datetime, datetime]:
    start = datetime.combine(cfg.run.start, time(0), UTC)
    end = datetime.combine(cfg.run.end + timedelta(days=1), time(0), UTC)  # end is inclusive
    return start, end


def _bench_bars(catalog: Catalog, cfg: RunConfig, bench: Instrument | None) -> pl.DataFrame | None:
    if bench is None:
        return None
    start, end = _window(cfg)
    bars = catalog.read_klines("spot", cfg.run.timeframe, BENCHMARK_SYMBOL, start=start, end=end)
    return bars if bars.height > 0 else None


def _bench_curve(
    bars: pl.DataFrame, bench: Instrument, cfg: RunConfig, s: StressScenario, initial: float
) -> list[float]:
    try:
        return buy_hold_curve(
            bars["open"].to_list(),
            bars["close"].to_list(),
            _scale_fees(bench, s),
            initial,
            cfg.costs.slippage.bps * s.slippage_mult / 10_000,
            cfg.run.close_at_end,
        )
    except InvariantError as exc:
        raise DataError(f"benchmark {BENCHMARK_SYMBOL}: {exc}") from exc


def check_slice_coverage(config: RunConfig, access: ResearchAccess, data_dir: Path) -> None:
    """Raise ResearchError if the active splits leave the slice `access` uses without data.

    The slice is the design set (up to design_end) or, when the window reaches past design_end
    under validation access, the validation set (the days after design_end up to
    validation_end). Judged by the catalog's first and last bar of the universe. A catalog
    without the universe's data is left to the data errors that follow.
    """
    splits = Splits.from_config(config)
    cfg = resolve_config(config)
    try:
        catalog = Catalog(data_dir, resolve_source(data_dir, cfg.data.source))
        ranges = [
            catalog.date_range(market, cfg.run.timeframe, [sym])
            for market, sym in universe_symbols(cfg)
        ]
    except DataError:
        return  # the data errors that follow name the problem
    found = [r for r in ranges if r is not None]
    if not found:
        return
    first, last = min(r[0] for r in found), max(r[1] for r in found)
    if access == "design" or cfg.run.end <= splits.design_end:  # the window stays in design
        name, lo, hi = "design", None, splits.design_end
        empty = first > hi
    else:
        name, lo, hi = "validation", splits.validation_start, splits.validation_end
        empty = first > hi or last < lo
    if empty:
        span = f"..{hi}" if lo is None else f"{lo}..{hi}"
        raise ResearchError(
            f"the {name} slice {span} has no catalog data for the universe "
            f"(data covers {first}..{last}); "
            + (
                "the splits are the defaults"
                if splits.is_default
                else f"set research.splits (design_end {splits.design_end}, "
                f"validation_end {splits.validation_end})"
            )
        )


def simulate(
    config: RunConfig,
    *,
    data_dir: Path = Path("data"),
    access: ResearchAccess = "design",
    scenario: StressScenario = BASELINE,
) -> SimResult:
    """Run one backtest (spot or perp) in memory under `scenario`; no files, no clock."""
    check_research_access(
        config.run.start, config.run.end, access, splits=Splits.from_config(config)
    )
    cfg = resolve_config(config)
    # A plugin without on_liquidation on a perp run is refused before any data is read.
    parts = _fresh_tax_parts(cfg)
    _check_scenario(scenario)

    catalog = Catalog(data_dir, resolve_source(data_dir, cfg.data.source))
    insts = tuple(_scale_fees(i, scenario) for i in _select_instruments(catalog, cfg))
    signals = _select_signals(catalog, cfg)
    perp = _has_perp(cfg)
    if perp:
        _check_perp_margin(
            [i for i in insts if i.kind == InstrumentKind.PERP], cfg.engine.perp_leverage
        )
    market, tf = universe_symbols(cfg)[0][0], cfg.run.timeframe

    strategy_cls = get_strategy(cfg.run.strategy, cfg.run.strategies)
    params = build_params(strategy_cls, cfg.params)

    def build_strategy() -> Strategy:
        # Fresh per pass: strategies are stateful.
        return strategy_cls(params, insts)

    warmup = build_strategy().warmup_bars()
    start, end = _window(cfg)

    bps = cfg.costs.slippage.bps * scenario.slippage_mult
    initial = cfg.run.initial_equity
    kill = cfg.engine.max_drawdown_kill
    ecfg = EngineConfig(
        cfg.run.close_at_end,
        None if kill == "off" else kill,
        cfg.engine.rebalance_band,
        cfg.engine.global_max_leverage,
        buy_buffer=bps / 10_000 + cfg.engine.gap_buffer,
        delisted_mark=cfg.engine.delisted_mark,
        same_step_proceeds=cfg.engine.same_step_proceeds,
    )

    feeds: list[ParquetFeed] = []

    def one_pass(p: _TaxParts | None) -> EngineResult:
        feed = ParquetFeed(catalog, insts, tf, start, end, warmup_bars=warmup, signals=signals)
        feeds.append(feed)
        model: SlippageModel = SqrtImpact() if scenario.volume_slippage else FixedBps(bps)
        return _engine_pass(
            cfg,
            insts,
            build_strategy(),
            feed,
            ecfg,
            initial,
            p,
            p,
            model,
            scenario.extra_delay_bars,
        )

    # With a tax model the pre-tax curve is its own tax-off pass; tax none runs once.
    pre_tax = None if parts is None else one_pass(None)
    result = one_pass(parts)

    metrics = compute_metrics(
        result, tf, initial, cfg.run.report_fx, pre_tax=pre_tax, ramp=_ramp_fractions(cfg)
    )
    metrics.update(_fy_metrics(result, parts))
    equity = equity_frame(result, tf, pre_tax=pre_tax)
    bench = _benchmark_instrument(catalog, tf)
    bars = _bench_bars(catalog, cfg, bench)
    if bench is not None and bars is not None:
        curve = _bench_curve(bars, bench, cfg, scenario, initial)
        try:
            metrics.update(
                benchmark_metrics(
                    equity["ts"].to_list(),
                    equity["equity_after_tax"].to_list(),
                    bars["ts"].to_list(),
                    curve,
                    tf,
                )
            )
        except InvariantError as exc:
            raise DataError(f"benchmark {BENCHMARK_SYMBOL}: {exc}") from exc
    cov = window_coverage(catalog, insts, market, tf, start, end)
    metrics["missing_bars"] = float(sum(c.missing for c in cov))
    if perp:
        metrics["missing_funding"] = float(
            sum(n for _, n in funding_gaps(catalog, insts, start, end))
        )
        metrics["maint_margin_rate"] = max(
            i.maint_margin_rate for i in insts if i.kind == InstrumentKind.PERP
        )
    metrics.update(_book_metrics(result))

    return SimResult(
        config=cfg,
        scenario=scenario.name,
        metrics=dict(metrics),
        ts=tuple(equity["ts"].to_list()),
        equity_pre_tax=tuple(equity["equity_pre_tax"].to_list()),
        equity_after_tax=_judged_after_tax(equity["equity_after_tax"].to_list(), metrics),
        liquidated=result.liquidated,
        killed=result.killed_at is not None,
        notes=_open_interest_notes(feeds[-1]),
    )


def _judged_after_tax(curve: list[float], metrics: Mapping[str, float]) -> tuple[float, ...]:
    """The after-tax curve research judges: its last value is the liquidation value (the
    after-tax equity less the tax due if every open position were closed at the last close)."""
    if metrics.get("deferred_tax_usdt", 0.0) > 0.0:
        curve = [*curve[:-1], metrics["final_equity_usdt_after_tax_liquidation"]]
    return tuple(curve)


def _run_job(data_dir: Path, job: SimJob) -> SimResult:
    return simulate(job.config, data_dir=data_dir, access=job.access, scenario=job.scenario)


def default_workers(n_jobs: int) -> int:
    """Worker count for `n_jobs` jobs: min(cpu count, n_jobs, 8), at least 1."""
    return max(1, min(os.cpu_count() or 1, n_jobs, _MAX_AUTO_WORKERS))


def run_jobs(
    jobs: Sequence[SimJob], *, data_dir: Path = Path("data"), workers: int | None = None
) -> list[SimResult]:
    """Run jobs and return results in job order; the results do not depend on `workers`.

    workers=None means default_workers(len(jobs)). More than one effective worker (never more
    than there are jobs) uses a spawn process pool; otherwise the jobs run in this process.
    """
    cpus = os.cpu_count() or 1
    if workers is None:
        workers = default_workers(len(jobs))
    elif isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= cpus:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ConfigError(f"workers must be an int in [1, {cpus}], got {workers!r}")
    worker = partial(_run_job, data_dir)
    pool_size = min(workers, len(jobs))
    if pool_size <= 1:
        return [worker(j) for j in jobs]
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=pool_size, mp_context=ctx) as executor:
        return list(executor.map(worker, jobs))


def benchmark_curve(
    config: RunConfig,
    *,
    data_dir: Path = Path("data"),
    access: ResearchAccess = "design",
) -> tuple[list[datetime], list[float]] | None:
    """Buy-and-hold BTCUSDT spot curve over the run window, or None without usable data."""
    check_research_access(
        config.run.start, config.run.end, access, splits=Splits.from_config(config)
    )
    cfg = resolve_config(config)
    catalog = Catalog(data_dir, resolve_source(data_dir, cfg.data.source))
    bench = _benchmark_instrument(catalog, cfg.run.timeframe)
    bars = _bench_bars(catalog, cfg, bench)
    if bench is None or bars is None:
        return None
    initial = cfg.run.initial_equity
    curve = _bench_curve(bars, bench, cfg, BASELINE, initial)
    return bars["ts"].to_list(), curve
