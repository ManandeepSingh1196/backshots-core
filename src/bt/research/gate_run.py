"""Gate run: plan, containers and the nine-step evidence collection."""

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
from pydantic import JsonValue

from bt.analytics.benchmark import BENCHMARK_SYMBOL, benchmark_metrics
from bt.analytics.metrics import PERIODS_PER_YEAR, daily_points
from bt.core.calendar import ALWAYS_OPEN, Calendar
from bt.core.errors import ConfigError, ResearchError
from bt.data.catalog import Catalog, resolve_source
from bt.data.validate import Timeframe
from bt.engine.backtest import (
    _benchmark_instrument,  # pyright: ignore[reportPrivateUsage]
)
from bt.research.curves import RegimeRow, regime_table
from bt.research.deflated import DeflatedSharpe, deflated_sharpe
from bt.research.gate import (
    GATE_THRESHOLDS,
    GateEvidence,
    GateItem,
    GateResult,
    GateThresholds,
    Measure,
    evaluate_gate,
)
from bt.research.grid import (
    MAX_RUNS,
    ParamGrid,
    StabilityResult,
    check_budget,
    expand_grid,
    grid_index,
    stability_check,
)
from bt.research.report import render_gate
from bt.research.simulate import (
    BASELINE,
    SimJob,
    SimResult,
    benchmark_curve,
    check_slice_coverage,
    run_jobs,
)
from bt.research.splits import (
    VALIDATION_END,
    ResearchAccess,
    Splits,
    check_research_access,
    walk_forward_folds,
)
from bt.research.store import write_research
from bt.research.stress import (
    GATE_SCENARIO,
    GATE_SCENARIOS,
    StressedCurve,
    get_scenario,
    stress_folds,
)
from bt.research.walkforward import (
    WalkForwardResult,
    _in_window,  # pyright: ignore[reportPrivateUsage]
    run_walkforward,
)
from bt.runs.config import RunConfig, calendar_of, regimes_of, resolve_config, universe_symbols
from bt.runs.fingerprint import canonical_json

_KIND = "gate"


@dataclass(frozen=True, slots=True)
class GatePlan:
    """Walk-forward window and fold lengths for a gate run.

    Invariants: frozen; defaults end at the validation boundary.
    """

    walk_start: date = date(2022, 1, 1)
    walk_end: date = VALIDATION_END
    train_months: int = 24
    test_months: int = 6


@dataclass(frozen=True, slots=True)
class GateRun:
    """Everything a gate run produced.

    Invariants: frozen; run_dir is None only on a draft and a returned result always has an
    existing directory; oos_costs is fixed.costs; result judges only the fixed config, under
    the thresholds recorded here.
    """

    run_dir: Path | None
    access: ResearchAccess
    tax_model: str
    evidence: GateEvidence
    result: GateResult
    deflated: DeflatedSharpe
    stability: StabilityResult
    walkforward: WalkForwardResult
    fixed: StressedCurve
    stressed: tuple[StressedCurve, ...]
    regimes: tuple[RegimeRow, ...]
    oos_costs: Mapping[str, float]
    n_trials: int
    any_killed: bool
    thresholds: GateThresholds = GATE_THRESHOLDS


def plan_runs(n_configs: int, n_folds: int, n_scenarios: int) -> int:
    """Count every sim a gate run performs, from arithmetic alone."""
    return (
        n_configs * n_folds  # walk-forward train
        + n_folds  # walk-forward test
        + n_folds  # fixed config on the test windows
        + n_configs  # selection sweep
        + n_scenarios * n_folds  # stress
        + 1  # regime run
    )


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _score(r: SimResult, key: str) -> float:
    return float(r.metrics.get(key, math.nan))


def _daily_returns(
    ts: Sequence[datetime], equity: Sequence[float], tf: Timeframe, cal: Calendar = ALWAYS_OPEN
) -> list[float]:
    """Simple returns between the daily points of the curve (one per UTC closing day)."""
    daily = [equity[i] for i in daily_points(ts, tf, cal)]
    return [b / a - 1.0 if a > 0.0 else 0.0 for a, b in itertools.pairwise(daily)]


def _json_float(v: float) -> JsonValue:
    return v if math.isfinite(v) else None


def _measure_json(m: Measure) -> JsonValue:
    return {"pre_tax": _json_float(m.pre_tax), "after_tax": _json_float(m.after_tax)}


def _items_frame(items: Sequence[GateItem]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "item": pl.Series("item", range(1, len(items) + 1), dtype=pl.Int64),
            "id": pl.Series("id", [i.id for i in items], dtype=pl.String),
            "status": pl.Series("status", [i.status for i in items], dtype=pl.String),
            "value": pl.Series("value", [i.value for i in items], dtype=pl.Float64),
            "threshold": pl.Series("threshold", [i.threshold for i in items], dtype=pl.String),
            "note": pl.Series("note", [i.note for i in items], dtype=pl.String),
        }
    )


def _summary(run: GateRun, plan: GatePlan, prior_trials: int, grid: ParamGrid) -> JsonValue:
    ev = run.evidence
    items: list[JsonValue] = [
        {
            "id": i.id,
            "status": i.status,
            "value": _json_float(i.value),
            "threshold": i.threshold,
        }
        for i in run.result.items
    ]
    regimes: list[JsonValue] = [_measure_json(m) for m in ev.regime_returns]
    return {
        "kind": _KIND,
        "access": run.access,
        "tax_model": run.tax_model,
        "verdict": run.result.verdict,
        "scope": run.result.scope,
        "items": items,
        "n_trials": run.n_trials,
        "prior_trials": prior_trials,
        "grid_size": grid.size,
        "n_runs": ev.n_runs,
        "n_perp_runs": ev.n_perp_runs,
        "n_liquidated_runs": ev.n_liquidated_runs,
        "any_killed": run.any_killed,
        "walk_start": plan.walk_start.isoformat(),
        "walk_end": plan.walk_end.isoformat(),
        "train_months": plan.train_months,
        "test_months": plan.test_months,
        "data_sha256": run.walkforward.data_sha256,
        "oos_sharpe": _measure_json(ev.oos_sharpe),
        "oos_max_drawdown": _measure_json(ev.oos_max_drawdown),
        "selection_sharpe": _measure_json(ev.selection_sharpe),
        "stress_sharpe": _measure_json(ev.stress_sharpe),
        "btc_sharpe": _json_float(ev.btc_sharpe),
        "btc_correlation": _measure_json(ev.btc_correlation),
        "stability_passed": _measure_json(ev.stability_passed),
        "regime_returns": regimes,
        "deflated": {
            "sharpe_annual": _json_float(run.deflated.sharpe_annual),
            "sr0_annual": _json_float(run.deflated.sr0_annual),
            "psr": _json_float(run.deflated.psr),
            "dsr": _json_float(run.deflated.dsr),
            "deflated": run.deflated.deflated,
        },
        "oos_costs": {k: _json_float(v) for k, v in sorted(run.oos_costs.items())},
    }


def run_gate(
    config: RunConfig,
    grid: ParamGrid,
    *,
    prior_trials: int,
    access: ResearchAccess,
    plan: GatePlan = GatePlan(),  # noqa: B008 - frozen
    thresholds: GateThresholds = GATE_THRESHOLDS,
    data_dir: Path = Path("data"),
    research_dir: Path = Path("runs/research"),
    workers: int = 1,
    max_runs: int = MAX_RUNS,
) -> GateRun:
    """Run the whole validation plan within its stated bound and return the evaluated gate."""
    # steps 1-3: nothing below reads data until these pass
    splits = Splits.from_config(config)
    check_research_access(plan.walk_start, plan.walk_end, access, splits=splits)
    check_research_access(config.run.start, config.run.end, access, splits=splits)
    check_research_access(config.run.start, plan.walk_end, access, splits=splits)
    regime_defs = regimes_of(config)
    folds = walk_forward_folds(plan.walk_start, plan.walk_end, plan.train_months, plan.test_months)
    base = resolve_config(config)
    chosen = grid_index(grid, base)
    if prior_trials < 0:
        raise ConfigError(f"prior_trials must be >= 0, got {prior_trials}")
    n_folds = len(folds)
    n_expected = plan_runs(grid.size, n_folds, len(GATE_SCENARIOS))
    check_budget(n_expected, max_runs)
    check_slice_coverage(config, access, data_dir)
    started_at = _utcnow()
    tf = base.run.timeframe
    cal = calendar_of(base)

    # step 4: walk-forward, the selection check
    wf = run_walkforward(
        _in_window(base, plan.walk_start, plan.walk_end),
        grid,
        data_dir=data_dir,
        research_dir=research_dir,
        access=access,
        train_months=plan.train_months,
        test_months=plan.test_months,
        workers=workers,
        max_runs=max_runs,
    )

    # step 5: selection sweep over the test span, the full grid
    test_start = folds[0].test_start
    sweep_cfgs = expand_grid(grid, _in_window(base, test_start, plan.walk_end), max_runs)
    sweep = run_jobs(
        [SimJob(c, access=access) for c in sweep_cfgs], data_dir=data_dir, workers=workers
    )
    pre_scores = [_score(r, "sharpe_pre_tax") for r in sweep]
    post_scores = [_score(r, "sharpe_after_tax") for r in sweep]
    tol = thresholds.stability_tolerance
    stab_pre = stability_check(grid, pre_scores, chosen, tol)
    stab_post = stability_check(grid, post_scores, chosen, tol)

    # step 6: the fixed config on each test window, baseline plus the gate scenarios
    test_cfgs = [_in_window(base, f.test_start, f.test_end) for f in folds]
    scenarios = [BASELINE, *(get_scenario(n) for n in GATE_SCENARIOS)]
    curves = stress_folds(test_cfgs, scenarios, data_dir=data_dir, access=access, workers=workers)
    fixed, stressed = curves[0], curves[1:]
    stress_gate = next((c for c in stressed if c.scenario == GATE_SCENARIO), None)
    if stress_gate is None:
        raise ResearchError(f"stress scenario {GATE_SCENARIO!r} missing from the stress curves")
    span = _in_window(base, test_start, folds[-1].test_end)
    bcurve = benchmark_curve(span, data_dir=data_dir, access=access)
    benchmark_note = ""
    if bcurve is None:
        nan = math.nan
        btc_sharpe, corr_pre, corr_post = nan, nan, nan
        if span.run.base_currency is not None:
            catalog = Catalog(data_dir, resolve_source(data_dir, span.data.source))
            unfiltered_run = span.run.model_copy(update={"base_currency": None})
            benchmark = _benchmark_instrument(catalog, unfiltered_run)
            if benchmark is not None and benchmark.quote != span.run.base_currency:
                benchmark_note = (
                    f"{BENCHMARK_SYMBOL} quote {benchmark.quote!r} does not match "
                    f"run.base_currency {span.run.base_currency!r}"
                )
    else:
        bm_pre = benchmark_metrics(fixed.ts, fixed.equity_pre_tax, bcurve[0], bcurve[1], tf, cal)
        bm_post = benchmark_metrics(fixed.ts, fixed.equity_after_tax, bcurve[0], bcurve[1], tf, cal)
        btc_sharpe = bm_post["benchmark_sharpe"]
        corr_pre, corr_post = bm_pre["benchmark_correlation"], bm_post["benchmark_correlation"]

    # step 7: regime run
    regime_cfg = _in_window(base, base.run.start, plan.walk_end)
    regime_sim = run_jobs([SimJob(regime_cfg, access=access)], data_dir=data_dir, workers=workers)[
        0
    ]
    regimes = regime_table(
        regime_sim.ts, regime_sim.equity_pre_tax, regime_sim.equity_after_tax, regime_defs
    )

    # step 8: deflated Sharpe of the fixed config, after-tax
    n_trials = prior_trials + grid.size
    dsr = deflated_sharpe(
        _daily_returns(fixed.ts, fixed.equity_after_tax, tf, cal),
        post_scores,
        n_trials,
        PERIODS_PER_YEAR["1d"],
    )

    # step 9: evidence over every sim, evaluate, write
    sims_total = wf.n_runs + len(sweep) + fixed.n_runs + sum(c.n_runs for c in stressed) + 1
    if sims_total != n_expected:
        raise ResearchError(f"gate ran {sims_total} sims but planned {n_expected}")
    n_liq = (
        wf.n_liquidated
        + sum(r.liquidated for r in sweep)
        + fixed.n_liquidated
        + sum(c.n_liquidated for c in stressed)
        + int(regime_sim.liquidated)
    )
    n_killed = (
        wf.n_killed
        + sum(r.killed for r in sweep)
        + fixed.n_killed
        + sum(c.n_killed for c in stressed)
        + int(regime_sim.killed)
    )
    evidence = GateEvidence(
        tax_model=base.costs.tax.model,
        n_runs=sims_total,
        n_perp_runs=sims_total if any(m == "perp" for m, _ in universe_symbols(base)) else 0,
        n_liquidated_runs=n_liq,
        oos_sharpe=Measure(fixed.stats_pre_tax.sharpe, fixed.stats_after_tax.sharpe),
        oos_max_drawdown=Measure(
            fixed.stats_pre_tax.max_drawdown, fixed.stats_after_tax.max_drawdown
        ),
        selection_sharpe=Measure(wf.stats_pre_tax.sharpe, wf.stats_after_tax.sharpe),
        stress_sharpe=Measure(stress_gate.stats_pre_tax.sharpe, stress_gate.stats_after_tax.sharpe),
        btc_sharpe=btc_sharpe,
        btc_correlation=Measure(corr_pre, corr_post),
        stability_passed=Measure(float(stab_pre.passed), float(stab_post.passed)),
        regime_returns=tuple(Measure(r.return_pre_tax, r.return_after_tax) for r in regimes),
    )
    result = evaluate_gate(evidence, thresholds)
    if benchmark_note:
        result = replace(
            result,
            items=tuple(
                replace(item, note=benchmark_note) if item.id == "btc_relative" else item
                for item in result.items
            ),
        )
    draft = GateRun(
        run_dir=None,
        access=access,
        tax_model=evidence.tax_model,
        evidence=evidence,
        result=result,
        deflated=dsr,
        stability=stab_post,
        walkforward=wf,
        fixed=fixed,
        stressed=stressed,
        regimes=regimes,
        oos_costs=fixed.costs,
        n_trials=n_trials,
        any_killed=n_killed > 0,
        thresholds=thresholds,
    )
    axes: list[JsonValue] = [[name, list(values)] for name, values in grid.axes]
    key: JsonValue = {
        "axes": axes,
        "access": access,
        "prior_trials": prior_trials,
        "walk_start": plan.walk_start.isoformat(),
        "walk_end": plan.walk_end.isoformat(),
        "train_months": plan.train_months,
        "test_months": plan.test_months,
        "chosen": canonical_json(base.params),
    }
    path = write_research(
        research_dir,
        _KIND,
        base,
        key,
        wf.data_sha256,
        started_at,
        frames={"gate": _items_frame(result.items)},
        summary=_summary(draft, plan, prior_trials, grid),
        report=render_gate(draft),
    )
    return replace(draft, run_dir=path)
