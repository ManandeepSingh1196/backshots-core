"""Plain-text research reports (INTERFACES section 17.7).

Every report shows fees, slippage, funding and tax lines, pre-tax and after-tax columns,
the data set and the survivorship note (CLAUDE.md rule 3). While a result's tax model is
"none", after-tax values are never formatted: they print TAX_PENDING instead.
"""

from __future__ import annotations

import math
import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from bt.analytics.metrics import BENCHMARK_KEYS, CurveStats
from bt.analytics.report import (
    NO_RAMP_LINE,
    PRE_TAX_NOTE,
    SURVIVORSHIP_NOTE,
    TAX_NOTE,
    TAX_PENDING,
)
from bt.core.errors import ConfigError
from bt.execution.slippage import DEFAULT_IMPACT_K
from bt.research.gate import GATE_THRESHOLDS_CONFIRMED
from bt.research.splits import DESIGN_END, VALIDATION_END, ResearchAccess
from bt.runs.fingerprint import canonical_json

if TYPE_CHECKING:
    from bt.research.curves import RegimeRow
    from bt.research.gate_run import GateRun
    from bt.research.simulate import SimResult
    from bt.research.stress import StressedCurve, StressResult
    from bt.research.sweep import SweepResult
    from bt.research.walkforward import FoldResult, WalkForwardResult
    from bt.runs.config import RunConfig

_NA: Final = "n/a"
_MIN_WIDTH: Final = 60
_SWEEP_ROWS: Final = 20
_COST_KEYS: Final = (
    ("fees", "cost_fees_usdt"),
    ("slippage", "cost_slippage_usdt"),
    ("funding", "cost_funding_usdt"),
    ("tax", "cost_tax_usdt"),
)
_NAN: Final = float("nan")


# --- formatting helpers ---------------------------------------------------------------


def _num(v: float, nd: int = 3) -> str:
    return f"{v:.{nd}f}" if math.isfinite(v) else _NA


def _pct(v: float) -> str:
    return f"{v * 100:.2f}%" if math.isfinite(v) else _NA


def _usdt(v: float) -> str:
    return f"{v:,.2f}" if math.isfinite(v) else _NA


def _delta(v: float, base: float) -> str:
    d = v - base
    return f"{d:+.3f}" if math.isfinite(d) else _NA


def _cell(v: float, pending: bool, fmt: Callable[[float], str] = _num) -> str:
    """Format an after-tax value; the value itself is never formatted while tax is pending."""
    return TAX_PENDING if pending else fmt(v)


def _wrap(text: str, width: int, indent: str = "") -> list[str]:
    return textwrap.wrap(text, width, subsequent_indent=indent, break_long_words=True) or [""]


def _check_width(width: int) -> None:
    if width < _MIN_WIDTH:
        raise ConfigError(f"report width must be >= {_MIN_WIDTH}, got {width}")


def _table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    width: int,
    flex: int | None = None,
) -> list[str]:
    """Left-align column 0 and `flex`, right-align the rest; shrink `flex` to fit `width`."""
    cols = len(headers)
    widths = [max([len(headers[i]), *(len(r[i]) for r in rows)]) for i in range(cols)]
    if flex is not None:
        others = sum(widths) - widths[flex] + 2 * (cols - 1)
        widths[flex] = max(8, min(widths[flex], width - others))

    def fmt(cells: Sequence[str]) -> str:
        parts: list[str] = []
        for i, c in enumerate(cells):
            if len(c) > widths[i]:
                c = c[: widths[i] - 1] + "~"
            parts.append(c.ljust(widths[i]) if i == 0 or i == flex else c.rjust(widths[i]))
        return "  ".join(parts).rstrip()

    return [fmt(headers), "  ".join("-" * w for w in widths), *(fmt(r) for r in rows)]


def _finish(lines: Sequence[str], width: int) -> str:
    """Hard guarantee: no line is longer than `width` (tables are sized to fit already)."""
    out = [ln if len(ln) <= width else ln[: width - 1] + "~" for ln in lines]
    return "\n".join(out) + "\n"


def _dataset(access: ResearchAccess) -> str:
    if access == "design":
        return (
            f"Data set: design (windows end on or before {DESIGN_END}); "
            "validation and holdout closed"
        )
    return (
        f"Data set: validation (windows may reach {VALIDATION_END}); "
        "design data included, holdout closed"
    )


def _ramp_lines(config: RunConfig | None, width: int) -> list[str]:
    """The ramp assumption: its label verbatim and the fees; reports only, not in any curve."""
    if config is None:
        return ["ramp: n/a (no runs)"]
    ramp = config.costs.ramp
    if ramp.model == "none":
        return [NO_RAMP_LINE]
    text = f"ramp: {ramp.label} (on {ramp.on_bps:g} bps, off {ramp.off_bps:g} bps; reports only)"
    return _wrap(text, width, "  ")


def _head(
    title: str,
    access: ResearchAccess,
    tax_pending: bool,
    width: int,
    config: RunConfig | None = None,
) -> list[str]:
    out = [title, *_wrap(_dataset(access), width, "  ")]
    if tax_pending:
        out += _wrap(
            f"tax: {TAX_PENDING}; the tax model is none, so no after-tax value is computed",
            width,
            "  ",
        )
    else:
        out += _wrap(TAX_NOTE, width, "  ")
        out += _wrap(PRE_TAX_NOTE, width, "  ")
    out += _ramp_lines(config, width)
    return out


def _cost_lines(label: str, costs: Mapping[str, float], tax_pending: bool) -> list[str]:
    out = [f"{label} (USDT)"]
    for name, key in _COST_KEYS:
        if name == "tax":
            out.append(f"  tax: {_cell(costs.get(key, _NAN), tax_pending, _usdt)}")
        else:
            out.append(f"  {name}: {_usdt(costs.get(key, _NAN))}")
    return out


def _metric(r: SimResult, key: str) -> float:
    return float(r.metrics.get(key, _NAN))


def _is_pending(r: SimResult) -> bool:
    return r.config.costs.tax.model == "none"


def _impact_line() -> str:
    return f"volume_slippage: impact_k {DEFAULT_IMPACT_K} is an assumption, not calibrated"


def _tail(width: int) -> list[str]:
    return _wrap(SURVIVORSHIP_NOTE, width)


# --- sweep ----------------------------------------------------------------------------


def _sweep_order(results: Sequence[SimResult]) -> list[int]:
    def key(i: int) -> tuple[bool, float, int]:
        s = _metric(results[i], "sharpe_pre_tax")
        return (not math.isfinite(s), -s if math.isfinite(s) else 0.0, i)

    return sorted(range(len(results)), key=key)


def render_sweep(result: SweepResult, *, width: int = 100) -> str:
    """Render a sweep: the top rows by pre-tax Sharpe, costs of the best row, data set."""
    _check_width(width)
    rs = result.results
    pending = any(_is_pending(r) for r in rs)
    out = _head("Sweep report", result.access, pending, width, rs[0].config if rs else None)
    axes = ", ".join(f"{n}({len(v)})" for n, v in result.grid.axes)
    out += _wrap(f"Runs: {len(rs)}   grid axes: {axes or 'none'}", width, "  ")
    order = _sweep_order(rs)
    shown = order[:_SWEEP_ROWS]
    out += ["", f"Top {len(shown)} of {len(rs)} by sharpe_pre_tax"]
    rows = [
        [
            str(i),
            _num(_metric(rs[i], "sharpe_pre_tax")),
            _cell(_metric(rs[i], "sharpe_after_tax"), _is_pending(rs[i])),
            _pct(_metric(rs[i], "max_drawdown_pre_tax")),
            _cell(_metric(rs[i], "max_drawdown_after_tax"), _is_pending(rs[i]), _pct),
            canonical_json(rs[i].config.params),
        ]
        for i in shown
    ]
    out += _table(
        ["idx", "Sharpe pre-tax", "Sharpe after-tax", "MaxDD pre-tax", "MaxDD after-tax", "params"],
        rows,
        width,
        flex=5,
    )
    if len(rs) > len(shown):
        out.append(f"... {len(rs) - len(shown)} more")
    if shown:
        best = rs[shown[0]]
        out.append("")
        out += _cost_lines(f"Costs of best row (idx {shown[0]})", best.metrics, _is_pending(best))
    out += ["", *_tail(width)]
    return _finish(out, width)


# --- walk-forward ---------------------------------------------------------------------


def _stats_rows(pre: CurveStats, post: CurveStats, pending: bool) -> list[list[str]]:
    spec: list[tuple[str, str, Callable[[float], str]]] = [
        ("Total return", "total_return", _pct),
        ("CAGR", "cagr", _pct),
        ("Volatility (annual)", "vol_annual", _pct),
        ("Sharpe", "sharpe", _num),
        ("Sortino", "sortino", _num),
        ("Max drawdown", "max_drawdown", _pct),
        ("Max drawdown days", "max_drawdown_days", lambda v: _num(v, 1)),
        ("Calmar", "calmar", _num),
    ]
    return [
        [
            label,
            fmt(float(getattr(pre, attr))),
            _cell(float(getattr(post, attr)), pending, fmt),
        ]
        for label, attr, fmt in spec
    ]


def _fold_table(folds: Sequence[FoldResult], pending: bool, width: int) -> list[str]:
    rows = [
        [
            str(f.fold.index),
            f"{f.fold.test_start}..{f.fold.test_end}",
            str(f.selected_index),
            _num(_metric(f.test, "sharpe_pre_tax")),
            _cell(_metric(f.test, "sharpe_after_tax"), pending),
            canonical_json(f.test.config.params),
        ]
        for f in folds
    ]
    return _table(
        ["fold", "test window", "idx", "Sharpe pre-tax", "Sharpe after-tax", "params"],
        rows,
        width,
        flex=5,
    )


def _killed_warnings(
    folds: Sequence[FoldResult], n_killed: int, n_liquidated: int, width: int
) -> list[str]:
    out: list[str] = []
    killed = [f.fold.index for f in folds if f.test.killed]
    for i in killed:
        out += _wrap(
            f"WARNING: fold {i} test run hit the drawdown kill; its curve stops early", width, "  "
        )
    if n_killed > len(killed):
        out += _wrap(
            f"WARNING: {n_killed} simulation(s) hit the drawdown kill, train runs included",
            width,
            "  ",
        )
    if n_liquidated > 0:
        out += _wrap(f"WARNING: {n_liquidated} simulation(s) were liquidated", width, "  ")
    return out


def _simplifications(width: int) -> list[str]:
    return [
        *_wrap(
            "NOTE: each test fold starts flat with fresh capital and closes at its end, so it "
            "pays extra entry and exit costs (pessimistic)",
            width,
            "  ",
        ),
        *_wrap(
            "NOTE: the drawdown kill resets per fold, unlike one continuous run (not pessimistic)",
            width,
            "  ",
        ),
    ]


def _benchmark_lines(bench: Mapping[str, float], pending: bool) -> list[str]:
    out = ["BTC benchmark (test span)"]
    for k in BENCHMARK_KEYS:
        v = float(bench.get(k, _NAN))
        label = k.removeprefix("benchmark_")
        if label == "correlation":
            note = " (vs pre-tax curve; tax is none)" if pending else " (vs after-tax curve)"
            out.append(f"  {label}: {_num(v)}{note}")
        else:
            out.append(f"  {label}: {_num(v) if label == 'sharpe' else _pct(v)}")
    return out


def _fold_costs(folds: Sequence[FoldResult]) -> dict[str, float]:
    return {key: math.fsum(_metric(f.test, key) for f in folds) for _, key in _COST_KEYS}


def render_walkforward(result: WalkForwardResult, *, width: int = 100) -> str:
    """Render a walk-forward run: fold table, stitched stats, costs, warnings, data set."""
    _check_width(width)
    pending = any(_is_pending(f.test) for f in result.folds)
    cfg = result.folds[0].test.config if result.folds else None
    out = _head("Walk-forward report", result.access, pending, width, cfg)
    out.append(
        f"Folds: {len(result.folds)}   runs: {result.n_runs}   "
        f"liquidated: {result.n_liquidated}   killed: {result.n_killed}"
    )
    out += ["", f"Selection metric is after-tax Sharpe; train scores are {_pending_note(pending)}"]
    out += ["", "Test folds"]
    out += _fold_table(result.folds, pending, width)
    out += ["", "Stitched test curve"]
    out += _table(
        ["metric", "pre-tax", "after-tax"],
        _stats_rows(result.stats_pre_tax, result.stats_after_tax, pending),
        width,
    )
    out += ["", *_benchmark_lines(result.benchmark, pending)]
    out += ["", *_cost_lines("Costs over test folds", _fold_costs(result.folds), pending)]
    out += ["", *_killed_warnings(result.folds, result.n_killed, result.n_liquidated, width)]
    out += _simplifications(width)
    out += ["", *_tail(width)]
    return _finish(out, width)


def _pending_note(pending: bool) -> str:
    return f"not shown ({TAX_PENDING})" if pending else "shown in the fold parquet"


# --- stress ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _StressRow:
    name: str
    sharpe_pre: float
    sharpe_post: float
    costs: Mapping[str, float]
    pending: bool


def _stress_tables(rows: Sequence[_StressRow], width: int) -> list[str]:
    base = rows[0]
    sharpe_rows = [
        [
            r.name,
            _num(r.sharpe_pre),
            _delta(r.sharpe_pre, base.sharpe_pre),
            _cell(r.sharpe_post, r.pending),
            TAX_PENDING if r.pending else _delta(r.sharpe_post, base.sharpe_post),
        ]
        for r in rows
    ]
    cost_rows = [
        [
            r.name,
            _usdt(r.costs.get("cost_fees_usdt", _NAN)),
            _usdt(r.costs.get("cost_slippage_usdt", _NAN)),
            _usdt(r.costs.get("cost_funding_usdt", _NAN)),
            _cell(r.costs.get("cost_tax_usdt", _NAN), r.pending, _usdt),
        ]
        for r in rows
    ]
    return [
        "Sharpe by scenario (delta from baseline)",
        *_table(
            ["scenario", "pre-tax", "d pre-tax", "after-tax", "d after-tax"], sharpe_rows, width
        ),
        "",
        "Costs by scenario (USDT)",
        *_table(["scenario", "fees", "slippage", "funding", "tax"], cost_rows, width),
    ]


def _sim_row(r: SimResult) -> _StressRow:
    return _StressRow(
        r.scenario,
        _metric(r, "sharpe_pre_tax"),
        _metric(r, "sharpe_after_tax"),
        r.metrics,
        _is_pending(r),
    )


def render_stress(result: StressResult, *, width: int = 100) -> str:
    """Render a stress run: one row per scenario with its delta from the baseline."""
    _check_width(width)
    pending = any(_is_pending(r) for r in result.results)
    cfg = result.results[0].config if result.results else None
    out = _head("Stress report", result.access, pending, width, cfg)
    out += ["", *_stress_tables([_sim_row(r) for r in result.results], width)]
    if any(r.scenario == "volume_slippage" for r in result.results):
        out += ["", *_wrap(_impact_line(), width, "  ")]
    out += ["", *_tail(width)]
    return _finish(out, width)


# --- gate -----------------------------------------------------------------------------


def _measure_rows(run: GateRun, pending: bool) -> list[list[str]]:
    ev = run.evidence
    spec = [
        ("OOS Sharpe (fixed)", ev.oos_sharpe, _num),
        ("OOS max drawdown (fixed)", ev.oos_max_drawdown, _pct),
        ("Selection Sharpe (not judged)", ev.selection_sharpe, _num),
        ("Stress Sharpe (fixed)", ev.stress_sharpe, _num),
        ("BTC correlation", ev.btc_correlation, _num),
        ("Stability passed (1/0)", ev.stability_passed, _num),
    ]
    return [[n, f(m.pre_tax), _cell(m.after_tax, pending, f)] for n, m, f in spec]


def _regime_rows(rows: Sequence[RegimeRow], pending: bool) -> list[list[str]]:
    return [
        [
            r.name,
            f"{r.start}..{r.end}",
            str(r.n_bars),
            _pct(r.return_pre_tax),
            _cell(r.return_after_tax, pending, _pct),
        ]
        for r in rows
    ]


def _curve_row(c: StressedCurve, pending: bool) -> _StressRow:
    return _StressRow(
        c.scenario, c.stats_pre_tax.sharpe, c.stats_after_tax.sharpe, c.costs, pending
    )


def _gate_warnings(run: GateRun, width: int) -> list[str]:
    out = _killed_warnings(
        run.walkforward.folds, run.walkforward.n_killed, run.walkforward.n_liquidated, width
    )
    for c in (run.fixed, *run.stressed):
        if c.n_killed > 0:
            out += _wrap(
                f"WARNING: {c.scenario}: {c.n_killed} test fold run(s) hit the drawdown kill",
                width,
                "  ",
            )
    if run.any_killed and not out:
        out += _wrap("WARNING: at least one run hit the drawdown kill", width, "  ")
    return out


def render_gate(run: GateRun, *, width: int = 100) -> str:
    """Render the promotion gate: items, verdict, evidence, tables, DSR and warnings."""
    _check_width(width)
    pending = run.tax_model == "none"
    ev = run.evidence
    folds = run.walkforward.folds
    out = _head(
        "Promotion gate", run.access, pending, width, folds[0].test.config if folds else None
    )
    out.append(f"Tax model: {run.tax_model}")
    if not GATE_THRESHOLDS_CONFIRMED:
        out += _wrap(
            "Thresholds are unconfirmed (DESIGN section 13 open question); "
            "they are placeholders, not agreed gates",
            width,
            "  ",
        )

    out += ["", "OOS Sharpe, fixed config (the judged reading)"]
    out.append(
        f"  pre-tax {_num(ev.oos_sharpe.pre_tax)}   "
        f"after-tax {_cell(ev.oos_sharpe.after_tax, pending)}"
    )
    out.append(
        "  selection check, not judged: "
        f"pre-tax {_num(ev.selection_sharpe.pre_tax)}   "
        f"after-tax {_cell(ev.selection_sharpe.after_tax, pending)}"
    )

    out += ["", "Gate items"]
    for n, item in enumerate(run.result.items, start=1):
        label = "pre-tax reading" if item.status == "pending" else "after-tax"
        line = (
            f"{n}. {item.id:<17} {item.status.upper():<8} value {_num(item.value)} ({label})"
            f"  threshold {item.threshold}"
        )
        if item.pre_tax_ok is not None:
            line += f"  pre-tax ok: {'yes' if item.pre_tax_ok else 'no'}"
        out += _wrap(line, width, "     ")
        out += _wrap(item.note, width, "       ") if item.note else []
    n_miss = sum(1 for i in run.result.items if i.status == "pending" and i.pre_tax_ok is False)
    n_pend = sum(1 for i in run.result.items if i.status == "pending")
    out.append("")
    out.append(f"Verdict: {run.result.verdict.upper()}")
    if run.result.verdict == "pending":
        out.append("This is not a pass.")
    out.append(f"scope: {run.result.scope}")
    if n_pend > 0:
        out.append(f"{n_miss} pending item(s) already miss on pre-tax numbers")

    out += ["", "Evidence (fixed config on the walk-forward test windows)"]
    out += _table(["measure", "pre-tax", "after-tax"], _measure_rows(run, pending), width)
    out.append(f"BTC Sharpe over the OOS span: {_num(ev.btc_sharpe)}")
    out.append(
        f"Runs: {ev.n_runs}   perp runs: {ev.n_perp_runs}   liquidated: {ev.n_liquidated_runs}"
    )
    out += ["", *_cost_lines("OOS costs, fixed config", run.oos_costs, pending)]

    out += ["", "Walk-forward selection check (not judged)"]
    out += _fold_table(run.walkforward.folds, pending, width)
    out += ["", "Stress, fixed config on the test windows"]
    rows = [_curve_row(c, pending) for c in (run.fixed, *run.stressed)]
    out += _stress_tables(rows, width)
    out += ["", *_wrap(_impact_line(), width, "  ")]

    out += ["", "Regimes (fixed config)"]
    out += _table(
        ["regime", "window", "bars", "return pre-tax", "return after-tax"],
        _regime_rows(run.regimes, pending),
        width,
        flex=0,
    )

    d = run.deflated
    basis = "pre-tax: tax model is none" if pending else "after-tax"
    out += ["", f"Deflated Sharpe ({basis}); reported, not a gate item"]
    out.append(f"  n_trials: {run.n_trials}   n_obs: {d.n_obs}")
    out.append(
        f"  Sharpe: {_num(d.sharpe_annual)}   sr0: {_num(d.sr0_annual)}   "
        f"PSR: {_num(d.psr)}   DSR: {_num(d.dsr)}"
    )
    out.append(
        f"  skew: {_num(d.skew)}   kurtosis: {_num(d.kurtosis)}   "
        f"deflated: {'yes' if d.deflated else 'no'}"
    )

    warnings = _gate_warnings(run, width)
    out += ["", *warnings, *_simplifications(width)]
    out += ["", *_tail(width)]
    return _finish(out, width)
