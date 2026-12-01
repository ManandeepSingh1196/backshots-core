"""Research report renderers on hand-built fixtures (ticket T062); no engine runs."""

import math
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

import bt.research.report as report_mod
from bt.analytics.metrics import BENCHMARK_KEYS, CurveStats
from bt.analytics.report import SURVIVORSHIP_NOTE, TAX_NOT_MODELLED
from bt.research.curves import RegimeRow
from bt.research.deflated import DeflatedSharpe
from bt.research.gate import (
    GateEvidence,
    GateResult,
    GateThresholds,
    Measure,
    evaluate_gate,
)
from bt.research.gate_run import GatePlan, GateRun
from bt.research.grid import ParamGrid, StabilityResult
from bt.research.report import (
    render_gate,
    render_stress,
    render_sweep,
    render_walkforward,
)
from bt.research.simulate import SimResult
from bt.research.splits import Fold, ResearchAccess
from bt.research.stress import StressedCurve, StressResult
from bt.research.sweep import SweepResult
from bt.research.walkforward import FoldResult, WalkForwardResult
from bt.runs.config import RunConfig, load_config
from tests.support.tax_settings import tax_set

SENTINEL = 7.77
SENT = f"{SENTINEL:.3f}"
T0 = datetime(2023, 1, 1, tzinfo=UTC)


def cfg(tax: str = "none", fast: int = 5) -> RunConfig:
    return load_config(
        None,
        [
            "run.strategy=ma_cross",
            "run.start=2023-01-01",
            "run.end=2023-12-31",
            'universe.symbols=["BTCUSDT"]',
            "universe.kind=spot",
            tax_set(tax),
            'costs.ramp={model="assumed"}',
            f"params.fast={fast}",
        ],
    )


def sim(
    sharpe: float = 1.0,
    scenario: str = "baseline",
    tax: str = "none",
    fast: int = 5,
    fees: float = 10.0,
    killed: bool = False,
) -> SimResult:
    metrics = {
        "sharpe_pre_tax": sharpe,
        "sharpe_after_tax": SENTINEL,
        "total_return_pre_tax": 0.1,
        "total_return_after_tax": SENTINEL,
        "max_drawdown_pre_tax": 0.2,
        "max_drawdown_after_tax": SENTINEL,
        "cost_fees_usdt": fees,
        "cost_slippage_usdt": 5.0,
        "cost_funding_usdt": 0.0,
        "cost_tax_usdt": SENTINEL,
    }
    return SimResult(cfg(tax, fast), scenario, metrics, (T0,), (1.0,), (1.0,), False, killed)


def stats(sharpe: float) -> CurveStats:
    return CurveStats(0.1, 0.1, 0.2, sharpe, 1.5, 0.15, 12.0, 0.7)


def grid(n: int = 2) -> ParamGrid:
    return ParamGrid((("fast", tuple(range(n))),))


def fold_result(i: int = 0, killed: bool = False, tax: str = "none") -> FoldResult:
    f = Fold(i, date(2021, 1, 1), date(2022, 12, 31), date(2023, 1, 1), date(2023, 6, 30))
    return FoldResult(f, 1, SENTINEL, sim(1.2, tax=tax, killed=killed))


def wf(
    access: ResearchAccess = "design", killed: bool = False, tax: str = "none"
) -> WalkForwardResult:
    bench = dict.fromkeys(BENCHMARK_KEYS, 0.25)
    return WalkForwardResult(
        None,
        access,
        grid(),
        (fold_result(0, killed, tax), fold_result(1, False, tax)),
        (T0,),
        (1.0,),
        (1.0,),
        stats(1.1),
        stats(SENTINEL),
        bench,
        10,
        0,
        1 if killed else 0,
        "abc",
    )


def curve(name: str, sharpe: float, fees: float = 10.0) -> StressedCurve:
    costs = {
        "cost_fees_usdt": fees,
        "cost_slippage_usdt": 5.0,
        "cost_funding_usdt": 0.0,
        "cost_tax_usdt": SENTINEL,
    }
    return StressedCurve(
        name, (T0,), (1.0,), (1.0,), stats(sharpe), stats(SENTINEL), costs, 2, 0, 0
    )


def meas(pre: float, post: float) -> Measure:
    return Measure(pre, post)


def evidence(tax: str, pre: float = 1.11, post: float = SENTINEL) -> GateEvidence:
    if tax == "none":
        post = pre  # by construction: with no tax model after-tax equals pre-tax
    return GateEvidence(
        tax_model=tax,
        n_runs=30,
        n_perp_runs=0,
        n_liquidated_runs=0,
        oos_sharpe=meas(pre, post),
        oos_max_drawdown=meas(0.2, 0.25),
        selection_sharpe=meas(1.33, SENTINEL),
        stress_sharpe=meas(0.9, 0.9),
        btc_sharpe=0.8,
        btc_correlation=meas(0.3, 0.3),
        stability_passed=meas(1.0, 1.0),
        regime_returns=tuple(meas(0.1, 0.1) for _ in range(4)),
    )


def gate_run(
    tax: str = "none",
    result: GateResult | None = None,
    access: ResearchAccess = "validation",
    killed: bool = False,
    ev: GateEvidence | None = None,
) -> GateRun:
    ev = ev or evidence(tax)
    res = result or evaluate_gate(ev)
    regimes = (
        RegimeRow("2022 bear", date(2022, 1, 1), date(2022, 12, 31), 365, -0.2, SENTINEL),
        RegimeRow(
            "2025 (holdout excluded)", date(2025, 1, 1), date(2025, 12, 31), 0, math.nan, 0.0
        ),
    )
    fixed = curve("baseline", 1.11)
    return GateRun(
        None,
        access,
        tax,
        ev,
        res,
        DeflatedSharpe(1.1, 0.4, 0.9, 0.8, 40, 500, -0.1, 4.0, True),
        StabilityResult(0, 1.0, ((1, 0.9),), True),
        wf(access, killed, tax),
        fixed,
        (curve("fees_slippage_2x", 0.9, 20.0), curve("volume_slippage", 0.8)),
        regimes,
        fixed.costs,
        40,
        killed,
    )


def sweep(n: int = 3, access: ResearchAccess = "design", tax: str = "none") -> SweepResult:
    results = tuple(sim(sharpe=float(i), fast=i, tax=tax) for i in range(n))
    return SweepResult(None, access, grid(n), results, "abc")


def stress(with_volume: bool = True, tax: str = "none") -> StressResult:
    rs = [sim(1.0, "baseline", tax), sim(0.75, "fees_2x", tax, fees=20.0)]
    if with_volume:
        rs.append(sim(0.5, "volume_slippage", tax))
    return StressResult(None, "design", tuple(rs), "abc")


def all_renders(width: int = 100) -> dict[str, str]:
    return {
        "sweep": render_sweep(sweep(), width=width),
        "walkforward": render_walkforward(wf(), width=width),
        "stress": render_stress(stress(), width=width),
        "gate": render_gate(gate_run(), width=width),
    }


def test_every_renderer_shows_costs_tax_columns_note_and_data_set() -> None:
    for name, text in all_renders().items():
        for word in ("fees", "slippage", "funding", "tax", "pre-tax", "after-tax"):
            assert word in text, (name, word)
        assert SURVIVORSHIP_NOTE in text, name
        assert "Data set: design" in text or "Data set: validation" in text, name
    assert "Data set: design" in render_sweep(sweep(access="design"))
    assert "Data set: validation" in render_sweep(sweep(access="validation"))


def test_tax_none_prints_pre_tax_values_never_the_after_tax_sentinel() -> None:
    for name, text in all_renders().items():
        assert f"tax: {TAX_NOT_MODELLED}" in text, name
        assert "pending" not in text, name
        assert SENT not in text, name
        assert "7.77" not in text, name
    wf_text = render_walkforward(wf())
    assert "  tax: 0.00" in wf_text  # the cost line shows zero, not the 7.77 sentinel
    assert "7.770%" not in wf_text
    assert "777.00%" not in wf_text


def _gate_lines(tax: str, **kw: object) -> list[str]:
    return render_gate(gate_run(tax, **kw)).splitlines()  # type: ignore[arg-type]


def test_gate_tax_none_is_judged_and_flagged_on_the_verdict_line() -> None:
    lines = _gate_lines("none")
    items = [ln for ln in lines if ln[:2] in {f"{i}." for i in range(1, 8)}]
    assert len(items) == 7
    assert all("PENDING" not in ln for ln in items)
    verdict = [ln for ln in lines if ln.startswith("Verdict:")]
    assert len(verdict) == 1
    assert "tax model: none" in verdict[0]
    assert "not modelled; after-tax = pre-tax" in verdict[0]
    assert "N/A" in items[0]
    assert "scope: spot only" in lines
    assert "This is not a pass." not in lines


def test_gate_prints_tax_model_once() -> None:
    for tax in ("none", "per_disposal"):
        text = render_gate(gate_run(tax))
        assert text.lower().count("tax model:") == 1


def test_gate_items_say_no_tax_under_tax_none() -> None:
    def items(tax: str) -> list[str]:
        return [
            ln
            for ln in render_gate(gate_run(tax)).splitlines()
            if ln[:2] in {f"{i}." for i in range(1, 8)}
        ]

    assert all("(no tax)" in ln and "(after-tax)" not in ln for ln in items("none"))
    assert all("(after-tax)" in ln and "(no tax)" not in ln for ln in items("per_disposal"))


def test_gate_other_tax_model_name_on_verdict_line() -> None:
    run = replace(gate_run("per_disposal"), tax_model="my_plugin")
    lines = render_gate(run).splitlines()
    verdict = next(ln for ln in lines if ln.startswith("Verdict:"))
    assert "tax model: my_plugin" in verdict
    assert "not modelled" not in verdict


def test_gate_no_unconfirmed_line_and_defaults_header() -> None:
    text = render_gate(gate_run())
    assert "unconfirmed" not in text.lower()
    assert "gate thresholds: defaults" in text.splitlines()
    assert "gate thresholds: custom" not in text


def test_gate_custom_thresholds_header() -> None:
    custom = GateThresholds(min_oos_sharpe=0.5)
    run = replace(gate_run(), thresholds=custom)
    assert "gate thresholds: custom" in render_gate(run).splitlines()


def test_gate_per_disposal_uses_after_tax_numbers() -> None:
    ev = GateEvidence(
        tax_model="per_disposal",
        n_runs=30,
        n_perp_runs=0,
        n_liquidated_runs=0,
        oos_sharpe=meas(0.1, 1.234),  # pre-tax would fail, after-tax passes
        oos_max_drawdown=meas(0.1, 0.5),  # pre-tax would pass, after-tax fails
        selection_sharpe=meas(1.0, 1.0),
        stress_sharpe=meas(0.9, 0.9),
        btc_sharpe=0.8,
        btc_correlation=meas(0.3, 0.3),
        stability_passed=meas(1.0, 1.0),
        regime_returns=tuple(meas(0.1, 0.1) for _ in range(4)),
    )
    text = render_gate(gate_run("per_disposal", ev=ev))
    lines = text.splitlines()
    sharpe = next(ln for ln in lines if ln.startswith("2."))
    dd = next(ln for ln in lines if ln.startswith("3."))
    assert "PASS" in sharpe
    assert "value 1.234" in sharpe
    assert "FAIL" in dd
    assert "value 0.500" in dd
    assert any(ln.startswith("Verdict: FAIL") for ln in lines)
    assert TAX_NOT_MODELLED not in text
    assert "Verdict: PENDING" not in text


def test_killed_fold_warns_and_simplifications_always_print() -> None:
    quiet = render_walkforward(wf(killed=False))
    assert "WARNING: " not in quiet
    loud = render_walkforward(wf(killed=True))
    assert "WARNING: fold 0 test run hit the drawdown kill" in loud
    for text in (quiet, loud, render_gate(gate_run()), render_gate(gate_run(killed=True))):
        assert "fresh capital" in text
        assert "drawdown kill resets per fold" in text
    assert "WARNING: " in render_gate(gate_run(killed=True))


def test_dsr_block_labelled_pre_tax_while_tax_none() -> None:
    text = render_gate(gate_run("none"))
    assert "Deflated Sharpe (pre-tax: tax model is none)" in text
    for token in ("n_trials: 40", "Sharpe: 1.100", "sr0: 0.400", "PSR: 0.900", "DSR: 0.800"):
        assert token in text
    ev = evidence("per_disposal")
    assert "Deflated Sharpe (after-tax)" in render_gate(gate_run("per_disposal", ev=ev))


def test_sweep_512_rows_prints_20_and_more_line() -> None:
    text = render_sweep(sweep(512))
    rows = [ln for ln in text.splitlines() if ln[:1].isdigit()]
    assert len(rows) == 20
    assert "... 492 more" in text
    assert "Top 20 of 512" in text
    # best Sharpe first
    assert rows[0].split()[0] == "511"


def test_sweep_small_has_no_more_line() -> None:
    assert "more" not in render_sweep(sweep(3)).replace("Costs of", "")


def test_impact_line_rules() -> None:
    line = "volume_slippage: impact_k 0.1 is an assumption, not calibrated"
    assert line in render_gate(gate_run())
    assert line in render_stress(stress(with_volume=True))
    assert "impact_k" not in render_stress(stress(with_volume=False))


def test_impact_line_follows_default_impact_k(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(report_mod, "DEFAULT_IMPACT_K", 0.25)
    expected = "volume_slippage: impact_k 0.25 is an assumption, not calibrated"
    assert expected in render_stress(stress())
    assert expected in render_gate(gate_run())


def test_gate_fixed_oos_first_then_selection_check() -> None:
    text = render_gate(gate_run("none"))
    lines = text.splitlines()
    fixed = next(i for i, ln in enumerate(lines) if "1.110" in ln)
    sel = next(i for i, ln in enumerate(lines) if "1.330" in ln)
    assert fixed < sel
    assert "selection check, not judged" in lines[sel]
    assert "1.330" not in lines[fixed]
    assert fixed < next(i for i, ln in enumerate(lines) if ln.startswith("1."))


def test_renderers_work_on_drafts_and_name_data_set() -> None:
    assert sweep().run_dir is None
    assert wf().run_dir is None
    assert stress().run_dir is None
    assert gate_run().run_dir is None
    assert "Data set: validation" in render_walkforward(wf("validation"))
    assert "Data set: validation" in render_gate(gate_run(access="validation"))
    assert "Data set: design" in render_gate(gate_run(access="design"))


def test_deterministic_width_and_no_ansi() -> None:
    for width in (100, 80, 60):
        first, second = all_renders(width), all_renders(width)
        assert first == second
        for name, text in first.items():
            assert "\x1b" not in text
            assert text.endswith("\n")
            assert all(len(ln) <= width for ln in text.splitlines()), (name, width)


def test_narrow_width_rejected() -> None:
    from bt.core.errors import ConfigError

    with pytest.raises(ConfigError):
        render_sweep(sweep(), width=20)


def test_after_tax_shown_when_model_not_none() -> None:
    text = render_stress(stress(tax="per_disposal"))
    assert TAX_NOT_MODELLED not in text
    assert SENT in text


def test_gate_plan_defaults() -> None:
    p = GatePlan()
    assert p.walk_start == date(2022, 1, 1)
    assert (p.train_months, p.test_months) == (24, 6)


def test_stress_golden_text() -> None:
    expected = "\n".join(
        [
            "Stress report",
            "Data set: design (windows end on or before 2023-12-31); validation and holdout closed",
            "splits (default): design to 2023-12-31, validation to 2025-12-31, "
            "holdout from 2026-01-01",
            "tax: tax not modelled; after-tax = pre-tax",
            "ramp: fiat<->USDT ramp: assumed 1% each way, unverified "
            "(on 100 bps, off 100 bps; reports only)",
            "",
            "Sharpe by scenario (delta from baseline)",
            "scenario  pre-tax  d pre-tax  after-tax  d after-tax",
            "--------  -------  ---------  ---------  -----------",
            "baseline    1.000     +0.000      1.000       +0.000",
            "fees_2x     0.750     -0.250      0.750       -0.250",
            "",
            "Costs by scenario (USDT)",
            "scenario   fees  slippage  funding   tax",
            "--------  -----  --------  -------  ----",
            "baseline  10.00      5.00     0.00  0.00",
            "fees_2x   20.00      5.00     0.00  0.00",
            "",
            SURVIVORSHIP_NOTE,
            "",
        ]
    )
    assert render_stress(stress(with_volume=False)) == expected


def test_no_run_dir_read(tmp_path: Path) -> None:
    # run_dir points nowhere: renderers must not touch it.
    from dataclasses import replace

    s = replace(sweep(), run_dir=tmp_path / "does-not-exist")
    assert render_sweep(s) == render_sweep(sweep())


def all_renders_taxed() -> dict[str, str]:
    return {
        "sweep": render_sweep(sweep(tax="per_disposal")),
        "walkforward": render_walkforward(wf(tax="per_disposal")),
        "stress": render_stress(stress(tax="per_disposal")),
        "gate": render_gate(gate_run("per_disposal")),
    }


def test_every_renderer_has_ramp_line_and_cost_lines() -> None:
    for renders in (all_renders(), all_renders_taxed()):
        for name, text in renders.items():
            assert "fiat<->USDT ramp: assumed 1% each way, unverified" in text, name
            for word in ("fees", "slippage", "funding", "tax"):
                assert word in text, (name, word)


def test_tax_notes_only_when_tax_on() -> None:
    note = "Pre-tax = a separate run with tax off; it keeps more cash, so its trade sizes differ."
    for name, text in all_renders_taxed().items():
        flat = " ".join(text.split())
        assert note in flat, name
        assert "released after the tax year ends." in flat, name
    for name, text in all_renders().items():
        assert "separate run with tax off" not in text, name


def test_gate_scope_stays_spot_only() -> None:
    assert "scope: spot only" in render_gate(gate_run("none"))


def test_stress_states_derived_quote_volume_only_with_volume_slippage() -> None:
    from dataclasses import replace

    note = "quote volume derived (not exchange-reported) for: AAAUSDT"
    with_vol = replace(stress(with_volume=True), data_notes=(note,))
    assert f"Data: {note}" in render_stress(with_vol)
    without = replace(stress(with_volume=False), data_notes=(note,))
    assert "derived" not in render_stress(without)


def test_walkforward_tax_none_points_to_fold_parquet_train_scores() -> None:
    # results.parquet always carries train_score (asserted in test_walkforward_run).
    text = " ".join(render_walkforward(wf()).split())
    assert "train scores are shown in the fold parquet" in text


def _open_ended(run: GateRun, close_at_end: bool) -> GateRun:
    def flip(fold: FoldResult) -> FoldResult:
        cfg = fold.test.config
        run_cfg = cfg.run.model_copy(update={"close_at_end": close_at_end})
        test = replace(fold.test, config=cfg.model_copy(update={"run": run_cfg}))
        return replace(fold, test=test)

    folds = tuple(flip(f) for f in run.walkforward.folds)
    return replace(run, walkforward=replace(run.walkforward, folds=folds))


def test_gate_says_after_tax_is_the_liquidation_value_when_positions_stay_open() -> None:
    line = "after-tax = liquidation value (close_at_end = false)"
    assert line in render_gate(_open_ended(gate_run("per_disposal"), False))
    assert line not in render_gate(_open_ended(gate_run("per_disposal"), True))
    assert line not in render_gate(_open_ended(gate_run("none"), False))
