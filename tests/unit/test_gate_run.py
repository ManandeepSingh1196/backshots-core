"""run_gate planning, guards and evidence wiring with scripted sims (ticket T063)."""

import datetime as dt
import math
from collections.abc import Sequence
from pathlib import Path

import pytest

import bt.research.gate_run as gr
from bt.analytics.metrics import curve_stats
from bt.core.errors import ConfigError, DataSplitError
from bt.research.gate_run import GatePlan, plan_runs, run_gate
from bt.research.grid import ParamGrid
from bt.research.simulate import BASELINE, SimJob, SimResult, StressScenario
from bt.research.splits import walk_forward_folds
from bt.research.stress import GATE_SCENARIOS, StressedCurve
from bt.research.walkforward import FoldResult, WalkForwardResult
from bt.runs.config import RunConfig, load_config

BASE = [
    "run.strategy=ma_cross",
    "run.start=2023-01-01",
    "run.end=2023-12-31",
    'universe.symbols=["BTCUSDT", "ETHUSDT"]',
    "universe.kind=spot",
    "params.fast=10",
    "params.slow=50",
]
GRID = ParamGrid(axes=(("fast", (10, 20)), ("slow", (50, 100))))
PLAN = GatePlan(dt.date(2023, 1, 1), dt.date(2023, 12, 31), 6, 2)
MISSING = Path("/nonexistent/backshots-data")
GOOD = 0.01
BAD = -0.004


def cfg(*extra: str) -> RunConfig:
    return load_config(None, [*BASE, *extra])


def daily(start: dt.date, n: int) -> tuple[dt.datetime, ...]:
    t0 = dt.datetime.combine(start, dt.time(0), dt.UTC)
    return tuple(t0 + dt.timedelta(days=i) for i in range(n))


def curve(n: int, drift: float) -> tuple[float, ...]:
    out = [100.0]
    for i in range(1, n):
        out.append(out[-1] * (1.0 + drift + (0.002 if i % 2 else -0.002)))
    return tuple(out)


def sim(
    c: RunConfig,
    n: int = 30,
    drift: float = GOOD,
    after: float | None = None,
    liq: bool = False,
    killed: bool = False,
    name: str = "baseline",
    sharpe: float = 1.0,
) -> SimResult:
    ts = daily(c.run.start, n)
    pre = curve(n, drift)
    post = curve(n, drift if after is None else after)
    metrics = {
        "sharpe_pre_tax": sharpe,
        "sharpe_after_tax": sharpe,
        "cost_fees_usdt": 1.0,
        "cost_slippage_usdt": 2.0,
        "cost_funding_usdt": 0.0,
        "cost_tax_usdt": 0.0,
    }
    return SimResult(c, name, metrics, ts, pre, post, liq, killed)


class Script:
    """Scripted replacements for the three sim entry points."""

    def __init__(
        self,
        drift: float = GOOD,
        after: float | None = None,
        wf_drift: float = GOOD,
        wf_killed: int = 0,
        wf_liq: int = 0,
        stress_liq: bool = False,
    ) -> None:
        self.drift = drift
        self.after = after
        self.wf_drift = wf_drift
        self.wf_killed = wf_killed
        self.wf_liq = wf_liq
        self.stress_liq = stress_liq
        self.n_jobs = 0

    def walkforward(self, config: RunConfig, grid: ParamGrid, **_: object) -> WalkForwardResult:
        folds = walk_forward_folds(config.run.start, config.run.end, 6, 2)
        n = grid.size * len(folds) + len(folds)
        ts = daily(folds[0].test_start, 60)
        eq = curve(60, self.wf_drift)
        st = curve_stats(ts, eq, "1d")
        fr = tuple(FoldResult(f, 0, 1.0, sim(config)) for f in folds)
        return WalkForwardResult(
            None, "design", grid, fr, ts, eq, eq, st, st, {}, n, self.wf_liq, self.wf_killed, "x"
        )

    def stress(
        self, cfgs: Sequence[RunConfig], scenarios: Sequence[StressScenario], **_: object
    ) -> tuple[StressedCurve, ...]:
        out: list[StressedCurve] = []
        ts = daily(cfgs[0].run.start, 60)
        pre = curve(60, self.drift)
        post = curve(60, self.drift if self.after is None else self.after)
        costs = {
            "cost_fees_usdt": 3.0,
            "cost_slippage_usdt": 4.0,
            "cost_funding_usdt": 0.0,
            "cost_tax_usdt": 0.0,
        }
        for s in scenarios:
            liq = 1 if (self.stress_liq and s.name == "delay_1bar") else 0
            out.append(
                StressedCurve(
                    s.name,
                    ts,
                    pre,
                    post,
                    curve_stats(ts, pre, "1d"),
                    curve_stats(ts, post, "1d"),
                    costs,
                    len(cfgs),
                    liq,
                    0,
                )
            )
        return tuple(out)

    def jobs(self, jobs: Sequence[SimJob], **_: object) -> list[SimResult]:
        self.n_jobs += len(jobs)
        if len(jobs) == 1:  # the regime run, 2020 through 2025
            c = jobs[0].config.model_copy(
                update={"run": jobs[0].config.run.model_copy(update={"start": dt.date(2020, 1, 1)})}
            )
            return [sim(c, n=2192, drift=0.001, after=0.001)]
        return [sim(j.config, killed=False, sharpe=1.0 + 0.01 * i) for i, j in enumerate(jobs)]


def install(mp: pytest.MonkeyPatch, s: Script) -> None:
    mp.setattr(gr, "run_walkforward", s.walkforward)
    mp.setattr(gr, "stress_folds", s.stress)
    mp.setattr(gr, "run_jobs", s.jobs)
    # a benchmark that moves a little, on the same days as the fixed curve
    ts = daily(dt.date(2023, 7, 1), 60)

    def bench(*_: object, **__: object) -> tuple[list[dt.datetime], list[float]]:
        return list(ts), list(curve(60, 0.0005))

    mp.setattr(gr, "benchmark_curve", bench)


def go(tmp: Path, c: RunConfig | None = None, **kw: object) -> gr.GateRun:
    return run_gate(
        c or cfg(),
        GRID,
        prior_trials=1,
        access="design",
        plan=PLAN,
        data_dir=MISSING,
        research_dir=tmp,
        **kw,  # pyright: ignore[reportArgumentType]
    )


def test_plan_runs() -> None:
    assert plan_runs(27, 4, 5) == 108 + 4 + 4 + 27 + 20 + 1 == 164
    assert plan_runs(2, 2, 5) == 4 + 2 + 2 + 2 + 10 + 1 == 21
    assert len(GATE_SCENARIOS) == 5


def test_budget_overrun_no_jobs_no_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = Script()
    install(monkeypatch, s)
    with pytest.raises(ConfigError):
        go(tmp_path, max_runs=37)  # plan needs 38
    assert s.n_jobs == 0
    assert list(tmp_path.iterdir()) == []


def test_off_grid_before_data(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        go(tmp_path, cfg("params.fast=11"))


def test_negative_prior_trials(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        run_gate(
            cfg(), GRID, prior_trials=-1, access="design", plan=PLAN, data_dir=MISSING,
            research_dir=tmp_path,
        )  # fmt: skip


@pytest.mark.parametrize("access", ["design", "validation"])
def test_walk_end_in_holdout(tmp_path: Path, access: str) -> None:
    plan = GatePlan(dt.date(2023, 1, 1), dt.date(2026, 1, 1), 6, 2)
    with pytest.raises(DataSplitError):
        run_gate(
            cfg(), GRID, prior_trials=1, access=access,  # pyright: ignore[reportArgumentType]
            plan=plan, data_dir=MISSING, research_dir=tmp_path,
        )  # fmt: skip
    assert list(tmp_path.iterdir()) == []


def test_config_end_beyond_access(tmp_path: Path) -> None:
    c = cfg("run.start=2024-01-01", "run.end=2026-01-01")
    plan = GatePlan(dt.date(2024, 1, 1), dt.date(2025, 12, 31), 6, 2)
    with pytest.raises(DataSplitError):
        run_gate(
            c, GRID, prior_trials=1, access="validation", plan=plan, data_dir=MISSING,
            research_dir=tmp_path,
        )  # fmt: skip


def test_design_access_default_plan(tmp_path: Path) -> None:
    with pytest.raises(DataSplitError):
        run_gate(
            cfg(), GRID, prior_trials=1, access="design", data_dir=MISSING, research_dir=tmp_path
        )


def test_tax_model_gives_a_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, Script())
    r = go(tmp_path / "a", cfg("costs.tax.model=india_vda"))
    assert r.tax_model == "india_vda"
    assert [i.status for i in r.result.items] == ["n/a", *["pass"] * 6]
    assert r.result.verdict == "pass"
    install(monkeypatch, Script(after=BAD))  # pre-tax is good, after-tax is not
    r = go(tmp_path / "b", cfg("costs.tax.model=india_vda"))
    assert r.result.verdict == "fail"
    assert r.stability.passed
    assert r.evidence.n_runs == 38
    assert r.n_trials == 5


def test_no_tax_is_judged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The pending rule was India-specific and is removed; tax none is judged like any model.
    install(monkeypatch, Script())
    r = go(tmp_path, cfg("costs.tax.model=none"))
    assert r.result.verdict == "pass"
    assert [i.status for i in r.result.items] == ["n/a", *["pass"] * 6]
    assert r.oos_costs is r.fixed.costs
    assert not r.any_killed


def test_liquidated_stress_sim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, Script(stress_liq=True))
    r = go(tmp_path, cfg("costs.tax.model=india_vda"))
    assert r.evidence.n_liquidated_runs == 1
    assert r.result.verdict == "fail"
    assert r.result.items[0].status == "fail"


def test_liquidated_train_sim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, Script(wf_liq=1))
    r = go(tmp_path, cfg("costs.tax.model=india_vda"))
    assert r.evidence.n_liquidated_runs == 1
    assert r.result.verdict == "fail"


def test_killed_train_sim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, Script(wf_killed=1))
    r = go(tmp_path)
    assert r.any_killed


def test_selection_does_not_move_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tax = cfg("costs.tax.model=india_vda")
    install(monkeypatch, Script(wf_drift=GOOD))
    a = go(tmp_path / "a", tax)
    install(monkeypatch, Script(wf_drift=BAD))
    b = go(tmp_path / "b", tax)
    assert a.evidence.selection_sharpe.pre_tax > 0.0 > b.evidence.selection_sharpe.pre_tax
    assert a.evidence.oos_sharpe == b.evidence.oos_sharpe
    assert a.result == b.result
    assert math.isclose(a.evidence.oos_sharpe.pre_tax, a.fixed.stats_pre_tax.sharpe, abs_tol=1e-12)
    assert b.evidence.oos_sharpe.pre_tax != b.evidence.selection_sharpe.pre_tax
    assert BASELINE.name == a.fixed.scenario


TWO_REGIMES = (
    'research.regimes=[{name="h1", start=2023-01-01, end=2023-06-30},'
    ' {name="h2", start=2023-07-01, end=2023-12-31}]'
)


def test_two_custom_regimes_give_two_rows_and_n_regimes_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bt.runs.config import gate_thresholds

    install(monkeypatch, Script())
    c = cfg(TWO_REGIMES, "research.gate.min_positive_regimes=1")
    th = gate_thresholds(c)
    assert th.n_regimes == 2
    r = go(tmp_path, c, thresholds=th)
    assert [x.name for x in r.regimes] == ["h1", "h2"]
    assert len(r.evidence.regime_returns) == 2
    assert r.thresholds.n_regimes == 2


def test_regimes_after_validation_end_refused_before_data(tmp_path: Path) -> None:
    c = cfg(
        "research.splits.design_end=2022-06-30",
        "research.splits.validation_end=2022-12-31",
        "run.start=2022-01-01",
        "run.end=2022-12-31",
    )
    with pytest.raises(ConfigError, match="regime"):
        run_gate(
            c,
            GRID,
            prior_trials=1,
            access="validation",
            plan=GatePlan(dt.date(2022, 1, 1), dt.date(2022, 12, 31), 3, 1),
            data_dir=MISSING,
            research_dir=tmp_path,
        )
    assert not any(tmp_path.iterdir())


def test_daily_returns_one_per_utc_day_at_1h() -> None:
    ts = [dt.datetime(2024, 1, 1, tzinfo=dt.UTC) + dt.timedelta(hours=i) for i in range(72)]
    eq = [100.0 + (i % 5) for i in range(72)]
    r = gr._daily_returns(ts, eq, "1h")  # pyright: ignore[reportPrivateUsage]
    assert len(r) == 3
    assert r[0] == pytest.approx(eq[23] / eq[0] - 1.0, abs=1e-12)
    assert r[1] == pytest.approx(eq[47] / eq[23] - 1.0, abs=1e-12)
    assert r[2] == pytest.approx(eq[71] / eq[47] - 1.0, abs=1e-12)


def test_judged_after_tax_curve_ends_at_the_liquidation_value() -> None:
    from bt.research.simulate import _judged_after_tax  # pyright: ignore[reportPrivateUsage]

    curve_in = [1000.0, 1050.0, 1100.0]
    metrics = {"deferred_tax_usdt": 31.2, "final_equity_usdt_after_tax_liquidation": 1068.8}
    out = _judged_after_tax(curve_in, metrics)
    assert out[:2] == (1000.0, 1050.0)
    assert out[-1] == pytest.approx(1068.8, abs=1e-9)
    # total return, final drawdown and CAGR of the judged curve include the deferred tax
    ts = daily(dt.date(2024, 1, 1), 3)
    stats = curve_stats(ts, list(out), "1d")
    assert stats.total_return == pytest.approx(0.0688, abs=1e-12)
    # no deferred tax: the curve is untouched
    same = _judged_after_tax(curve_in, {"deferred_tax_usdt": 0.0})
    assert same == (1000.0, 1050.0, 1100.0)
    assert _judged_after_tax(curve_in, {}) == (1000.0, 1050.0, 1100.0)
