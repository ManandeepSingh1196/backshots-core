"""run_stress and stress_folds against hand-computed golden numbers (ticket T060)."""

from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Final

import pytest

import bt.research.stress as stress_mod
from bt.analytics.metrics import curve_stats
from bt.research.curves import stitch_curves
from bt.research.report import render_stress
from bt.research.simulate import BASELINE, SimJob, SimResult, simulate
from bt.research.store import VOLATILE_FILES
from bt.research.stress import SCENARIOS, get_scenario, run_stress, stress_folds
from bt.runs.config import RunConfig, load_config, resolve_config
from tests.golden.test_golden_run import golden_config
from tests.support.examples import EXAMPLES_SOURCE
from tests.support.make_crosscheck_fixture import CROSSCHECK_DIR
from tests.support.make_golden_fixture import FIXTURE_DIR
from tests.support.perp_research import build_perp_research_catalog
from tests.support.stats import same_stats
from tests.support.tax_settings import PER_DISPOSAL_SET

TOL = 1e-9
ACCESS: Final = "validation"  # the golden fixture is synthetic data dated 2024


def window(start: date, end: date) -> RunConfig:
    c = golden_config()
    return resolve_config(
        c.model_copy(update={"run": c.run.model_copy(update={"start": start, "end": end})})
    )


def windows() -> list[RunConfig]:
    return [window(date(2024, 1, 1), date(2024, 1, 2)), window(date(2024, 1, 4), date(2024, 1, 5))]


def files(d: Path) -> dict[str, bytes]:
    return {f.name: f.read_bytes() for f in d.iterdir() if f.name not in VOLATILE_FILES}


def test_run_stress_golden(tmp_path: Path) -> None:
    r = run_stress(golden_config(), data_dir=FIXTURE_DIR, access=ACCESS, research_dir=tmp_path)
    assert r.run_dir is not None
    assert r.run_dir.is_dir()
    assert (r.run_dir / "report.txt").read_text() == render_stress(replace(r, run_dir=None))
    by = {x.scenario: x for x in r.results}
    assert [x.scenario for x in r.results] == ["baseline", *(s.name for s in SCENARIOS)]
    base = by["baseline"].metrics
    f2 = by["fees_2x"].metrics
    s2 = by["slippage_2x"].metrics
    b2 = by["fees_slippage_2x"].metrics
    assert f2["cost_fees_usdt"] == pytest.approx(2 * base["cost_fees_usdt"], rel=1e-12)
    assert s2["cost_slippage_usdt"] == pytest.approx(2 * base["cost_slippage_usdt"], rel=1e-12)
    # hand-computed: fee 0.2% on 511.02 (buy at 102 * 1.002) + 568.86 (sell at 114 * 0.998);
    # fees are not exactly 2x baseline here because doubled slippage moves the fill prices.
    assert b2["cost_fees_usdt"] == pytest.approx(0.002 * (511.02 + 568.86), abs=TOL)
    assert b2["cost_slippage_usdt"] == pytest.approx(2 * base["cost_slippage_usdt"], rel=1e-12)
    # hand-computed: baseline buys at the d2 open; delay_1bar buys at the d3 open.
    assert by["baseline"].equity_after_tax[1] == pytest.approx(1028.97949, abs=TOL)
    d = by["delay_1bar"]
    assert d.equity_after_tax[1] == pytest.approx(1000.0, abs=TOL)
    assert d.equity_after_tax[2] == pytest.approx(1008.91946, abs=TOL)
    assert d.metrics["n_fills"] == base["n_fills"]


def test_baseline_equals_simulate(tmp_path: Path) -> None:
    r = run_stress(golden_config(), data_dir=FIXTURE_DIR, access=ACCESS, research_dir=tmp_path)
    want = simulate(golden_config(), data_dir=FIXTURE_DIR, access=ACCESS, scenario=BASELINE)
    assert r.results[0] == want


def test_workers_parity(tmp_path: Path) -> None:
    cfg = load_config(
        None,
        [
            "run.strategy=ma_cross",
            f'run.strategies=["{EXAMPLES_SOURCE}"]',
            "run.start=2023-01-01",
            "run.end=2023-12-31",
            'universe.symbols=["BTCUSDT"]',
            "universe.kind=spot",
        ],
    )
    a = run_stress(cfg, data_dir=CROSSCHECK_DIR, research_dir=tmp_path / "a", workers=1)
    b = run_stress(cfg, data_dir=CROSSCHECK_DIR, research_dir=tmp_path / "b", workers=2)
    assert a.run_dir is not None
    assert b.run_dir is not None
    assert files(a.run_dir) == files(b.run_dir)
    assert a.run_dir.name.split("_", 1)[1] == b.run_dir.name.split("_", 1)[1]


def test_stress_folds_fees_2x_golden_split() -> None:
    cfgs = windows()
    s = get_scenario("fees_2x")
    sims = [simulate(c, data_dir=FIXTURE_DIR, access=ACCESS, scenario=s) for c in cfgs]
    (out,) = stress_folds(cfgs, [s], data_dir=FIXTURE_DIR, access=ACCESS)
    ts, pre = stitch_curves([(x.ts, x.equity_pre_tax) for x in sims])
    _, post = stitch_curves([(x.ts, x.equity_after_tax) for x in sims])
    assert out.scenario == "fees_2x"
    assert same_stats(out.stats_pre_tax, curve_stats(ts, pre, "1d"))
    assert same_stats(out.stats_after_tax, curve_stats(ts, post, "1d"))
    assert out.costs["cost_fees_usdt"] == pytest.approx(
        sims[0].metrics["cost_fees_usdt"] + sims[1].metrics["cost_fees_usdt"], abs=TOL
    )
    assert out.costs["cost_fees_usdt"] > 0.0
    # hand-computed, window 1: fee 0.2% on the buy 5 * 102 * 1.001 = 510.51 and on the
    # close-at-end sell 5 * 108 * 0.999 = 539.46
    assert sims[0].metrics["cost_fees_usdt"] == pytest.approx(0.002 * (510.51 + 539.46), abs=TOL)


def test_stress_folds_baseline_two_windows() -> None:
    cfgs = windows()
    sims = [simulate(c, data_dir=FIXTURE_DIR, access=ACCESS) for c in cfgs]
    (out,) = stress_folds(cfgs, [BASELINE], data_dir=FIXTURE_DIR, access=ACCESS)
    ts, pre = stitch_curves([(x.ts, x.equity_pre_tax) for x in sims])
    assert out.n_runs == 2
    assert out.n_liquidated == 0
    assert out.n_killed == 0
    assert out.ts == tuple(ts)
    assert out.equity_pre_tax == tuple(pre)


def test_stress_folds_crosscheck_stats() -> None:
    base = load_config(
        None,
        [
            "run.strategy=ma_cross",
            "run.start=2023-01-01",
            "run.end=2023-12-31",
            'universe.symbols=["BTCUSDT"]',
            "universe.kind=spot",
        ],
    )
    cfgs = [
        resolve_config(
            base.model_copy(update={"run": base.run.model_copy(update={"start": a, "end": b})})
        )
        for a, b in ((date(2023, 1, 1), date(2023, 6, 30)), (date(2023, 7, 1), date(2023, 12, 31)))
    ]
    s = get_scenario("fees_2x")
    sims = [simulate(c, data_dir=CROSSCHECK_DIR, scenario=s) for c in cfgs]
    (out,) = stress_folds(cfgs, [s], data_dir=CROSSCHECK_DIR)
    ts, pre = stitch_curves([(x.ts, x.equity_pre_tax) for x in sims])
    assert same_stats(out.stats_pre_tax, curve_stats(ts, pre, "1d"))


def test_stress_folds_counts_killed_and_liquidated(monkeypatch: pytest.MonkeyPatch) -> None:
    cfgs = windows()
    real = [simulate(c, data_dir=FIXTURE_DIR, access=ACCESS) for c in cfgs]

    def fake(jobs: list[SimJob], **k: object) -> list[SimResult]:
        return [replace(real[0], killed=True), replace(real[1], liquidated=True)]

    monkeypatch.setattr(stress_mod, "run_jobs", fake)
    (out,) = stress_folds(cfgs, [BASELINE], data_dir=FIXTURE_DIR, access=ACCESS)
    assert out.n_killed == 1
    assert out.n_liquidated == 1
    assert out.n_runs == 2


def test_stress_runs_a_perp_config_with_tax(tmp_path: Path) -> None:
    data = build_perp_research_catalog(tmp_path / "data")
    perp = load_config(
        None,
        [
            "run.strategy=ma_cross",
            f'run.strategies=["{EXAMPLES_SOURCE}"]',
            "run.start=2023-01-01",
            "run.end=2023-12-31",
            'universe.symbols=["BTCUSDT", "ETHUSDT"]',
            "universe.kind=perp",
            "engine.perp_leverage=2",
            "costs.slippage.model=fixed_bps",
            "costs.slippage.bps=5",
            PER_DISPOSAL_SET,
            "params.fast=5",
            "params.slow=20",
        ],
    )
    r = run_stress(perp, data_dir=data, research_dir=tmp_path / "research")
    by = {x.scenario: x for x in r.results}
    assert list(by) == ["baseline", *(s.name for s in SCENARIOS)]
    base = by["baseline"].metrics
    assert base["cost_tax_usdt"] > 0
    # doubled fees shrink the bought size a little, so the fee bill is not exactly 2x
    assert by["fees_2x"].metrics["cost_fees_usdt"] > 1.9 * base["cost_fees_usdt"]
    for x in r.results:
        assert x.equity_after_tax[-1] <= x.equity_pre_tax[-1] + 1e-9
        assert x.metrics["maint_margin_rate"] == pytest.approx(0.025, abs=1e-12)
    assert r.run_dir is not None
    assert (r.run_dir / "report.txt").is_file()
