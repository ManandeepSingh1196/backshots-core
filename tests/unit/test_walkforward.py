"""walk-forward selection logic with a scripted run_jobs (ticket T059)."""

import datetime as dt
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

import bt.research.walkforward as wf
from bt.core.errors import ConfigError, DataSplitError, ResearchError
from bt.research.grid import ParamGrid
from bt.research.simulate import SimJob, SimResult
from bt.research.walkforward import select_best
from bt.runs.config import RunConfig, load_config
from tests.support.make_crosscheck_fixture import CROSSCHECK_DIR

BASE = [
    "run.strategy=ma_cross",
    "run.start=2023-01-01",
    "run.end=2023-12-31",
    'universe.symbols=["BTCUSDT", "ETHUSDT"]',
    "universe.kind=spot",
    "costs.slippage.model=fixed_bps",
    "costs.slippage.bps=5",
]
GRID = ParamGrid(axes=(("fast", (10, 20)), ("slow", (100,))))

Script = Callable[[SimJob], tuple[float, bool, bool]]


def base() -> RunConfig:
    return load_config(None, BASE)


def sim(job: SimJob, score: float, liq: bool, killed: bool) -> SimResult:
    start = dt.datetime.combine(job.config.run.start, dt.time(0), dt.UTC)
    ts = tuple(start + dt.timedelta(days=i) for i in range(3))
    eq = (100.0, 101.0, 102.0)
    return SimResult(job.config, "baseline", {wf.SELECTION_METRIC: score}, ts, eq, eq, liq, killed)


def fast(j: SimJob) -> float:
    v = j.config.params["fast"]
    assert isinstance(v, int)
    return float(v)


def install(monkeypatch: pytest.MonkeyPatch, script: Script) -> list[SimJob]:
    seen: list[SimJob] = []

    def fake(jobs: Sequence[SimJob], **_: object) -> list[SimResult]:
        seen.extend(jobs)
        return [sim(j, *script(j)) for j in jobs]

    monkeypatch.setattr(wf, "run_jobs", fake)
    return seen


def run(tmp_path: Path, max_runs: int = 512) -> wf.WalkForwardResult:
    return wf.run_walkforward(
        base(),
        GRID,
        data_dir=CROSSCHECK_DIR,
        research_dir=tmp_path,
        train_months=6,
        test_months=2,
        max_runs=max_runs,
    )


def test_select_best() -> None:
    assert select_best([0.5, math.nan, 0.9, 0.9]) == 2
    assert select_best([-1.0, -2.0]) == 0
    with pytest.raises(ResearchError):
        select_best([math.nan, math.nan])


def test_no_leak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def train_score(j: SimJob) -> float:
        return fast(j) * (1 + j.config.run.start.month)

    def script_a(j: SimJob) -> tuple[float, bool, bool]:
        return train_score(j), False, False

    install(monkeypatch, script_a)
    a = run(tmp_path / "a")
    train_end = {f.fold.train_end for f in a.folds}

    def script_b(j: SimJob) -> tuple[float, bool, bool]:
        if j.config.run.end in train_end:
            return train_score(j), False, False
        return -123.0, False, False

    install(monkeypatch, script_b)
    b = run(tmp_path / "b")
    assert [f.selected_index for f in a.folds] == [f.selected_index for f in b.folds]
    assert [f.selected_index for f in a.folds] == [1, 1, 1]


def test_train_flags_counted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def script(j: SimJob) -> tuple[float, bool, bool]:
        # fold 0 train: fast=10 liquidated, fast=20 killed; fast=20 scores higher but both are train
        if j.config.run.start == dt.date(2023, 1, 1) and j.config.run.end == dt.date(2023, 6, 30):
            return (1.0, True, False) if j.config.params["fast"] == 10 else (2.0, False, True)
        return fast(j), False, False

    install(monkeypatch, script)
    r = run(tmp_path)
    assert r.n_runs == 9
    assert r.n_liquidated == 1
    assert r.n_killed == 1
    assert not r.folds[0].test.liquidated
    assert not r.folds[0].test.killed


def test_budget_zero_jobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = install(monkeypatch, lambda _j: (1.0, False, False))
    with pytest.raises(ConfigError):
        run(tmp_path / "out", max_runs=8)
    assert seen == []
    assert not (tmp_path / "out").exists()


def test_access_covers_whole_window(tmp_path: Path) -> None:
    cfg = load_config(None, [*BASE, "run.end=2024-01-31"])
    with pytest.raises(DataSplitError):
        wf.run_walkforward(cfg, GRID, data_dir=tmp_path / "missing", research_dir=tmp_path / "out")
    assert not (tmp_path / "out").exists()
