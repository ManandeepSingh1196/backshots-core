"""run_sweep: grid, multiprocessing parity, determinism, bounds (ticket T058)."""

import datetime as dt
import math
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest

import bt.research.sweep as sweep_mod
from bt.core.errors import ConfigError, DataSplitError
from bt.research.grid import ParamGrid
from bt.research.report import render_sweep
from bt.research.simulate import simulate
from bt.research.store import VOLATILE_FILES
from bt.research.sweep import run_sweep
from bt.runs.config import RunConfig, load_config
from bt.runs.fingerprint import canonical_json
from bt.strategy import registry
from tests.support.examples import EXAMPLES_SOURCE
from tests.support.make_crosscheck_fixture import CROSSCHECK_DIR
from tests.support.perp_research import build_perp_research_catalog
from tests.support.tax_settings import PER_DISPOSAL_SET

BASE = [
    "run.strategy=ma_cross",
    f'run.strategies=["{EXAMPLES_SOURCE}"]',
    "run.start=2023-01-01",
    "run.end=2023-12-31",
    'universe.symbols=["BTCUSDT", "ETHUSDT"]',
    "universe.kind=spot",
    "costs.slippage.model=fixed_bps",
    "costs.slippage.bps=5",
]
GRID = ParamGrid(axes=(("fast", (5, 8)), ("slow", (20, 30))))


def base() -> RunConfig:
    return load_config(None, BASE)


def files(d: Path) -> dict[str, bytes]:
    return {f.name: f.read_bytes() for f in d.iterdir() if f.name not in VOLATILE_FILES}


def test_rows_match_simulate(tmp_path: Path) -> None:
    r = run_sweep(base(), GRID, data_dir=CROSSCHECK_DIR, research_dir=tmp_path)
    assert r.run_dir is not None
    assert r.run_dir.is_dir()
    assert r.access == "design"
    df = pl.read_parquet(r.run_dir / "results.parquet")
    assert df.height == 4
    assert df["index"].to_list() == [0, 1, 2, 3]
    assert df.schema["index"] == pl.Int64
    combos = [(5, 20), (5, 30), (8, 20), (8, 30)]
    for i, (fast, slow) in enumerate(combos):
        c = load_config(None, [*BASE, f"params.fast={fast}", f"params.slow={slow}"])
        assert df["params"][i] == canonical_json(r.results[i].config.params)
        assert r.results[i].config.params["fast"] == fast
        want = simulate(c, data_dir=CROSSCHECK_DIR).metrics["sharpe_pre_tax"]
        got = df["sharpe_pre_tax"][i]
        assert got == want or (math.isnan(got) and math.isnan(want))
    assert (r.run_dir / "report.txt").read_text() == render_sweep(replace(r, run_dir=None))


def test_workers_parity(tmp_path: Path) -> None:
    a = run_sweep(base(), GRID, data_dir=CROSSCHECK_DIR, research_dir=tmp_path / "a", workers=1)
    b = run_sweep(base(), GRID, data_dir=CROSSCHECK_DIR, research_dir=tmp_path / "b", workers=2)
    assert a.run_dir is not None
    assert b.run_dir is not None
    assert files(a.run_dir) == files(b.run_dir)
    assert a.run_dir.name.split("_", 1)[1] == b.run_dir.name.split("_", 1)[1]


def test_determinism_and_suffix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ts = dt.datetime(2024, 1, 1, 10, 0, tzinfo=dt.UTC)
    monkeypatch.setattr(sweep_mod, "_utcnow", lambda: ts)
    a = run_sweep(base(), GRID, data_dir=CROSSCHECK_DIR, research_dir=tmp_path)
    b = run_sweep(base(), GRID, data_dir=CROSSCHECK_DIR, research_dir=tmp_path)
    assert a.run_dir is not None
    assert b.run_dir is not None
    assert a.results == b.results
    assert b.run_dir.name == a.run_dir.name + "-2"
    assert files(a.run_dir) == files(b.run_dir)
    monkeypatch.setattr(sweep_mod, "_utcnow", lambda: ts + dt.timedelta(minutes=5))
    c = run_sweep(base(), GRID, data_dir=CROSSCHECK_DIR, research_dir=tmp_path)
    assert c.run_dir is not None
    assert c.run_dir.name.split("_")[-1] == a.run_dir.name.split("_")[-1]


def test_grid_change_changes_hash(tmp_path: Path) -> None:
    a = run_sweep(base(), GRID, data_dir=CROSSCHECK_DIR, research_dir=tmp_path)
    g2 = ParamGrid(axes=(("fast", (5, 8)), ("slow", (20, 40))))
    b = run_sweep(base(), g2, data_dir=CROSSCHECK_DIR, research_dir=tmp_path)
    assert a.run_dir is not None
    assert b.run_dir is not None
    assert a.run_dir.name.split("_")[-1] != b.run_dir.name.split("_")[-1]


def test_budget_raises_before_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def spy(*a: object, **k: object) -> list[object]:
        calls.append(1)
        return []

    monkeypatch.setattr(sweep_mod, "run_jobs", spy)
    big = ParamGrid(axes=(("fast", tuple(range(1, 514))),))
    out = tmp_path / "out"
    with pytest.raises(ConfigError):
        run_sweep(base(), big, data_dir=CROSSCHECK_DIR, research_dir=out)
    with pytest.raises(ConfigError):
        run_sweep(base(), GRID, data_dir=CROSSCHECK_DIR, research_dir=out, max_runs=3)
    assert calls == []
    assert not out.exists()


def test_access_checked_before_data(tmp_path: Path) -> None:
    cfg = load_config(None, [*BASE, "run.end=2024-01-31"])
    with pytest.raises(DataSplitError):
        run_sweep(cfg, GRID, data_dir=tmp_path / "missing", research_dir=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_job_failure_leaves_nothing(tmp_path: Path) -> None:
    bad = load_config(None, [*BASE, 'universe.symbols=["BTCUSDT", "ZZZUSDT"]'])
    out = tmp_path / "out"
    with pytest.raises(Exception, match="ZZZUSDT"):
        run_sweep(bad, GRID, data_dir=CROSSCHECK_DIR, research_dir=out)
    assert not out.exists() or list(out.iterdir()) == []


def test_run_jobs_failure_leaves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: object, **k: object) -> list[object]:
        raise ConfigError("job failed")

    monkeypatch.setattr(sweep_mod, "run_jobs", boom)
    out = tmp_path / "out"
    with pytest.raises(ConfigError):
        run_sweep(base(), GRID, data_dir=CROSSCHECK_DIR, research_dir=out)
    assert not out.exists() or list(out.iterdir()) == []


def test_sweep_workers_run_user_strategy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))  # pyright: ignore[reportPrivateUsage]
    d = tmp_path / "user"
    d.mkdir()
    (d / "t079_sweep.py").write_text(
        "from bt.strategy.registry import register\n"
        "from bt.strategy.base import NoAction, Strategy\n"
        "from pydantic import BaseModel\n\n"
        '@register("t079_sweep")\n'
        "class T079Sweep(Strategy):\n"
        "    class Params(BaseModel):\n"
        "        fast: int = 5\n\n"
        "    def on_bar(self, ctx):\n"
        "        return NoAction()\n"
    )
    cfg = load_config(
        None,
        [
            "run.strategy=t079_sweep",
            f'run.strategies=["{d}"]',
            "run.start=2023-01-01",
            "run.end=2023-12-31",
            'universe.symbols=["BTCUSDT"]',
            "universe.kind=spot",
        ],
    )
    grid = ParamGrid(axes=(("fast", (5, 8)),))
    r = run_sweep(cfg, grid, data_dir=CROSSCHECK_DIR, research_dir=tmp_path / "r", workers=2)
    assert len(r.results) == 2
    assert [x.config.params["fast"] for x in r.results] == [5, 8]


def test_sweep_runs_a_perp_config_with_tax(tmp_path: Path) -> None:
    data = build_perp_research_catalog(tmp_path / "data")
    perp = load_config(
        None,
        [*BASE, "universe.kind=perp", "engine.perp_leverage=2", PER_DISPOSAL_SET],
    )
    r = run_sweep(perp, GRID, data_dir=data, research_dir=tmp_path / "research")
    assert [x.config.universe.kind for x in r.results] == ["perp"] * 4
    for x in r.results:
        assert x.metrics["maint_margin_rate"] == pytest.approx(0.025, abs=1e-12)
        assert x.metrics["missing_funding"] == 0.0
        assert x.metrics["cost_funding_usdt"] != 0.0
    # tax on: after-tax equity never above pre-tax, and it differs where tax was paid
    assert any(x.metrics["cost_tax_usdt"] > 0 for x in r.results)
    for x in r.results:
        assert x.equity_after_tax[-1] <= x.equity_pre_tax[-1] + 1e-9
    assert r.run_dir is not None
    assert "  tax: " in (r.run_dir / "report.txt").read_text()
