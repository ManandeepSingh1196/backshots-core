"""bt sweep / walkforward / stress / gate through typer's CliRunner (ticket T064)."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from bt.cli.main import app
from tests.support.make_crosscheck_fixture import CROSSCHECK_DIR

runner = CliRunner()

SETS = [
    "run.strategy=ma_cross",
    "run.start=2023-01-01",
    "run.end=2023-12-31",
    'universe.symbols=["BTCUSDT", "ETHUSDT"]',
    "universe.kind=spot",
    "costs.slippage.model=fixed_bps",
    "costs.slippage.bps=5",
    "costs.tax.model=none",
]
GRID = "[params]\nfast = [10, 20]\nslow = [50, 100]\n"


def set_args() -> list[str]:
    return [a for s in SETS for a in ("--set", s)]


def common(tmp: Path) -> list[str]:
    return ["--data-dir", str(CROSSCHECK_DIR), "--runs-dir", str(tmp / "runs")]


@pytest.fixture
def grid(tmp_path: Path) -> Path:
    p = tmp_path / "grid.toml"
    p.write_text(GRID)
    return p


def research_dirs(tmp: Path) -> list[Path]:
    root = tmp / "runs" / "research"
    return list(root.iterdir()) if root.exists() else []


def make_run(tmp: Path) -> None:
    res = runner.invoke(
        app,
        ["run", *set_args(), *common(tmp), "--set", "params.fast=10", "--set", "params.slow=50"],
    )
    assert res.exit_code == 0, res.output


def test_sweep(tmp_path: Path, grid: Path) -> None:
    res = runner.invoke(app, ["sweep", "--grid", str(grid), *set_args(), *common(tmp_path)])
    assert res.exit_code == 0, res.output
    assert len(research_dirs(tmp_path)) == 1
    assert "tax not modelled; after-tax = pre-tax" in res.output
    assert "research dir:" in res.output


def test_walkforward(tmp_path: Path, grid: Path) -> None:
    args = ["--train-months", "6", "--test-months", "2"]
    res = runner.invoke(
        app, ["walkforward", "--grid", str(grid), *args, *set_args(), *common(tmp_path)]
    )
    assert res.exit_code == 0, res.output
    assert len(research_dirs(tmp_path)) == 1


def test_stress(tmp_path: Path) -> None:
    make_run(tmp_path)
    res = runner.invoke(app, ["stress", "latest", "--scenario", "fees_2x", *common(tmp_path)])
    assert res.exit_code == 0, res.output
    bad = runner.invoke(app, ["stress", "latest", "--scenario", "nope", *common(tmp_path)])
    assert bad.exit_code == 2


def test_gate(tmp_path: Path, grid: Path) -> None:
    plan = ["--walk-start", "2023-01-01", "--walk-end", "2023-12-31"]
    plan += ["--train-months", "6", "--test-months", "2"]
    base = ["gate", "--grid", str(grid), *set_args(), "--prior-trials", "1", *common(tmp_path)]
    ok = runner.invoke(app, [*base, "--dataset", "design", *plan])
    assert ok.exit_code == 0, ok.output
    assert "Verdict: PENDING" not in ok.output
    assert "tax model: none" in ok.output
    assert runner.invoke(app, [*base, "--dataset", "design"]).exit_code == 2
    assert runner.invoke(app, [*base, *plan]).exit_code == 2
    no_trials = ["gate", "--grid", str(grid), *set_args(), "--dataset", "design", *plan]
    assert runner.invoke(app, [*no_trials, *common(tmp_path)]).exit_code == 2


def test_grid_errors(tmp_path: Path) -> None:
    missing = runner.invoke(
        app, ["sweep", "--grid", str(tmp_path / "no.toml"), *set_args(), *common(tmp_path)]
    )
    assert missing.exit_code == 2
    big = tmp_path / "big.toml"
    big.write_text(f"[params]\nfast = {list(range(1, 4))}\nslow = {list(range(20, 191))}\n")
    res = runner.invoke(app, ["sweep", "--grid", str(big), *set_args(), *common(tmp_path)])
    assert res.exit_code == 2
    assert research_dirs(tmp_path) == []


def test_workers_zero(tmp_path: Path, grid: Path) -> None:
    res = runner.invoke(
        app, ["sweep", "--grid", str(grid), "--workers", "0", *set_args(), *common(tmp_path)]
    )
    assert res.exit_code == 2
    assert research_dirs(tmp_path) == []


def test_show_latest_ignores_research(tmp_path: Path, grid: Path) -> None:
    make_run(tmp_path)
    res = runner.invoke(app, ["sweep", "--grid", str(grid), *set_args(), *common(tmp_path)])
    assert res.exit_code == 0, res.output
    shown = runner.invoke(app, ["show", "latest", "--runs-dir", str(tmp_path / "runs")])
    assert shown.exit_code == 0, shown.output
    assert "ma_cross" in shown.output
