"""bt sweep / walkforward / stress / gate through typer's CliRunner (ticket T064)."""

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from bt.cli.main import app
from tests.support.make_crosscheck_fixture import CROSSCHECK_DIR
from tests.support.perp_research import build_perp_research_catalog
from tests.support.tax_settings import PER_DISPOSAL_SET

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
    # a wall-clock name is known but does not apply to 1d bars: a usage error, not "unknown"
    wall = runner.invoke(app, ["stress", "latest", "--scenario", "delay_1h", *common(tmp_path)])
    assert wall.exit_code == 2
    assert "shorter than its delay" in wall.output


def two_source_catalog(tmp: Path) -> Path:
    root = tmp / "two"
    shutil.copytree(CROSSCHECK_DIR, root)
    shutil.copytree(root / "binance", root / "other")
    path = root / "manifest.json"
    doc = json.loads(path.read_text())
    for key, entry in list(doc["files"].items()):
        new = "other/" + key.split("/", 1)[1]
        doc["files"][new] = {**entry, "path": new}
    path.write_text(json.dumps(doc))
    return root


def test_stress_set_data_source_on_two_source_catalog(tmp_path: Path) -> None:
    make_run(tmp_path)
    args = ["--data-dir", str(two_source_catalog(tmp_path)), "--runs-dir", str(tmp_path / "runs")]
    bad = runner.invoke(app, ["stress", "latest", "--scenario", "fees_2x", *args])
    assert bad.exit_code == 2
    assert "--set data.source=" in " ".join(bad.output.split())
    ok = runner.invoke(
        app,
        ["stress", "latest", "--scenario", "fees_2x", "--set", "data.source=binance", *args],
    )
    assert ok.exit_code == 0, ok.output
    (d,) = research_dirs(tmp_path)
    assert 'source = "binance"' in (d / "config.toml").read_text()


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


def test_gate_on_a_perp_config_with_tax(tmp_path: Path, grid: Path) -> None:
    data = build_perp_research_catalog(tmp_path / "data")
    sets = [s for s in SETS if not s.startswith(("universe.kind", "costs.tax"))]
    sets += ["universe.kind=perp", "engine.perp_leverage=2", PER_DISPOSAL_SET]
    plan = ["--walk-start", "2023-01-01", "--walk-end", "2023-12-31"]
    plan += ["--train-months", "6", "--test-months", "2", "--dataset", "design"]
    args = ["gate", "--grid", str(grid), "--prior-trials", "1", *plan]
    args += [a for x in sets for a in ("--set", x)]
    args += ["--data-dir", str(data), "--runs-dir", str(tmp_path / "runs")]
    res = runner.invoke(app, args)
    assert res.exit_code == 0, res.output
    assert "tax model: per_disposal" in res.output
    assert "perp runs: 38" in res.output
    (d,) = [p for p in research_dirs(tmp_path) if (p / "gate.parquet").exists()]
    assert "tax model: per_disposal" in (d / "report.txt").read_text()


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


@pytest.mark.parametrize("workers", ["abc", "1.5", "-2", ""])
def test_workers_not_a_positive_int_or_auto(tmp_path: Path, grid: Path, workers: str) -> None:
    res = runner.invoke(
        app, ["sweep", "--grid", str(grid), "--workers", workers, *set_args(), *common(tmp_path)]
    )
    assert res.exit_code == 2
    assert research_dirs(tmp_path) == []


def test_workers_auto_and_explicit_one_give_the_same_sweep(tmp_path: Path, grid: Path) -> None:
    for name, workers in (("auto", "auto"), ("one", "1")):
        res = runner.invoke(
            app,
            [
                "sweep",
                "--grid",
                str(grid),
                "--workers",
                workers,
                *set_args(),
                *common(tmp_path / name),
            ],
        )
        assert res.exit_code == 0, res.output
    (a,) = research_dirs(tmp_path / "auto")
    (b,) = research_dirs(tmp_path / "one")
    for f in ("results.parquet", "summary.json", "config.toml"):
        assert (a / f).read_bytes() == (b / f).read_bytes()


def test_show_latest_ignores_research(tmp_path: Path, grid: Path) -> None:
    make_run(tmp_path)
    res = runner.invoke(app, ["sweep", "--grid", str(grid), *set_args(), *common(tmp_path)])
    assert res.exit_code == 0, res.output
    shown = runner.invoke(app, ["show", "latest", "--runs-dir", str(tmp_path / "runs")])
    assert shown.exit_code == 0, shown.output
    assert "ma_cross" in shown.output


# splits scaled to the fixture (data 2023-01-01..2024-02-04)
SPLIT_SETS = ["research.splits.design_end=2023-03-31", "research.splits.validation_end=2023-09-30"]
REGIME_SETS = [
    'research.regimes=[{name="first", start=2023-01-01, end=2023-05-31},'
    ' {name="second", start=2023-06-01, end=2023-09-30}]',
    "research.walk.walk_start=2023-01-01",
    "research.walk.train_months=3",
    "research.walk.test_months=2",
    "research.gate.min_positive_regimes=1",
]


def split_args(*sets: str, end: str = "2023-09-30") -> list[str]:
    own = [s for s in SETS if not s.startswith("run.end=")] + [f"run.end={end}"]
    return [a for s in (*own, *sets) for a in ("--set", s)]


def run_cmd(tmp: Path, *sets: str, end: str) -> list[str]:
    return [
        "run",
        *split_args(*sets, end=end),
        "--set",
        "params.fast=10",
        "--set",
        "params.slow=50",
    ]


def test_run_default_splits_header_and_meta(tmp_path: Path) -> None:
    res = runner.invoke(app, [*run_cmd(tmp_path, end="2023-12-31"), *common(tmp_path)])
    assert res.exit_code == 0, res.output
    out = res.output.replace("\n", " ")
    assert "splits (default): design to 2023-12-31, validation to 2025-12-31" in out
    assert "declared by the user" not in out
    (meta_path,) = (tmp_path / "runs").glob("*/meta.json")
    assert json.loads(meta_path.read_text())["splits"] == {
        "design_end": "2023-12-31",
        "validation_end": "2025-12-31",
        "holdout_start": "2026-01-01",
        "default": True,
    }


def test_run_custom_splits_header_meta_and_guard(tmp_path: Path) -> None:
    refused = runner.invoke(
        app, [*run_cmd(tmp_path, *SPLIT_SETS, end="2023-10-01"), *common(tmp_path)]
    )
    assert refused.exit_code == 2, refused.output
    assert not (tmp_path / "runs").exists()  # nothing read, nothing written
    res = runner.invoke(app, [*run_cmd(tmp_path, *SPLIT_SETS, end="2023-09-30"), *common(tmp_path)])
    assert res.exit_code == 0, res.output
    out = res.output.replace("\n", " ")
    assert "splits (custom): design to 2023-03-31, validation to 2023-09-30" in out
    assert "holdout from 2023-10-01" in out
    assert "splits declared by the user" in out
    (meta_path,) = (tmp_path / "runs").glob("*/meta.json")
    assert json.loads(meta_path.read_text())["splits"] == {
        "design_end": "2023-03-31",
        "validation_end": "2023-09-30",
        "holdout_start": "2023-10-01",
        "default": False,
    }


def gate_cmd(tmp: Path, grid: Path, *sets: str) -> list[str]:
    return [
        "gate",
        "--grid",
        str(grid),
        *split_args(*sets),
        "--prior-trials",
        "1",
        "--dataset",
        "validation",
        *common(tmp),
    ]


def test_gate_custom_splits_needs_regimes_and_walk(tmp_path: Path, grid: Path) -> None:
    res = runner.invoke(app, gate_cmd(tmp_path, grid, *SPLIT_SETS))
    assert res.exit_code == 2, res.output
    assert "no walk-forward fold" in res.output.replace("\n", " ")
    assert research_dirs(tmp_path) == []
    ok = runner.invoke(app, gate_cmd(tmp_path, grid, *SPLIT_SETS, *REGIME_SETS))
    assert ok.exit_code == 0, ok.output
    assert "splits declared by the user" in ok.output.replace("\n", " ")
    assert "gate thresholds: custom" in ok.output  # 2 regimes and min_positive_regimes=1
    assert "first" in ok.output
    assert "second" in ok.output
    assert "2020-21 bull" not in ok.output


def test_gate_regime_table_has_one_row_per_regime(tmp_path: Path, grid: Path) -> None:
    res = runner.invoke(app, gate_cmd(tmp_path, grid, *SPLIT_SETS, *REGIME_SETS))
    assert res.exit_code == 0, res.output
    (d,) = [p for p in research_dirs(tmp_path) if (p / "gate.parquet").exists()]
    summary = json.loads((d / "summary.json").read_text())
    assert len(summary["regime_returns"]) == 2


def test_gate_threshold_override_reaches_the_gate(tmp_path: Path, grid: Path) -> None:
    res = runner.invoke(
        app,
        gate_cmd(tmp_path, grid, *SPLIT_SETS, *REGIME_SETS, "research.gate.min_oos_sharpe=0.5"),
    )
    assert res.exit_code == 0, res.output
    assert ">= 0.50" in res.output
    assert "gate thresholds: custom" in res.output


def test_walkforward_empty_validation_slice_is_research_error(tmp_path: Path, grid: Path) -> None:
    sets = ["research.splits.design_end=2024-06-30", "research.splits.validation_end=2024-12-31"]
    res = runner.invoke(
        app,
        [
            "walkforward",
            "--grid",
            str(grid),
            *split_args(*sets, end="2024-12-31"),
            "--dataset",
            "validation",
            *common(tmp_path),
        ],
    )
    assert res.exit_code == 2, res.output
    text = res.output.replace("\n", " ")
    assert "validation slice 2024-07-01..2024-12-31" in text
    assert "no catalog data" in text
    assert "2023-01-01..2024-02-04" in text
    assert research_dirs(tmp_path) == []


def test_sweep_empty_design_slice_is_research_error(tmp_path: Path, grid: Path) -> None:
    sets = [
        "research.splits.design_end=2022-06-30",
        "research.splits.validation_end=2022-12-31",
        "run.start=2022-01-01",
    ]
    res = runner.invoke(
        app,
        ["sweep", "--grid", str(grid), *split_args(*sets, end="2022-06-30"), *common(tmp_path)],
    )
    assert res.exit_code == 2, res.output
    assert "design slice" in res.output.replace("\n", " ")
