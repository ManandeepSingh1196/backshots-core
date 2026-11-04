"""No research entry point reaches validation or holdout data unasked (ticket T064).

Never skip, never xfail: treat like the look-ahead canary.
"""

import ast
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner, Result

import bt.cli.research as cli_research
from bt.cli.main import app
from bt.core.errors import DataSplitError
from bt.data.catalog import Catalog
from bt.data.feed import ParquetFeed
from bt.research.gate_run import run_gate
from bt.research.grid import ParamGrid
from bt.research.simulate import benchmark_curve, simulate
from bt.research.stress import SCENARIOS, run_stress, stress_folds
from bt.research.sweep import run_sweep
from bt.research.walkforward import run_walkforward
from bt.runs.config import RunConfig, load_config

runner = CliRunner()
GRID = ParamGrid(axes=(("fast", (10, 20)), ("slow", (50, 100))))
BASE = [
    "run.strategy=ma_cross",
    'universe.symbols=["BTCUSDT", "ETHUSDT"]',
    "universe.kind=spot",
    "costs.slippage.model=fixed_bps",
    "costs.slippage.bps=5",
]
# (config, data_dir, access); access None means "leave the default"
Entry = Callable[[RunConfig, Path, str | None], object]


def _kw(data_dir: Path, access: str | None) -> dict[str, object]:
    kw: dict[str, object] = {"data_dir": data_dir}
    if access is not None:
        kw["access"] = access
    return kw


def _call(fn: Callable[..., object], c: RunConfig, *pos: object, **kw: object) -> object:
    return fn(c, *pos, **kw)


def _folds(c: RunConfig, **kw: object) -> object:
    return stress_folds([c], SCENARIOS, **kw)  # pyright: ignore[reportArgumentType]


ENTRIES: dict[str, Entry] = {
    "simulate": lambda c, d, a: _call(simulate, c, **_kw(d, a)),
    "benchmark_curve": lambda c, d, a: _call(benchmark_curve, c, **_kw(d, a)),
    "run_sweep": lambda c, d, a: _call(run_sweep, c, GRID, **_kw(d, a)),
    "run_walkforward": lambda c, d, a: _call(run_walkforward, c, GRID, **_kw(d, a)),
    "run_stress": lambda c, d, a: _call(run_stress, c, **_kw(d, a)),
    "stress_folds": lambda c, d, a: _call(_folds, c, **_kw(d, a)),
    "run_gate": lambda c, d, a: _call(run_gate, c, GRID, prior_trials=1, **_kw(d, a)),
}
NO_DEFAULT_ACCESS = {"run_gate"}
# take a RunConfig but never read market data: pure grid and key maths, and the research-dir writer
# check_slice_coverage reads only the catalog manifest, never a bar
NO_DATA_ACCESS = {
    "grid_index",
    "research_hash",
    "write_research",
    "expand_grid",
    "check_slice_coverage",
}


def cfg(start: str, end: str) -> RunConfig:
    return load_config(None, [*BASE, f"run.start={start}", f"run.end={end}"])


@pytest.fixture
def spies(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    real_init, real_read = ParquetFeed.__init__, Catalog.read_klines

    def init(self: ParquetFeed, *a: Any, **k: Any) -> None:  # noqa: ANN401
        calls.append("ParquetFeed")
        real_init(self, *a, **k)

    def read(self: Catalog, *a: Any, **k: Any) -> Any:  # noqa: ANN401
        calls.append("read_klines")
        return real_read(self, *a, **k)

    monkeypatch.setattr(ParquetFeed, "__init__", init)
    monkeypatch.setattr(Catalog, "read_klines", read)
    return calls


@pytest.mark.parametrize("name", list(ENTRIES))
@pytest.mark.parametrize("access", ["design", "validation", "holdout"])
@pytest.mark.parametrize(
    ("start", "end"), [("2025-01-01", "2026-01-01"), ("2026-02-01", "2026-03-01")]
)
def test_beyond_validation_refused(
    name: str, access: str, start: str, end: str, tmp_path: Path, spies: list[str]
) -> None:
    with pytest.raises(DataSplitError):
        ENTRIES[name](cfg(start, end), tmp_path / "missing", access)
    assert spies == []


@pytest.mark.parametrize("name", list(ENTRIES))
def test_default_access_is_design(name: str, tmp_path: Path, spies: list[str]) -> None:
    c = cfg("2023-06-01", "2024-01-01")
    access = "design" if name in NO_DEFAULT_ACCESS else None
    with pytest.raises(DataSplitError):
        ENTRIES[name](c, tmp_path / "missing", access)
    assert spies == []


def _is_public_entry(fn: ast.FunctionDef) -> bool:
    if fn.name.startswith("_"):
        return False
    args = (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)
    return any(
        a.arg == "test_configs"
        or (a.annotation is not None and "RunConfig" in ast.unparse(a.annotation))
        for a in args
    )


def test_every_entry_point_is_covered() -> None:
    import bt.research as pkg

    found: set[str] = set()
    for path in Path(pkg.__file__ or "").parent.glob("*.py"):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.FunctionDef) and _is_public_entry(node):
                found.add(node.name)
    assert found
    assert found - NO_DATA_ACCESS <= set(ENTRIES), f"untested entry points: {found - set(ENTRIES)}"


def write_grid(tmp: Path) -> Path:
    p = tmp / "grid.toml"
    p.write_text("[params]\nfast = [10, 20]\nslow = [50, 100]\n")
    return p


def cli_args(tmp: Path, window: tuple[str, str]) -> list[str]:
    sets = [*BASE, f"run.start={window[0]}", f"run.end={window[1]}"]
    return [
        *[a for s in sets for a in ("--set", s)],
        "--data-dir",
        str(tmp / "missing"),
        "--runs-dir",
        str(tmp / "runs"),
    ]


def invoke_research(command: str, tmp: Path, dataset: str, window: tuple[str, str]) -> Result:
    extra = ["--prior-trials", "1"] if command == "gate" else []
    return runner.invoke(
        app,
        [
            command,
            "--grid",
            str(write_grid(tmp)),
            "--dataset",
            dataset,
            *extra,
            *cli_args(tmp, window),
        ],
    )


@pytest.mark.parametrize("command", ["sweep", "walkforward", "gate"])
@pytest.mark.parametrize("dataset", ["design", "validation", "holdout"])
def test_cli_refuses_beyond_validation(
    command: str, dataset: str, tmp_path: Path, spies: list[str]
) -> None:
    res = invoke_research(command, tmp_path, dataset, ("2025-01-01", "2026-01-01"))
    assert res.exit_code == 2, res.output
    assert spies == []
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("command", ["sweep", "walkforward", "gate"])
def test_cli_holdout_dataset_refused_on_design_window(
    command: str, tmp_path: Path, spies: list[str]
) -> None:
    res = invoke_research(command, tmp_path, "holdout", ("2023-01-01", "2023-12-31"))
    assert res.exit_code == 2, res.output
    assert "bt run --holdout" in res.output.replace("\n", " ")
    assert spies == []


def test_cli_stress_stored_run_beyond_design(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spies: list[str]
) -> None:
    stored = SimpleNamespace(config=cfg("2025-01-01", "2026-01-01"))

    def fake_resolve(_runs_dir: Path, _ref: str) -> Path:
        return tmp_path

    def fake_read(_path: Path) -> SimpleNamespace:
        return stored

    monkeypatch.setattr(cli_research, "resolve_run_ref", fake_resolve)
    monkeypatch.setattr(cli_research, "read_run", fake_read)
    for dataset in ("design", "validation", "holdout"):
        res = runner.invoke(
            app,
            [
                "stress",
                "latest",
                "--dataset",
                dataset,
                "--runs-dir",
                str(tmp_path / "runs"),
                "--data-dir",
                str(tmp_path / "missing"),
            ],
        )
        assert res.exit_code == 2, res.output
    assert spies == []


def run_args(tmp: Path, end: str, *extra: str) -> list[str]:
    sets = [*BASE, "run.start=2025-01-01", f"run.end={end}"]
    return [
        "run",
        *[a for s in sets for a in ("--set", s)],
        *cli_args(tmp, ("x", "y"))[-4:],
        *extra,
    ]


def test_run_guard_blocks_holdout_window(tmp_path: Path) -> None:
    res = runner.invoke(app, run_args(tmp_path, "2026-01-01"))
    assert res.exit_code == 2, res.output
    assert not (tmp_path / "runs").exists()


def test_run_guard_passes_validation_window(tmp_path: Path) -> None:
    res = runner.invoke(app, run_args(tmp_path, "2025-12-31"))
    assert res.exit_code == 1, res.output  # past the guard; the data dir is missing
    assert "WARNING: holdout" not in res.output


def test_run_holdout_flag_passes_with_warning(tmp_path: Path) -> None:
    res = runner.invoke(app, run_args(tmp_path, "2026-01-01", "--holdout"))
    assert res.exit_code == 1, res.output
    assert (
        "WARNING: holdout is single-use per strategy version; "
        "record this run in docs/research-log.md" in res.output.replace("\n", "")
    )


CUSTOM_SPLITS = [
    "research.splits.design_end=2020-12-31",
    "research.splits.validation_end=2021-12-31",
]


def custom_cfg(start: str, end: str) -> RunConfig:
    return load_config(None, [*BASE, *CUSTOM_SPLITS, f"run.start={start}", f"run.end={end}"])


@pytest.mark.parametrize("name", list(ENTRIES))
@pytest.mark.parametrize("access", ["design", "validation", "holdout"])
def test_custom_splits_guard_refuses_holdout_day(
    name: str, access: str, tmp_path: Path, spies: list[str]
) -> None:
    # validation_end + 1 day is the first holdout day under the custom splits
    with pytest.raises(DataSplitError):
        ENTRIES[name](custom_cfg("2020-06-01", "2022-01-01"), tmp_path / "missing", access)
    assert spies == []


@pytest.mark.parametrize("name", list(ENTRIES))
def test_custom_splits_design_access_stops_at_design_end(
    name: str, tmp_path: Path, spies: list[str]
) -> None:
    with pytest.raises(DataSplitError):
        ENTRIES[name](custom_cfg("2020-06-01", "2021-01-01"), tmp_path / "missing", "design")
    assert spies == []


def test_run_backtest_custom_splits_refuses_before_reading(
    tmp_path: Path, spies: list[str]
) -> None:
    from bt.engine.backtest import run_backtest

    with pytest.raises(DataSplitError):
        run_backtest(custom_cfg("2021-01-01", "2022-01-01"), data_dir=tmp_path / "missing")
    assert spies == []


def test_default_guard_unchanged_for_custom_config_fields(tmp_path: Path, spies: list[str]) -> None:
    # a window the custom splits would allow but the defaults hold in the design set
    with pytest.raises(DataSplitError):
        ENTRIES["simulate"](cfg("2023-01-01", "2024-01-01"), tmp_path / "missing", "design")
    assert spies == []
