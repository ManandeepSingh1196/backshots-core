"""`bt sweep`, `walkforward`, `stress`, `gate`: research tooling.

Every command checks its options before touching data, and never reaches the holdout set.
"""

from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Annotated, cast

import typer
from pydantic import ValidationError
from rich.markup import escape

from bt.cli.run import (
    StrategiesOpt,
    _console,  # pyright: ignore[reportPrivateUsage]
    _fail,  # pyright: ignore[reportPrivateUsage]
    _print_report,  # pyright: ignore[reportPrivateUsage]
    with_strategies,
)
from bt.core.errors import (
    BtError,
    ConfigError,
    DataSplitError,
    ResearchError,
    RunError,
    StrategyError,
)
from bt.research.gate_run import GatePlan, run_gate
from bt.research.grid import MAX_RUNS, ParamGrid, check_budget, load_grid
from bt.research.report import render_gate, render_stress, render_sweep, render_walkforward
from bt.research.simulate import default_workers
from bt.research.splits import ResearchAccess
from bt.research.stress import SCENARIOS, resolve_scenario, run_stress
from bt.research.sweep import run_sweep
from bt.research.walkforward import run_walkforward
from bt.runs.config import (
    RunConfig,
    gate_plan,
    gate_thresholds,
    load_config,
    parse_override,
    resolve_config,
)
from bt.runs.reader import read_run, resolve_run_ref

_EXIT_FAILED = 1
_EXIT_USAGE = 2

_ConfigOpt = Annotated[Path | None, typer.Option("--config", help="Run config TOML.")]
_SetOpt = Annotated[
    list[str] | None,
    typer.Option("--set", help="Override KEY=VALUE, e.g. run.start=2023-01-01. Repeatable."),
]
_GridOpt = Annotated[Path, typer.Option("--grid", help="Parameter grid TOML.")]
_DatasetOpt = Annotated[
    str, typer.Option("--dataset", help="Data set: design or validation (holdout is refused).")
]
_WorkersOpt = Annotated[
    str,
    typer.Option(
        "--workers", help="Worker processes: an integer >= 1, or auto (min(cores, jobs, 8))."
    ),
]
_MaxRunsOpt = Annotated[int, typer.Option("--max-runs", help="Run budget.")]
_DataDirOpt = Annotated[Path, typer.Option("--data-dir", help="Data root directory.")]
_RunsDirOpt = Annotated[Path, typer.Option("--runs-dir", help="Runs root directory.")]


def _access(console_fail: Callable[[BaseException], typer.Exit], dataset: str) -> ResearchAccess:
    if dataset == "design":
        return "design"
    if dataset == "validation":
        return "validation"
    if dataset == "holdout":
        raise console_fail(
            DataSplitError(
                "holdout is not available to research; only `bt run --holdout` can reach it"
            )
        )
    raise console_fail(ConfigError(f"--dataset must be design or validation, got {dataset!r}"))


def _check_workers(workers: str) -> int | None:
    """The validated `--workers` value: None for auto, else an integer >= 1."""
    if workers.strip().lower() == "auto":
        return None
    try:
        n = int(workers)
    except ValueError as e:
        raise ConfigError(f"--workers must be an integer >= 1 or auto, got {workers!r}") from e
    if n < 1:
        raise ConfigError(f"--workers must be >= 1, got {n}")
    return n


def _resolve_workers(workers: int | None, n_jobs: int) -> int:
    return default_workers(n_jobs) if workers is None else workers


def _execute(
    command: Callable[[], tuple[str, Path | None]],
) -> None:
    """Run `command`, print its report and directory, map errors to exit codes."""
    console = _console()
    try:
        text, run_dir = command()
    except (ConfigError, DataSplitError, StrategyError, RunError, ResearchError) as e:
        raise _fail(console, e, _EXIT_USAGE) from e
    except BtError as e:
        raise _fail(console, e, _EXIT_FAILED) from e
    _print_report(console, text)
    console.print(f"research dir: {escape(str(run_dir))}", markup=False, soft_wrap=True)


def _load(
    config: Path | None, set_values: list[str] | None, strategies: list[str] | None
) -> RunConfig:
    cfg = with_strategies(load_config(config, list(set_values or [])), strategies)
    resolve_config(cfg)
    return cfg


def _override(cfg: RunConfig, set_values: list[str] | None) -> RunConfig:
    """`cfg` with `KEY=VALUE` overrides applied; the result is what the research dir records."""
    if not set_values:
        return cfg
    raw: dict[str, object] = cfg.model_dump(mode="json")
    for item in set_values:
        keys, value = parse_override(item)
        node = raw
        for part in keys[:-1]:
            child: object = node.setdefault(part, {})
            if not isinstance(child, dict):
                raise ConfigError(f"cannot set {'.'.join(keys)}: {part} is not a table")
            node = cast("dict[str, object]", child)
        node[keys[-1]] = value
    try:
        return RunConfig.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(f"invalid run config: {e}") from e


def _load_grid(path: Path, max_runs: int) -> ParamGrid:
    grid = load_grid(path)
    check_budget(grid.size, max_runs)
    return grid


def sweep_cmd(
    grid: _GridOpt,
    config: _ConfigOpt = None,
    set_values: _SetOpt = None,
    strategies: StrategiesOpt = None,
    dataset: _DatasetOpt = "design",
    workers: _WorkersOpt = "auto",
    max_runs: _MaxRunsOpt = MAX_RUNS,
    data_dir: _DataDirOpt = Path("data"),
    runs_dir: _RunsDirOpt = Path("runs"),
) -> None:
    """Run every point of a parameter grid and write a research directory."""
    access = _access(lambda e: _fail(_console(), e, _EXIT_USAGE), dataset)

    def command() -> tuple[str, Path | None]:
        n_workers = _check_workers(workers)
        cfg = _load(config, set_values, strategies)
        g = _load_grid(grid, max_runs)
        result = run_sweep(
            cfg,
            g,
            data_dir=data_dir,
            research_dir=runs_dir / "research",
            access=access,
            workers=_resolve_workers(n_workers, g.size),
            max_runs=max_runs,
        )
        return render_sweep(result), result.run_dir

    _execute(command)


def walkforward_cmd(
    grid: _GridOpt,
    config: _ConfigOpt = None,
    set_values: _SetOpt = None,
    strategies: StrategiesOpt = None,
    dataset: _DatasetOpt = "design",
    train_months: Annotated[int, typer.Option("--train-months")] = 24,
    test_months: Annotated[int, typer.Option("--test-months")] = 6,
    workers: _WorkersOpt = "auto",
    max_runs: _MaxRunsOpt = MAX_RUNS,
    data_dir: _DataDirOpt = Path("data"),
    runs_dir: _RunsDirOpt = Path("runs"),
) -> None:
    """Walk-forward selection over a parameter grid."""
    access = _access(lambda e: _fail(_console(), e, _EXIT_USAGE), dataset)

    def command() -> tuple[str, Path | None]:
        n_workers = _check_workers(workers)
        cfg = _load(config, set_values, strategies)
        g = _load_grid(grid, max_runs)
        result = run_walkforward(
            cfg,
            g,
            data_dir=data_dir,
            research_dir=runs_dir / "research",
            access=access,
            train_months=train_months,
            test_months=test_months,
            workers=_resolve_workers(n_workers, g.size),
            max_runs=max_runs,
        )
        return render_walkforward(result), result.run_dir

    _execute(command)


def stress_cmd(
    run: Annotated[str, typer.Argument(help="Run directory, name, hash8 prefix or 'latest'.")],
    scenario: Annotated[
        list[str] | None, typer.Option("--scenario", help="Scenario name. Repeatable.")
    ] = None,
    set_values: _SetOpt = None,
    dataset: _DatasetOpt = "design",
    strategies: StrategiesOpt = None,
    workers: _WorkersOpt = "auto",
    data_dir: _DataDirOpt = Path("data"),
    runs_dir: _RunsDirOpt = Path("runs"),
) -> None:
    """Replay a stored run's config under stress scenarios."""
    access = _access(lambda e: _fail(_console(), e, _EXIT_USAGE), dataset)

    def command() -> tuple[str, Path | None]:
        n_workers = _check_workers(workers)
        stored = read_run(resolve_run_ref(runs_dir, run)).config
        cfg = with_strategies(_override(stored, set_values), strategies)
        tf = cfg.run.timeframe
        chosen = tuple(resolve_scenario(n, tf) for n in scenario) if scenario else SCENARIOS
        try:
            result = run_stress(
                cfg,
                scenarios=chosen,
                data_dir=data_dir,
                research_dir=runs_dir / "research",
                access=access,
                workers=_resolve_workers(n_workers, len(chosen)),
            )
        except ConfigError as e:
            if "set data.source" in str(e):
                raise ConfigError(f"{e}; pass --set data.source=NAME") from e
            raise
        return render_stress(result), result.run_dir

    _execute(command)


def _parse_day(name: str, value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as e:
        raise ConfigError(f"{name} must be YYYY-MM-DD, got {value!r}") from e


def gate_cmd(
    grid: _GridOpt,
    config: _ConfigOpt = None,
    set_values: _SetOpt = None,
    strategies: StrategiesOpt = None,
    dataset: Annotated[
        str | None, typer.Option("--dataset", help="design or validation (required).")
    ] = None,
    prior_trials: Annotated[
        int | None, typer.Option("--prior-trials", help="Trials already spent (required).")
    ] = None,
    walk_start: Annotated[
        str | None, typer.Option("--walk-start", help="Overrides research.walk.walk_start.")
    ] = None,
    walk_end: Annotated[
        str | None, typer.Option("--walk-end", help="Overrides the walk end (validation_end).")
    ] = None,
    train_months: Annotated[
        int | None, typer.Option("--train-months", help="Overrides research.walk.train_months.")
    ] = None,
    test_months: Annotated[
        int | None, typer.Option("--test-months", help="Overrides research.walk.test_months.")
    ] = None,
    workers: _WorkersOpt = "auto",
    max_runs: _MaxRunsOpt = MAX_RUNS,
    data_dir: _DataDirOpt = Path("data"),
    runs_dir: _RunsDirOpt = Path("runs"),
) -> None:
    """Run the validation plan and print the gate verdict."""

    def usage(e: BaseException) -> typer.Exit:
        return _fail(_console(), e, _EXIT_USAGE)

    if dataset is None:
        raise usage(ConfigError("--dataset is required: design or validation"))
    if prior_trials is None:
        raise usage(ConfigError("--prior-trials is required"))
    access = _access(usage, dataset)

    def command() -> tuple[str, Path | None]:
        n_workers = _check_workers(workers)
        cfg = _load(config, set_values, strategies)
        base = gate_plan(cfg)
        plan = GatePlan(
            base.walk_start if walk_start is None else _parse_day("--walk-start", walk_start),
            base.walk_end if walk_end is None else _parse_day("--walk-end", walk_end),
            base.train_months if train_months is None else train_months,
            base.test_months if test_months is None else test_months,
        )
        g = _load_grid(grid, max_runs)
        result = run_gate(
            cfg,
            g,
            prior_trials=prior_trials,
            access=access,
            plan=plan,
            thresholds=gate_thresholds(cfg),
            data_dir=data_dir,
            research_dir=runs_dir / "research",
            workers=_resolve_workers(n_workers, g.size),
            max_runs=max_runs,
        )
        return render_gate(result), result.run_dir

    _execute(command)
