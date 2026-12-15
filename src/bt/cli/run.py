"""`bt run` and `bt show`: backtest from a config, and re-print a past run. No clock, no network."""

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape

from bt.analytics.report import WARNING_PREFIX, render_report
from bt.core.errors import BtError, ConfigError, DataSplitError, RunError, StrategyError
from bt.engine.backtest import run_backtest
from bt.research.splits import Splits, check_window
from bt.runs.config import RunConfig, load_run_layers, resolve_config
from bt.runs.fingerprint import canonical_json
from bt.runs.reader import read_run, resolve_run_ref
from bt.strategy.registry import is_example, list_strategies

_EXIT_FAILED = 1
_EXIT_USAGE = 2
_WIDE = 140

HOLDOUT_WARNING = (
    "WARNING: holdout is single-use per strategy version; record this run in docs/research-log.md"
)

_RunsDirOpt = Annotated[Path, typer.Option("--runs-dir", help="Runs root directory.")]


def _console() -> Console:
    """Plain rich console; wide when not a terminal so report lines are never wrapped."""
    console = Console(highlight=False, emoji=False)
    if not console.is_terminal:
        console = Console(highlight=False, emoji=False, width=_WIDE)
    return console


StrategiesOpt = Annotated[
    list[str] | None,
    typer.Option(
        "--strategies", help="Strategy source: directory, .py file or module. Repeatable."
    ),
]


def with_strategies(cfg: RunConfig, strategies: list[str] | None) -> RunConfig:
    """`cfg` with run.strategies replaced by the CLI values, if any were given."""
    if not strategies:
        return cfg
    run = cfg.run.model_copy(update={"strategies": tuple(strategies)})
    return cfg.model_copy(update={"run": run})


def _fail(console: Console, error: BaseException, code: int) -> typer.Exit:
    console.print(f"[red]error: {escape(type(error).__name__)}: {escape(str(error))}[/red]")
    return typer.Exit(code)


def _print_report(console: Console, text: str) -> None:
    for line in text.splitlines():
        style = "red" if line.startswith(WARNING_PREFIX) else None
        console.print(line, style=style, markup=False, highlight=False, emoji=False, soft_wrap=True)


def run_cmd(
    strategy: Annotated[str | None, typer.Argument(help="Strategy name (run.strategy).")] = None,
    config: Annotated[Path | None, typer.Option("--config", help="Run config TOML.")] = None,
    set_values: Annotated[
        list[str] | None,
        typer.Option("--set", help="Override KEY=VALUE, e.g. run.start=2024-01-01. Repeatable."),
    ] = None,
    data_dir: Annotated[Path, typer.Option("--data-dir", help="Data root directory.")] = Path(
        "data"
    ),
    runs_dir: _RunsDirOpt = Path("runs"),
    holdout: Annotated[
        bool, typer.Option("--holdout", help="Allow a window that reaches the holdout set.")
    ] = False,
    strategies: StrategiesOpt = None,
) -> None:
    """Backtest a strategy and write a run directory."""
    console = _console()
    overrides = ([f"run.strategy={strategy}"] if strategy else []) + list(set_values or [])
    try:
        loaded, sources, pack = load_run_layers(config, overrides)
        cfg: RunConfig = with_strategies(loaded, strategies)
        if strategies:  # --strategies is a command-line override too
            sources["run.strategies"] = "set"
        resolve_config(cfg)
    except (ConfigError, StrategyError) as e:
        raise _fail(console, e, _EXIT_USAGE) from e
    except BtError as e:
        raise _fail(console, e, _EXIT_FAILED) from e
    try:
        check_window(
            cfg.run.start,
            cfg.run.end,
            "holdout" if holdout else "validation",
            splits=Splits.from_config(cfg),
        )
    except DataSplitError as e:
        hint = "" if holdout else "; pass --holdout to `bt run` if you mean it"
        raise _fail(console, DataSplitError(f"{e}{hint}"), _EXIT_USAGE) from e
    except ConfigError as e:
        raise _fail(console, e, _EXIT_USAGE) from e
    if holdout:
        console.print(HOLDOUT_WARNING, style="red", markup=False, soft_wrap=True)
    try:
        result = run_backtest(
            cfg,
            data_dir=data_dir,
            runs_dir=runs_dir,
            allow_holdout=holdout,
            sources=sources,
            pack=pack,
        )
        data = read_run(result.run_dir)
    except ConfigError as e:
        raise _fail(console, e, _EXIT_USAGE) from e
    except BtError as e:
        raise _fail(console, e, _EXIT_FAILED) from e
    _print_report(console, data.report)
    console.print(f"run dir: {escape(str(result.run_dir))}", markup=False, soft_wrap=True)


def show_cmd(
    run: Annotated[str, typer.Argument(help="Run directory, name, hash8 prefix or 'latest'.")],
    runs_dir: _RunsDirOpt = Path("runs"),
) -> None:
    """Re-print the report of a past run."""
    console = _console()
    try:
        run_dir = resolve_run_ref(runs_dir, run)
    except RunError as e:
        raise _fail(console, e, _EXIT_USAGE) from e
    try:
        data = read_run(run_dir)
    except RunError as e:
        raise _fail(console, e, _EXIT_FAILED) from e
    text = render_report(data.config, data.metrics, data.equity, data.meta)
    _print_report(console, text)
    if text != data.report:
        console.print("[yellow]report.txt differs from re-render (older code version?)[/yellow]")


def list_strategies_cmd(strategies: StrategiesOpt = None) -> None:
    """List registered strategies with their default params."""
    console = _console()
    try:
        entries = list_strategies(strategies or ())
    except StrategyError as e:
        raise _fail(console, e, _EXIT_FAILED) from e
    for name, cls in sorted(entries, key=lambda e: e[0]):
        params = canonical_json(cls.Params().model_dump(mode="json"))
        mark = "  (example)" if is_example(cls) else ""
        console.print(
            f"{name}{mark}  {params}", markup=False, highlight=False, emoji=False, soft_wrap=True
        )
