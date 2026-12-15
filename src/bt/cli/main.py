"""The `bt` command-line entry point."""

import typer

from bt.cli.data import data_app
from bt.cli.packs import packs_app
from bt.cli.research import gate_cmd, stress_cmd, sweep_cmd, walkforward_cmd
from bt.cli.run import list_strategies_cmd, run_cmd, show_cmd

app = typer.Typer(no_args_is_help=True, help="Crypto backtest and trading engine.")
app.add_typer(data_app, name="data", help="Download, validate and inspect market data.")
list_app = typer.Typer(no_args_is_help=True, help="List registered items.")
list_app.command("strategies")(list_strategies_cmd)
app.add_typer(list_app, name="list")
app.add_typer(packs_app, name="packs", help="List, show and check market packs.")
app.command("run")(run_cmd)
app.command("show")(show_cmd)
app.command("sweep")(sweep_cmd)
app.command("walkforward")(walkforward_cmd)
app.command("stress")(stress_cmd)
app.command("gate")(gate_cmd)


@app.callback()
def main() -> None:
    """Crypto backtest and trading engine."""
