"""`bt packs list / show / check`: inspect market packs. No network."""

import json
from datetime import date
from pathlib import Path
from typing import Annotated, cast

import typer
from rich.console import Console
from rich.markup import escape

from bt.core.errors import ConfigError
from bt.runs.packs import check_pack, find_pack, installed_packs, load_pack

packs_app = typer.Typer(no_args_is_help=True)


def _value(v: object) -> str:
    """A TOML literal for a value read from a pack's TOML."""
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, list):
        return "[" + ", ".join(_value(x) for x in cast("list[object]", v)) + "]"
    if isinstance(v, dict):
        items = cast("dict[str, object]", v).items()
        return "{ " + ", ".join(f"{json.dumps(k)} = {_value(x)}" for k, x in items) + " }"
    return json.dumps(v)


def _out(console: Console, line: str) -> None:
    console.print(line, markup=False, highlight=False, emoji=False, soft_wrap=True)


def _console() -> Console:
    return Console(highlight=False, emoji=False, width=140)


@packs_app.command("list")
def list_cmd() -> None:
    """List installed packs."""
    console = _console()
    try:
        found = installed_packs()
        rows = [(name, load_pack(str(folder)).version, folder) for name, folder in found]
    except ConfigError as e:
        console.print(f"[red]error: {escape(str(e))}[/red]")
        raise typer.Exit(1) from e
    if not rows:
        _out(console, "no packs installed")
    for name, version, folder in rows:
        _out(console, f"{name}  {version}  {folder}")


@packs_app.command("show")
def show_cmd(ref: Annotated[str, typer.Argument(help="Installed pack name or folder.")]) -> None:
    """Show a pack's metadata, files and the config values it sets."""
    console = _console()
    try:
        p = load_pack(ref)
    except ConfigError as e:
        console.print(f"[red]error: {escape(str(e))}[/red]")
        raise typer.Exit(2) from e
    _out(console, f"name: {p.name}")
    _out(console, f"version: {p.version}")
    _out(console, f"id: {p.pack_id}")
    _out(console, f"base_currency: {p.base_currency or '-'}")
    _out(console, f"markets: {', '.join(p.markets)}")
    _out(console, f"last_reviewed: {p.last_reviewed.isoformat()}")
    _out(console, f"maintainers: {', '.join(p.maintainers)}")
    _out(console, f"files: {', '.join(p.files)}")
    _out(console, "config values set:")
    run = cast("dict[str, object]", p.layer.get("run", {}))
    if run:
        _out(console, "[run]")
        for k, v in run.items():
            _out(console, f"{k} = {_value(v)}")
    market = cast("dict[str, dict[str, object]]", p.layer.get("market", {}))
    if market:
        _out(console, "[market.calendar]")
        for k, v in market["calendar"].items():
            _out(console, f"{k} = {_value(v)}")
    if not p.layer:
        _out(console, "(none)")


@packs_app.command("check")
def check_cmd(
    refs: Annotated[list[str] | None, typer.Argument(help="Packs; default: all installed.")] = None,
) -> None:
    """Check packs for the keys, types and files a pack needs."""
    console = _console()
    bad = False
    try:
        targets = (
            [(r, find_pack(r)) for r in refs] if refs else [(n, f) for n, f in installed_packs()]
        )
    except ConfigError as e:
        console.print(f"[red]error: {escape(str(e))}[/red]")
        raise typer.Exit(1) from e
    for name, root in targets:
        for problem in check_pack(Path(root)):
            bad = True
            _out(console, f"{name}: {problem}")
    if bad:
        raise typer.Exit(1)
    _out(console, "ok")
