"""`bt packs list / show / check`: inspect market packs. No network."""

import json
from datetime import date, time
from pathlib import Path
from typing import Annotated, cast

import typer
from rich.console import Console
from rich.markup import escape

from bt.core.errors import ConfigError
from bt.costs.charges import ChargeRow, ChargeSchedule
from bt.runs.packs import check_pack, find_pack, installed_pack_results, load_pack

packs_app = typer.Typer(no_args_is_help=True)


def _value(v: object) -> str:
    """A TOML literal for a value read from a pack's TOML."""
    if isinstance(v, date | time):
        return v.isoformat()
    if isinstance(v, list):
        return "[" + ", ".join(_value(x) for x in cast("list[object]", v)) + "]"
    if isinstance(v, dict):
        items = cast("dict[str, object]", v).items()
        return (
            "{ "
            + ", ".join(f"{json.dumps(k, ensure_ascii=False)} = {_value(x)}" for k, x in items)
            + " }"
        )
    return json.dumps(v, ensure_ascii=False)  # TOML has no surrogate escapes


def _out(console: Console, line: str) -> None:
    console.print(line, markup=False, highlight=False, emoji=False, soft_wrap=True)


def _console() -> Console:
    return Console(highlight=False, emoji=False, width=140)


@packs_app.command("list")
def list_cmd() -> None:
    """List installed packs."""
    console = _console()
    found = installed_pack_results()
    if not found:
        _out(console, "no packs installed")
    bad = False
    for name, folder in found:
        try:
            if isinstance(folder, ConfigError):
                raise folder
            _out(console, f"{name}  {load_pack(str(folder)).version}  {folder}")
        except ConfigError as e:
            bad = True
            console.print(f"[red]error: {escape(name)}: {escape(str(e))}[/red]")
    if bad:
        raise typer.Exit(1)


def _charge_line(r: ChargeRow) -> str:
    base = f"rate = {r.rate}" if r.rate is not None else f"amount = {r.amount}"
    parts = [
        f"charges[{r.index}] {json.dumps(r.name, ensure_ascii=False)}",
        f"applies_to = {list(r.applies_to)}",
        f"side = {r.side}",
        f"on = {r.on}",
        base,
    ]
    if r.of:
        parts.append(f"of = {list(r.of)}")
    for key, v in (("min", r.min), ("max", r.max)):
        if v is not None:
            parts.append(f"{key} = {v}")
    if r.intraday is not None:
        parts.append(f"intraday = {str(r.intraday).lower()}")
    parts.append(f"from {r.effective_from.isoformat()}")
    if r.effective_to is not None:
        parts.append(f"to {r.effective_to.isoformat()}")
    return "  ".join(parts)


@packs_app.command("show")
def show_cmd(
    ref: Annotated[str, typer.Argument(help="Installed pack name or folder.")],
    on: Annotated[
        str | None, typer.Option("--on", help="Only the charge rows in force on this date.")
    ] = None,
) -> None:
    """Show a pack's metadata, files, the config values it sets and its charge rows."""
    console = _console()
    try:
        day = date.fromisoformat(on) if on is not None else None
    except ValueError as e:
        console.print(
            f"[red]error: --on must be a date like 2025-04-01, got {escape(on or '')}[/red]"
        )
        raise typer.Exit(1) from e
    try:
        p = load_pack(ref)
        rows = ChargeSchedule(p.charges).in_force(day) if day is not None else p.charges
    except ConfigError as e:
        console.print(f"[red]error: {escape(str(e))}[/red]")
        raise typer.Exit(1) from e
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
    _out(console, "charges:" if day is None else f"charges in force on {day.isoformat()}:")
    for r in rows:
        _out(console, _charge_line(r))
    if not rows:
        _out(console, "(none)")


@packs_app.command("check")
def check_cmd(
    refs: Annotated[list[str] | None, typer.Argument(help="Packs; default: all installed.")] = None,
) -> None:
    """Check packs for the keys, types and files a pack needs."""
    console = _console()
    bad = False
    targets: list[tuple[str, Path | ConfigError]] = []
    try:
        targets = [(r, find_pack(r)) for r in refs] if refs else installed_pack_results()
    except ConfigError as e:
        console.print(f"[red]error: {escape(str(e))}[/red]")
        raise typer.Exit(1) from e
    if not targets:
        _out(console, "no packs installed")
    for name, root in targets:
        if isinstance(root, ConfigError):
            bad = True
            _out(console, f"{name}: {root}")
            continue
        for problem in check_pack(root):
            bad = True
            _out(console, f"{name}: {problem}")
    if bad:
        raise typer.Exit(1)
    _out(console, "ok")
