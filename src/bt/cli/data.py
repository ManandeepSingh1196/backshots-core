"""`bt data`: fetch, check and instruments commands. Side effects live in the private factories."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated, cast, get_args
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from bt.core.errors import DataError
from bt.data.catalog import Catalog
from bt.data.fetch_ccxt import CcxtExchange, make_exchange
from bt.data.importer import FundingColumns, KlineColumns, TsUnit, import_funding, import_klines
from bt.data.ingest import (
    DEFAULT_START,
    DEFAULT_SYMBOLS,
    IngestResult,
    check_catalog,
    ingest_funding,
    ingest_instruments,
    ingest_klines,
    ingest_metrics,
)
from bt.data.instruments_file import load_instruments_file, merge_instruments
from bt.data.validate import Market, Timeframe, ValidationReport, check_symbol

data_app = typer.Typer(no_args_is_help=True)

_EXIT_FAILED = 1
_EXIT_USAGE = 2
_MAX_DETAIL = 50
_WIDE = 140
_DEFAULT_SYMBOLS_ARG = ",".join(DEFAULT_SYMBOLS)

_SymbolsOpt = Annotated[
    str, typer.Option("--symbols", help="Comma-separated symbols, e.g. BTCUSDT,ETHUSDT.")
]
_MarketsOpt = Annotated[str, typer.Option("--markets", help="Comma-separated: spot,perp.")]
_DataDirOpt = Annotated[Path, typer.Option("--data-dir", help="Data root directory.")]


def _make_client() -> httpx.Client:
    return httpx.Client(timeout=30.0, follow_redirects=True)


def _make_exchange() -> CcxtExchange:
    return make_exchange()


def _now() -> datetime:
    return datetime.now(UTC)


def _console() -> Console:
    """Plain rich console; wide when not a terminal so dataset names are never wrapped."""
    console = Console(highlight=False)
    if not console.is_terminal:
        console = Console(highlight=False, width=_WIDE)
    return console


@dataclass(frozen=True, slots=True)
class _Row:
    """One dataset's outcome for display: its report and any missing archive URLs."""

    report: ValidationReport
    missing: tuple[str, ...] = ()


def _usage_error(console: Console, message: str) -> typer.Exit:
    console.print(f"[red]error:[/red] {escape(message)}")
    return typer.Exit(_EXIT_USAGE)


def _split(raw: str) -> list[str]:
    return list(dict.fromkeys(p.strip() for p in raw.split(",") if p.strip()))


def _parse_symbols(console: Console, raw: str) -> list[str]:
    symbols = list(dict.fromkeys(s.upper() for s in _split(raw)))
    if not symbols:
        raise _usage_error(console, "no symbols given")
    try:
        for symbol in symbols:
            check_symbol(symbol)
    except DataError as e:
        raise _usage_error(console, str(e)) from e
    return symbols


def _parse_choices(console: Console, raw: str, allowed: tuple[str, ...], what: str) -> list[str]:
    values = _split(raw)
    if not values:
        raise _usage_error(console, f"no {what}s given")
    for v in values:
        if v not in allowed:
            raise _usage_error(console, f"invalid {what} {v!r}: expected one of {allowed}")
    return values


def _parse_markets(console: Console, raw: str) -> list[Market]:
    return cast(list[Market], _parse_choices(console, raw, get_args(Market), "market"))


def _parse_timeframes(console: Console, raw: str) -> list[Timeframe]:
    return cast(list[Timeframe], _parse_choices(console, raw, get_args(Timeframe), "timeframe"))


def _parse_date(console: Console, raw: str, what: str) -> date:
    try:
        return date.fromisoformat(raw)
    except ValueError as e:
        raise _usage_error(console, f"invalid {what} date {raw!r}: expected YYYY-MM-DD") from e


def _ts(value: datetime | None) -> str:
    return "-" if value is None else f"{value:%Y-%m-%d %H:%M}"


def _status(report: ValidationReport) -> str:
    return "[green]ok[/green]" if report.ok else "[red]FAILED[/red]"


def _progress_line(console: Console, row: _Row) -> None:
    r = row.report
    console.print(
        f"{escape(r.dataset)}  rows={r.rows}  first={_ts(r.first_ts)}  last={_ts(r.last_ts)}  "
        f"gaps={len(r.gaps)}  flags={len(r.flags)}  {_status(r)}"
    )


def _summary_table(rows: Sequence[_Row]) -> Table:
    table = Table(title="Datasets")
    table.add_column("dataset", no_wrap=True)
    for name in ("rows", "first", "last", "gaps", "flags"):
        table.add_column(name, justify="right", no_wrap=True)
    table.add_column("status")
    for row in rows:
        r = row.report
        table.add_row(
            escape(r.dataset),
            str(r.rows),
            _ts(r.first_ts),
            _ts(r.last_ts),
            str(len(r.gaps)),
            str(len(r.flags)),
            _status(r),
        )
    return table


def _print_details(console: Console, rows: Sequence[_Row]) -> None:
    def more(shown: int, total: int) -> None:
        if total > shown:
            console.print(f"  ... and {total - shown} more")

    for row in rows:
        r = row.report
        if not (r.errors or r.gaps or r.flags or row.missing):
            continue
        console.print(f"[bold]{escape(r.dataset)}[/bold]")
        for error in r.errors:
            console.print(f"  [red]error: {escape(error)}[/red]")
        for gap in r.gaps[:_MAX_DETAIL]:
            console.print(
                f"  gap: after {_ts(gap.after_ts)} -> before {_ts(gap.before_ts)}, "
                f"missing {gap.missing}"
            )
        more(_MAX_DETAIL, len(r.gaps))
        for flag in r.flags[:_MAX_DETAIL]:
            console.print(f"  flag: {_ts(flag.ts)} {escape(flag.reason)}")
        more(_MAX_DETAIL, len(r.flags))
        for url in row.missing[:_MAX_DETAIL]:
            console.print(f"  [yellow]missing archive: {escape(url)}[/yellow]")
        more(_MAX_DETAIL, len(row.missing))


def _report(console: Console, rows: Sequence[_Row]) -> None:
    console.print(_summary_table(rows))
    _print_details(console, rows)


def _failed_row(dataset: str, error: DataError) -> _Row:
    return _Row(
        ValidationReport(dataset, 0, None, None, (f"{type(error).__name__}: {error}",), (), ())
    )


def _attempt(console: Console, dataset: str, run: Callable[[], IngestResult]) -> _Row:
    """Run one ingest; a DataError becomes a FAILED row so the next dataset still runs."""
    try:
        result = run()
        row = _Row(result.report, result.missing_archives)
    except DataError as e:
        row = _failed_row(dataset, e)
    _progress_line(console, row)
    return row


@data_app.command()
def fetch(
    symbols: _SymbolsOpt = _DEFAULT_SYMBOLS_ARG,
    markets: _MarketsOpt = "spot,perp",
    timeframes: Annotated[
        str, typer.Option("--timeframes", help="Comma-separated: 1d,4h,1h,30m,15m,5m,1m.")
    ] = "1d,4h",
    start: Annotated[
        str, typer.Option("--start", help="First day, YYYY-MM-DD.")
    ] = DEFAULT_START.isoformat(),
    end: Annotated[
        str | None, typer.Option("--end", help="Last day, YYYY-MM-DD (default today).")
    ] = None,
    no_funding: Annotated[bool, typer.Option("--no-funding", help="Skip funding rates.")] = False,
    open_interest: Annotated[
        bool,
        typer.Option("--open-interest", help="Also download open interest (perp, daily archives)."),
    ] = False,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", min=1, help="Parallel archive downloads (1 = sequential)."),
    ] = 8,
    data_dir: _DataDirOpt = Path("data"),
) -> None:
    """Download and validate candles and funding for the chosen symbols and timeframes."""
    console = _console()
    syms = _parse_symbols(console, symbols)
    mkts = _parse_markets(console, markets)
    tfs = _parse_timeframes(console, timeframes)
    start_d = _parse_date(console, start, "start")
    end_d = None if end is None else _parse_date(console, end, "end")
    now = _now()
    if start_d > (now.date() if end_d is None else end_d):
        raise _usage_error(console, f"start {start_d} is after end {end_d or now.date()}")
    if open_interest and "perp" not in mkts:
        raise _usage_error(console, "--open-interest needs --markets perp")

    catalog = Catalog(data_dir)
    rows: list[_Row] = []
    with _make_client() as client:
        exchange = _make_exchange()
        for market in mkts:
            for tf in tfs:
                for symbol in syms:
                    rows.append(
                        _attempt(
                            console,
                            f"{market}/klines/{tf}/{symbol}",
                            lambda m=market, t=tf, s=symbol: ingest_klines(
                                catalog,
                                client,
                                exchange,
                                m,
                                t,
                                s,
                                start_d,
                                end_d,
                                now,
                                concurrency=concurrency,
                            ),
                        )
                    )
        if "perp" in mkts and not no_funding:
            for symbol in syms:
                rows.append(
                    _attempt(
                        console,
                        f"perp/funding/{symbol}",
                        lambda s=symbol: ingest_funding(
                            catalog, client, exchange, s, start_d, end_d, now
                        ),
                    )
                )
        if open_interest:
            for symbol in syms:
                rows.append(
                    _attempt(
                        console,
                        f"perp/metrics/{symbol}",
                        lambda s=symbol: ingest_metrics(
                            catalog, client, s, start_d, end_d, now, concurrency=concurrency
                        ),
                    )
                )
    _report(console, rows)
    console.print(
        "[dim]The Binance symbols you fetch are today's listings, so results carry "
        "survivorship bias.[/dim]"
    )
    if not all(r.report.ok for r in rows):
        raise typer.Exit(_EXIT_FAILED)


def _parse_catalog(console: Console, data_dir: Path, source: str) -> Catalog:
    try:
        return Catalog(data_dir, source)
    except DataError as e:
        raise _usage_error(console, str(e)) from e


def _parse_ts_unit(console: Console, raw: str | None) -> TsUnit | None:
    if raw is None:
        return None
    if raw not in get_args(TsUnit):
        raise _usage_error(
            console, f"invalid --ts-unit {raw!r}: expected one of {get_args(TsUnit)}"
        )
    return cast(TsUnit, raw)


def _parse_tz(console: Console, raw: str | None) -> str | None:
    if raw is not None:
        try:
            ZoneInfo(raw)
        except (ZoneInfoNotFoundError, ValueError, OSError) as e:
            raise _usage_error(console, f"invalid --tz {raw!r}: expected an IANA name") from e
    return raw


def _parse_columns(console: Console, raw: str | None, allowed: tuple[str, ...]) -> dict[str, str]:
    """Parse `ts=time,open=o,...`; an unknown target key or malformed pair is a usage error."""
    out: dict[str, str] = {}
    for pair in _split(raw or ""):
        key, sep, value = pair.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not value:
            raise _usage_error(console, f"invalid --columns entry {pair!r}: expected target=name")
        if key not in allowed:
            raise _usage_error(console, f"unknown column target {key!r}: expected one of {allowed}")
        out[key] = value
    return out


def _import_outcome(console: Console, dataset: str, run: Callable[[], IngestResult]) -> None:
    row = _attempt(console, dataset, run)
    _print_details(console, [row])
    if not row.report.ok:
        raise typer.Exit(_EXIT_FAILED)


_PathArg = Annotated[Path, typer.Argument(help="CSV or Parquet file to import.")]
_SourceOpt = Annotated[str, typer.Option("--source", help="Source name to store the data under.")]
_TsUnitOpt = Annotated[
    str | None, typer.Option("--ts-unit", help="Unit of numeric timestamps: s, ms or us.")
]
_TzOpt = Annotated[
    str | None, typer.Option("--tz", help="IANA zone for naive timestamps, e.g. Europe/Berlin.")
]


@data_app.command("import")
def import_(
    path: _PathArg,
    symbol: Annotated[str, typer.Option("--symbol", help="Symbol, e.g. BTCUSDT.")],
    market: Annotated[str, typer.Option("--market", help="spot or perp.")],
    timeframe: Annotated[str, typer.Option("--timeframe", help="1d, 4h, 1h, 30m, 15m, 5m or 1m.")],
    source: _SourceOpt,
    columns: Annotated[
        str | None,
        typer.Option(
            "--columns", help="Mapping like ts=time,open=o,close=c. ts = bar OPEN time (UTC)."
        ),
    ] = None,
    ts_unit: _TsUnitOpt = None,
    tz: _TzOpt = None,
    data_dir: _DataDirOpt = Path("data"),
) -> None:
    """Import your own OHLCV file into the catalog under a source name."""
    console = _console()
    sym = _parse_symbols(console, symbol)
    if len(sym) != 1:
        raise _usage_error(console, "give exactly one --symbol")
    mkt = _parse_markets(console, market)
    tf = _parse_timeframes(console, timeframe)
    if len(mkt) != 1 or len(tf) != 1:
        raise _usage_error(console, "give exactly one --market and one --timeframe")
    catalog = _parse_catalog(console, data_dir, source)
    mapping = _parse_columns(console, columns, tuple(f.name for f in fields(KlineColumns)))
    unit, zone = _parse_ts_unit(console, ts_unit), _parse_tz(console, tz)
    cols = KlineColumns(**mapping)
    _import_outcome(
        console,
        f"{mkt[0]}/klines/{tf[0]}/{sym[0]}",
        lambda: import_klines(
            catalog, path, mkt[0], tf[0], sym[0], columns=cols, ts_unit=unit, tz=zone, now=_now()
        ),
    )


@data_app.command("import-funding")
def import_funding_(
    path: _PathArg,
    symbol: Annotated[str, typer.Option("--symbol", help="Perp symbol, e.g. BTCUSDT.")],
    source: _SourceOpt,
    columns: Annotated[
        str | None,
        typer.Option(
            "--columns", help="Mapping like ts=time,rate=r,mark_price=m. ts = event time."
        ),
    ] = None,
    ts_unit: _TsUnitOpt = None,
    tz: _TzOpt = None,
    data_dir: _DataDirOpt = Path("data"),
) -> None:
    """Import your own funding-rate file for a perp symbol."""
    console = _console()
    sym = _parse_symbols(console, symbol)
    if len(sym) != 1:
        raise _usage_error(console, "give exactly one --symbol")
    catalog = _parse_catalog(console, data_dir, source)
    mapping = _parse_columns(console, columns, tuple(f.name for f in fields(FundingColumns)))
    unit, zone = _parse_ts_unit(console, ts_unit), _parse_tz(console, tz)
    cols = FundingColumns(**mapping)
    _import_outcome(
        console,
        f"perp/funding/{sym[0]}",
        lambda: import_funding(
            catalog, path, sym[0], columns=cols, ts_unit=unit, tz=zone, now=_now()
        ),
    )


@data_app.command()
def check(
    source: Annotated[
        str | None, typer.Option("--source", help="Check only this source (default all).")
    ] = None,
    data_dir: _DataDirOpt = Path("data"),
) -> None:
    """Re-validate stored data against the manifest and list gaps."""
    console = _console()
    catalog = _parse_catalog(console, data_dir, "binance" if source is None else source)
    try:
        reports = check_catalog(catalog, source)
    except DataError as e:
        console.print(f"[red]error: {escape(str(e))}[/red]")
        raise typer.Exit(_EXIT_FAILED) from e
    if not reports:
        console.print("no datasets")
        return
    rows = [_Row(r) for r in reports]
    _report(console, rows)
    if not all(r.ok for r in reports):
        raise typer.Exit(_EXIT_FAILED)


@data_app.command()
def instruments(
    symbols: _SymbolsOpt = _DEFAULT_SYMBOLS_ARG,
    markets: _MarketsOpt = "spot,perp",
    data_dir: _DataDirOpt = Path("data"),
) -> None:
    """Refresh exchange rules (lot sizes, fees, leverage) into the catalog."""
    console = _console()
    syms = _parse_symbols(console, symbols)
    mkts = _parse_markets(console, markets)
    try:
        found = ingest_instruments(Catalog(data_dir), _make_exchange(), syms, mkts, _now())
    except DataError as e:
        console.print(f"[red]error: {escape(str(e))}[/red]")
        raise typer.Exit(_EXIT_FAILED) from e
    table = Table(title="Instruments")
    table.add_column("symbol", no_wrap=True)
    table.add_column("kind")
    for name in (
        "min_qty",
        "qty_step",
        "min_notional",
        "price_tick",
        "maker",
        "taker",
        "max_lev",
        "mmr",
    ):
        table.add_column(name, justify="right", no_wrap=True)
    for i in found:
        table.add_row(
            escape(i.symbol),
            i.kind.value,
            f"{i.min_qty:g}",
            f"{i.qty_step:g}",
            f"{i.min_notional:g}",
            f"{i.price_tick:g}",
            f"{i.maker_fee:g}",
            f"{i.taker_fee:g}",
            f"{i.max_leverage:g}",
            f"{i.maint_margin_rate:g}",
        )
    console.print(table)


@data_app.command("instruments-import")
def instruments_import(
    file: Annotated[Path, typer.Argument(help="TOML instruments file.")],
    replace: Annotated[
        bool, typer.Option("--replace", help="Write only the file's instruments.")
    ] = False,
    data_dir: _DataDirOpt = Path("data"),
) -> None:
    """Merge instruments described in a TOML file into the catalog snapshot."""
    console = _console()
    if not file.is_file():
        raise _usage_error(console, f"file not found: {file}")
    catalog = Catalog(data_dir)
    try:
        loaded = load_instruments_file(file)
        if replace:
            result = loaded
        else:
            try:
                existing = catalog.read_instruments()[0]
            except DataError:
                if (data_dir / "instruments.json").exists():
                    raise
                existing = []
            result = merge_instruments(existing, loaded)
        catalog.write_instruments(result, _now())
    except DataError as e:
        console.print(f"[red]error: {escape(str(e))}[/red]")
        raise typer.Exit(_EXIT_FAILED) from e
    console.print(f"imported {len(loaded)} instruments; snapshot now has {len(result)}")
