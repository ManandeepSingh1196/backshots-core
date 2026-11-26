"""On-disk catalog: validated Parquet datasets, a manifest and an instruments snapshot."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final, cast, get_args

import numpy as np
import polars as pl

from bt.core.clock import ensure_utc
from bt.core.errors import ConfigError, DataError, DataValidationError, InvariantError
from bt.core.types import Instrument, InstrumentKind
from bt.data.validate import (
    FUNDING_SCHEMA,
    KLINE_SCHEMA,
    METRICS_SCHEMA,
    Market,
    Timeframe,
    ValidationReport,
    check_symbol,
    validate_funding,
    validate_klines,
    validate_metrics,
)

_MANIFEST_VERSION: Final = 1
_INSTRUMENTS_VERSION: Final = 1
_FILE_MODE: Final = 0o644
SOURCE_PATTERN: Final = r"^[a-z0-9][a-z0-9_-]{0,31}$"
_RESERVED_SOURCES: Final = frozenset({"cache"})


@dataclass(frozen=True, slots=True)
class ManifestEntry:
    """Manifest record for one stored Parquet file.

    Invariants: `path` is posix and relative to the data root; datetimes are UTC;
    `sha256` is the hex digest of the Parquet bytes exactly as stored;
    `notes` holds optional provenance facts (e.g. `quote_volume: derived`).
    """

    path: str
    sources: tuple[str, ...]
    checksums: Mapping[str, str]
    rows: int
    first_ts: datetime
    last_ts: datetime
    ingested_at: datetime
    sha256: str
    notes: Mapping[str, str] = field(default_factory=lambda: dict[str, str]())


class _UnknownVersionError(Exception):
    """Internal: manifest version is not supported."""


def _check_market(market: str) -> None:
    if market not in get_args(Market):
        raise DataError(f"invalid market {market!r}: expected one of {get_args(Market)}")


def _check_timeframe(timeframe: str) -> None:
    if timeframe not in get_args(Timeframe):
        raise DataError(f"invalid timeframe {timeframe!r}: expected one of {get_args(Timeframe)}")


def _atomic_write(path: Path, write: Callable[[Path], None]) -> None:
    """Run `write(tmp)` on a temp file beside `path`, then os.replace it into place.

    On any exception the temp file is removed and `path` is left as it was.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        write(tmp)
        os.chmod(tmp, _FILE_MODE)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write(path, lambda tmp: _write_text(tmp, text))


def _check_source(source: str) -> str:
    if re.fullmatch(SOURCE_PATTERN, source) is None or source in _RESERVED_SOURCES:
        raise DataError(
            f"invalid source {source!r}: must match {SOURCE_PATTERN} and not be 'cache'"
        )
    return source


def _entry_to_json(entry: ManifestEntry) -> dict[str, object]:
    out: dict[str, object] = {
        "path": entry.path,
        "sources": list(entry.sources),
        "checksums": dict(sorted(entry.checksums.items())),
        "rows": entry.rows,
        "first_ts": entry.first_ts.isoformat(),
        "last_ts": entry.last_ts.isoformat(),
        "ingested_at": entry.ingested_at.isoformat(),
        "sha256": entry.sha256,
    }
    if entry.notes:
        out["notes"] = dict(sorted(entry.notes.items()))
    return out


def _str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {value!r}")
    return value


def _dt(value: object, name: str) -> datetime:
    return ensure_utc(datetime.fromisoformat(_str(value, name)), name)


def _obj(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be an object, got {type(value).__name__}")
    items = cast(dict[object, object], value)
    return {_str(k, f"{name} key"): v for k, v in items.items()}


def _list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list, got {type(value).__name__}")
    return list(cast(list[object], value))


def _entry_from_json(raw: object) -> ManifestEntry:
    d = _obj(raw, "manifest entry")
    rows = d["rows"]
    if not isinstance(rows, int) or isinstance(rows, bool):
        raise TypeError(f"rows must be an int, got {rows!r}")
    return ManifestEntry(
        path=_str(d["path"], "path"),
        sources=tuple(_str(x, "sources[]") for x in _list(d["sources"], "sources")),
        checksums={
            k: _str(v, "checksums value") for k, v in _obj(d["checksums"], "checksums").items()
        },
        rows=rows,
        first_ts=_dt(d["first_ts"], "first_ts"),
        last_ts=_dt(d["last_ts"], "last_ts"),
        ingested_at=_dt(d["ingested_at"], "ingested_at"),
        sha256=_str(d["sha256"], "sha256"),
        notes={k: _str(v, "notes value") for k, v in _obj(d.get("notes", {}), "notes").items()},
    )


def _instrument_to_json(inst: Instrument) -> dict[str, object]:
    out: dict[str, object] = {f.name: getattr(inst, f.name) for f in fields(Instrument)}
    out["kind"] = inst.kind.value
    return out


def _num(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a number, got {value!r}")
    return float(value)


def _instrument_from_json(raw: object) -> Instrument:
    d = _obj(raw, "instrument")
    return Instrument(
        symbol=_str(d["symbol"], "symbol"),
        venue_symbol=_str(d["venue_symbol"], "venue_symbol"),
        kind=InstrumentKind(_str(d["kind"], "kind")),
        base=_str(d["base"], "base"),
        quote=_str(d["quote"], "quote"),
        min_qty=_num(d["min_qty"], "min_qty"),
        qty_step=_num(d["qty_step"], "qty_step"),
        min_notional=_num(d["min_notional"], "min_notional"),
        price_tick=_num(d["price_tick"], "price_tick"),
        maker_fee=_num(d["maker_fee"], "maker_fee"),
        taker_fee=_num(d["taker_fee"], "taker_fee"),
        max_leverage=_num(d["max_leverage"], "max_leverage"),
        maint_margin_rate=_num(d["maint_margin_rate"], "maint_margin_rate"),
    )


def _schema_matches(df: pl.DataFrame, expected: Mapping[str, pl.DataType]) -> bool:
    return list(df.schema.items()) == list(expected.items())


def _read_parquet(path: Path, expected: Mapping[str, pl.DataType]) -> pl.DataFrame:
    if not path.is_file():
        raise DataError(f"dataset not found: {path}")
    try:
        df = pl.read_parquet(path)
    except (pl.exceptions.PolarsError, OSError) as e:
        raise DataError(f"cannot read {path}: {e}") from e
    if not _schema_matches(df, expected):
        raise DataError(f"schema of {path} does not match the expected schema: {dict(df.schema)}")
    return df


_EPOCH_US: Final = datetime(1970, 1, 1, tzinfo=UTC)


def _to_us(t: datetime, name: str) -> int:
    return (ensure_utc(t, name) - _EPOCH_US) // timedelta(microseconds=1)


def _read_parquet_window(
    path: Path,
    expected: Mapping[str, pl.DataType],
    start: datetime | None,
    end: datetime | None,
    warmup: int,
) -> pl.DataFrame:
    """Rows [lo - warmup, hi) where lo and hi are the first rows at or after start and end."""
    if not path.is_file():
        raise DataError(f"dataset not found: {path}")
    lo_us = None if start is None else _to_us(start, "start")
    hi_us = None if end is None else _to_us(end, "end")
    try:
        ts = pl.read_parquet(path, columns=["ts"])["ts"]
        if ts.dtype != KLINE_SCHEMA["ts"]:
            raise DataError(f"schema of {path} does not match the expected schema")
        us = ts.dt.epoch("us").to_numpy()  # sorted: write_klines validated the order
        lo = 0 if lo_us is None else int(np.searchsorted(us, lo_us, "left"))
        hi = len(us) if hi_us is None else int(np.searchsorted(us, hi_us, "left"))
        first = max(0, lo - warmup)
        df = pl.scan_parquet(path).slice(first, max(0, hi - first)).collect()
    except (pl.exceptions.PolarsError, OSError) as e:
        raise DataError(f"cannot read {path}: {e}") from e
    if not _schema_matches(df, expected):
        raise DataError(f"schema of {path} does not match the expected schema: {dict(df.schema)}")
    return df


class Catalog:
    """Owns one data root and the directory layout beneath it.

    Invariants: every data path is built from a validated market, timeframe and
    venue symbol, so no path escapes the root; nothing here reads the system clock.
    """

    def __init__(self, root: Path, source: str = "binance") -> None:
        self._root = root
        self._source = _check_source(source)

    @property
    def source(self) -> str:
        return self._source

    def sources(self) -> tuple[str, ...]:
        """Sorted distinct first path segments of the manifest keys."""
        return tuple(sorted({key.split("/", 1)[0] for key in self.manifest()}))

    @property
    def root(self) -> Path:
        return self._root

    def klines_path(self, market: Market, timeframe: Timeframe, symbol: str) -> Path:
        _check_market(market)
        _check_timeframe(timeframe)
        check_symbol(symbol)
        return self._root / self._source / market / "klines" / timeframe / f"{symbol}.parquet"

    def funding_path(self, symbol: str) -> Path:
        check_symbol(symbol)
        return self._root / self._source / "perp" / "funding" / f"{symbol}.parquet"

    def metrics_path(self, symbol: str) -> Path:
        check_symbol(symbol)
        return self._root / self._source / "perp" / "metrics" / f"{symbol}.parquet"

    def cache_dir(self) -> Path:
        return self._root / "cache"

    def manifest(self) -> Mapping[str, ManifestEntry]:
        path = self._manifest_path()
        if not path.exists():
            return {}
        try:
            raw: object = json.loads(path.read_text(encoding="utf-8"))
            top = _obj(raw, "manifest")
            version = top["version"]
            files = top["files"]
            if version != _MANIFEST_VERSION or isinstance(version, bool):
                raise _UnknownVersionError(f"unsupported manifest version {version!r}")
            entries = [_entry_from_json(v) for v in _obj(files, "files").values()]
        except _UnknownVersionError as e:
            raise DataError(f"{path}: {e}") from e
        except (KeyError, TypeError, ValueError, OSError) as e:
            raise DataError(f"cannot parse manifest {path}: {e!r}") from e
        return {e.path: e for e in entries}

    def date_range(
        self, market: Market, timeframe: Timeframe, symbols: Sequence[str]
    ) -> tuple[date, date] | None:
        """UTC dates of the first and last bar stored for `symbols`; None if none is stored."""
        manifest = self.manifest()
        entries = [
            e
            for s in symbols
            if (
                e := manifest.get(
                    self.klines_path(market, timeframe, s).relative_to(self._root).as_posix()
                )
            )
            is not None
        ]
        if not entries:
            return None
        return min(e.first_ts for e in entries).date(), max(e.last_ts for e in entries).date()

    def write_klines(
        self,
        market: Market,
        timeframe: Timeframe,
        symbol: str,
        df: pl.DataFrame,
        sources: Sequence[str],
        checksums: Mapping[str, str],
        ingested_at: datetime,
        notes: Mapping[str, str] | None = None,
    ) -> ManifestEntry:
        """Validate and store klines atomically, then update the manifest.

        The Parquet footer embeds the polars version (`created_by`), so `sha256` is
        stable within one install but may change across polars versions.
        """
        path = self.klines_path(market, timeframe, symbol)
        dataset = f"{market}/klines/{timeframe}/{symbol}"
        report = validate_klines(df, timeframe, dataset)
        return self._store(path, df, report, sources, checksums, ingested_at, notes)

    def read_klines(
        self,
        market: Market,
        timeframe: Timeframe,
        symbol: str,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        warmup_bars: int = 0,
    ) -> pl.DataFrame:
        """All rows, or with a window the `warmup_bars` rows before `start` plus [start, end).

        Without start and end nothing changes. With a window only the ts column is read in
        full; the rest of the file is read for the kept row range alone. start and end must be
        timezone-aware; None leaves that side open (warmup_bars is then moot without a start).
        """
        path = self.klines_path(market, timeframe, symbol)
        if start is None and end is None:
            return _read_parquet(path, KLINE_SCHEMA)
        if isinstance(warmup_bars, bool) or not isinstance(warmup_bars, int):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise DataError(f"warmup_bars must be an int, got {type(warmup_bars).__name__}")
        if warmup_bars < 0:
            raise DataError(f"warmup_bars must be >= 0, got {warmup_bars}")
        return _read_parquet_window(path, KLINE_SCHEMA, start, end, warmup_bars)

    def write_funding(
        self,
        symbol: str,
        df: pl.DataFrame,
        sources: Sequence[str],
        checksums: Mapping[str, str],
        ingested_at: datetime,
    ) -> ManifestEntry:
        path = self.funding_path(symbol)
        report = validate_funding(df, f"perp/funding/{symbol}")
        return self._store(path, df, report, sources, checksums, ingested_at)

    def read_funding(self, symbol: str) -> pl.DataFrame:
        return _read_parquet(self.funding_path(symbol), FUNDING_SCHEMA)

    def write_metrics(self, symbol: str, df: pl.DataFrame, entry: ManifestEntry) -> None:
        """Validate and store open-interest samples; `entry` carries sources, checksums and
        the ingest time (its path, rows and bounds are recomputed from the data)."""
        path = self.metrics_path(symbol)
        report = validate_metrics(df, f"perp/metrics/{symbol}")
        self._store(
            path, df, report, entry.sources, entry.checksums, entry.ingested_at, entry.notes
        )

    def read_metrics(self, symbol: str) -> pl.DataFrame:
        return _read_parquet(self.metrics_path(symbol), METRICS_SCHEMA)

    def write_instruments(self, instruments: Sequence[Instrument], fetched_at: datetime) -> None:
        fetched = ensure_utc(fetched_at, "fetched_at")
        doc = {
            "version": _INSTRUMENTS_VERSION,
            "fetched_at": fetched.isoformat(),
            "instruments": [
                _instrument_to_json(i) for i in sorted(instruments, key=lambda i: i.symbol)
            ],
        }
        _atomic_write_text(
            self._instruments_path(), json.dumps(doc, indent=2, sort_keys=True) + "\n"
        )

    def read_instruments(self) -> tuple[list[Instrument], datetime]:
        path = self._instruments_path()
        if not path.is_file():
            raise DataError(f"instruments snapshot not found: {path}")
        try:
            top = _obj(json.loads(path.read_text(encoding="utf-8")), "instruments file")
            version = top["version"]
            if isinstance(version, bool) or version != _INSTRUMENTS_VERSION:
                raise _UnknownVersionError(f"unsupported instruments version {version!r}")
            fetched = _dt(top["fetched_at"], "fetched_at")
            items = [_instrument_from_json(x) for x in _list(top["instruments"], "instruments")]
        except _UnknownVersionError as e:
            raise DataError(f"{path}: {e}") from e
        except (KeyError, TypeError, ValueError, OSError, InvariantError) as e:
            raise DataError(f"cannot parse instruments file {path}: {e!r}") from e
        return items, fetched

    def _instruments_path(self) -> Path:
        return self._root / "instruments.json"

    def _manifest_path(self) -> Path:
        return self._root / "manifest.json"

    def _store(
        self,
        path: Path,
        df: pl.DataFrame,
        report: ValidationReport,
        sources: Sequence[str],
        checksums: Mapping[str, str],
        ingested_at: datetime,
        notes: Mapping[str, str] | None = None,
    ) -> ManifestEntry:
        """Validate, then replace the data file, then replace the manifest.

        The two replaces are separate steps: if the manifest write fails (e.g. disk
        full) after the data replace, file and manifest disagree until the next
        successful write; the manifest's sha256 lets a later check detect that.
        """
        ingested = ensure_utc(ingested_at, "ingested_at")
        if not report.ok:
            raise DataValidationError(
                f"{report.dataset} failed validation: " + "; ".join(report.errors)
            )
        assert report.first_ts is not None
        assert report.last_ts is not None
        # Load the manifest first: a corrupt one must fail before the data file changes.
        existing = self.manifest()
        digest: list[str] = []

        def write(tmp: Path) -> None:
            df.write_parquet(tmp, compression="zstd", statistics=True)
            digest.append(hashlib.sha256(tmp.read_bytes()).hexdigest())

        _atomic_write(path, write)
        entry = ManifestEntry(
            path=path.relative_to(self._root).as_posix(),
            sources=tuple(sources),
            checksums=dict(sorted(checksums.items())),
            rows=report.rows,
            first_ts=report.first_ts,
            last_ts=report.last_ts,
            ingested_at=ingested,
            sha256=digest[-1],
            notes=dict(sorted((notes or {}).items())),
        )
        files = {p: _entry_to_json(e) for p, e in existing.items()}
        files[entry.path] = _entry_to_json(entry)
        doc = {"version": _MANIFEST_VERSION, "files": files}
        _atomic_write_text(self._manifest_path(), json.dumps(doc, indent=2, sort_keys=True) + "\n")
        return entry


def resolve_source(root: Path, source: str | None) -> str:
    """The source to read: `source` when given and present, else the catalog's only source.

    Raises DataError for an unknown source or an empty catalog, ConfigError when `source` is
    None and the catalog holds several.
    """
    present = list(Catalog(root).sources())
    if source is not None:
        if source not in present:
            raise DataError(f"unknown data source {source!r}; catalog has {present}")
        return source
    if not present:
        raise DataError(f"no data in catalog {root}")
    if len(present) > 1:
        raise ConfigError(f"catalog has several sources {present}; set data.source to choose one")
    return present[0]
