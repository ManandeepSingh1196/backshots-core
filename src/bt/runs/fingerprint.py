"""Data fingerprint and window coverage: what data a run used and how complete it was."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray
from pydantic import JsonValue

from bt.core.clock import ensure_utc
from bt.core.errors import DataError, InvariantError
from bt.core.types import Instrument, InstrumentKind
from bt.data.catalog import Catalog, ManifestEntry
from bt.data.validate import FUNDING_INTERVAL, Market, Timeframe, validate_funding

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def canonical_json(value: JsonValue) -> str:
    """Deterministic compact JSON; NaN and infinities raise InvariantError."""
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        )
    except ValueError as exc:
        raise InvariantError(f"value is not canonical-JSON serialisable: {exc}") from exc


@dataclass(frozen=True, slots=True)
class FileFingerprint:
    """One verified catalog file. Invariants: `sha256` was re-computed from the file's bytes."""

    path: str
    sha256: str
    rows: int
    first_ts: datetime
    last_ts: datetime


@dataclass(frozen=True, slots=True)
class DataFingerprint:
    """The data a run used. Invariants: files sorted by path, instruments by symbol;
    `sha256` covers content and instrument rules only, never ingest provenance."""

    files: tuple[FileFingerprint, ...]
    instruments: tuple[Instrument, ...]
    sha256: str


@dataclass(frozen=True, slots=True)
class SymbolCoverage:
    """Bars of one symbol inside a window. Invariant: missing = window steps between its first and
    last bar that it has no bar at (before it lists and after it ends are not gaps)."""

    symbol: str
    bars: int
    missing: int
    first_ts: datetime | None
    last_ts: datetime | None


def _check_instruments(instruments: Sequence[Instrument]) -> tuple[Instrument, ...]:
    if not instruments:
        raise DataError("instruments must be non-empty")
    symbols = [i.symbol for i in instruments]
    if len(set(symbols)) != len(symbols):
        raise DataError(f"duplicate instrument symbols: {sorted(symbols)}")
    return tuple(sorted(instruments, key=lambda i: i.symbol))


def _instrument_payload(inst: Instrument) -> JsonValue:
    out: dict[str, JsonValue] = {}
    for f in fields(Instrument):
        v = getattr(inst, f.name)
        out[f.name] = inst.kind.value if f.name == "kind" else v
    return out


def _file_payload(f: FileFingerprint) -> JsonValue:
    return {
        "path": f.path,
        "sha256": f.sha256,
        "rows": f.rows,
        "first_ts": f.first_ts.isoformat(),
        "last_ts": f.last_ts.isoformat(),
    }


def _verified_file(
    catalog: Catalog, manifest: Mapping[str, ManifestEntry], path: Path
) -> FileFingerprint:
    key = path.relative_to(catalog.root).as_posix()
    entry = manifest.get(key)
    if entry is None:
        raise DataError(f"{key} not in manifest")
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise DataError(f"cannot read {key}: {exc}") from exc
    if digest != entry.sha256:
        raise DataError(f"{key} changed since ingest")
    return FileFingerprint(key, digest, entry.rows, entry.first_ts, entry.last_ts)


def data_fingerprint(
    catalog: Catalog,
    instruments: Sequence[Instrument],
    market: Market,
    timeframe: Timeframe,
) -> DataFingerprint:
    """Hash the klines file of every instrument, and the funding file of every perp (plus its
    open-interest metrics file when present), against the
    manifest and fingerprint the set. The kline path comes from each instrument's own kind, so a
    mixed run hashes its (market, symbol) pairs; `market` is kept for signature stability."""
    insts = _check_instruments(instruments)
    manifest = catalog.manifest()
    files: list[FileFingerprint] = []
    for inst in insts:
        paths = [catalog.klines_path(inst.kind.value, timeframe, inst.venue_symbol)]
        if inst.kind == InstrumentKind.PERP:
            paths.append(catalog.funding_path(inst.venue_symbol))
            metrics = catalog.metrics_path(inst.venue_symbol)
            if metrics.is_file():  # open interest is optional; hashed only when present
                paths.append(metrics)
        for path in paths:
            files.append(_verified_file(catalog, manifest, path))
    files.sort(key=lambda f: f.path)
    payload: JsonValue = {
        "files": [_file_payload(f) for f in files],
        "instruments": [_instrument_payload(i) for i in insts],
    }
    digest = hashlib.sha256(canonical_json(payload).encode()).hexdigest()
    return DataFingerprint(tuple(files), insts, digest)


def window_coverage(
    catalog: Catalog,
    instruments: Sequence[Instrument],
    market: Market,
    timeframe: Timeframe,
    start: datetime,
    end: datetime,
) -> tuple[SymbolCoverage, ...]:
    """Per-symbol bar counts inside [start, end); gaps count between its first and last bar.

    Each instrument's klines come from its own market (`market` is kept for signature stability)."""
    start = ensure_utc(start, "start")
    end = ensure_utc(end, "end")
    if start >= end:
        raise DataError(f"start {start.isoformat()} must be before end {end.isoformat()}")
    insts = _check_instruments(instruments)
    kept: dict[str, NDArray[np.int64]] = {}
    for inst in insts:
        df = catalog.read_klines(
            inst.kind.value, timeframe, inst.venue_symbol, start=start, end=end
        )
        kept[inst.symbol] = np.sort(_epoch_us(df["ts"]))
    steps = np.unique(np.concatenate(list(kept.values())))
    out: list[SymbolCoverage] = []
    for sym, us in sorted(kept.items()):
        n = int(us.shape[0])
        if n:
            u0, u1 = int(us[0]), int(us[-1])
            lo = int(np.searchsorted(steps, u0, side="left"))
            hi = int(np.searchsorted(steps, u1, side="right"))
            first = _EPOCH + timedelta(microseconds=u0)
            last = _EPOCH + timedelta(microseconds=u1)
            out.append(SymbolCoverage(sym, n, hi - lo - n, first, last))
        else:
            out.append(SymbolCoverage(sym, 0, 0, None, None))
    return tuple(out)


def _epoch_us(ts: pl.Series) -> NDArray[np.int64]:
    """UTC timestamps as int64 microseconds; a naive column raises TimezoneError like ensure_utc."""
    dtype = ts.dtype
    if not isinstance(dtype, pl.Datetime) or dtype.time_zone != "UTC" or ts.null_count():
        for t in ts.to_list():  # slow path: raises on the first null, naive or non-UTC value
            ensure_utc(t, "kline ts")
    return ts.dt.epoch("us").to_numpy().astype(np.int64)


def _funding_gap_count(df: pl.DataFrame, start: datetime, end: datetime) -> int:
    """Missing funding events of one symbol inside [start, end): inner gaps, head and tail."""
    ts = df["ts"].dt.truncate("1m")
    window = df.with_columns(ts.alias("ts")).filter((pl.col("ts") >= start) & (pl.col("ts") < end))
    if window.height == 0:
        return (end - start) // FUNDING_INTERVAL
    first = ensure_utc(window["ts"][0], "funding ts")
    last = ensure_utc(window["ts"][-1], "funding ts")
    report = validate_funding(window, "funding")
    if report.errors:
        raise DataError("funding data invalid: " + "; ".join(report.errors))
    inner = sum(g.missing for g in report.gaps)
    head = (first - start) // FUNDING_INTERVAL
    tail = max((end - last) // FUNDING_INTERVAL - 1, 0)
    return inner + head + tail


def funding_gaps(
    catalog: Catalog, instruments: Sequence[Instrument], start: datetime, end: datetime
) -> tuple[tuple[str, int], ...]:
    """(symbol, missing funding events) for each perp with at least one, sorted by symbol.

    Counts the gaps inside [start, end) plus a head and a tail estimate at 8h; spot gives ()."""
    start = ensure_utc(start, "start")
    end = ensure_utc(end, "end")
    if start >= end:
        raise DataError(f"start {start.isoformat()} must be before end {end.isoformat()}")
    out: list[tuple[str, int]] = []
    for inst in _check_instruments(instruments):
        if inst.kind != InstrumentKind.PERP:
            continue
        n = _funding_gap_count(catalog.read_funding(inst.venue_symbol), start, end)
        if n > 0:
            out.append((inst.symbol, n))
    return tuple(out)
