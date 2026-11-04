"""Bring-your-own data: import CSV/Parquet OHLCV and funding into the catalog.

`ts` is the bar OPEN time (UTC); a file stamped at bar close (e.g. 23:59:59.999) is off the
timeframe grid and is rejected. Data is never repaired: no sorting, deduplication, filling,
clipping or resampling. The converted frame goes to `validate_*` unchanged; any validation
error leaves nothing stored.
Nothing here reads the system clock: `now` is always an argument.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final, Literal, cast
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import polars as pl

from bt.core.clock import ensure_utc
from bt.core.errors import DataError
from bt.data.catalog import Catalog
from bt.data.ingest import IngestResult
from bt.data.validate import (
    FUNDING_SCHEMA,
    KLINE_SCHEMA,
    Market,
    Timeframe,
    check_symbol,
    validate_funding,
    validate_klines,
)

TsUnit = Literal["s", "ms", "us"]

_UNIT_US: Final[dict[str, int]] = {"s": 1_000_000, "ms": 1_000, "us": 1}
_EARLIEST: Final = datetime(2009, 1, 1, tzinfo=UTC)
_FUTURE_SLACK: Final = timedelta(days=365)
_EPOCH: Final = datetime(1970, 1, 1, tzinfo=UTC)
_US: Final = timedelta(microseconds=1)
_OFFSET_RE: Final = r"[T ]\d{2}:\d{2}.*(?:[Zz]|[+-]\d{2}(?::?\d{2})?)$"
_UTC_US: Final = pl.Datetime("us", "UTC")


@dataclass(frozen=True, slots=True)
class KlineColumns:
    """Target kline column -> name in the user's file.

    Invariants: `ts` is the bar OPEN time (UTC), never the close time.
    `quote_volume=None` means the column is derived as `volume * (high + low + close) / 3`;
    `trades=None` means null.
    """

    ts: str = "ts"
    open: str = "open"
    high: str = "high"
    low: str = "low"
    close: str = "close"
    volume: str = "volume"
    quote_volume: str | None = None
    trades: str | None = None


@dataclass(frozen=True, slots=True)
class FundingColumns:
    """Target funding column -> name in the user's file; `mark_price=None` means null."""

    ts: str = "ts"
    rate: str = "rate"
    mark_price: str | None = None


def _read(path: Path) -> tuple[pl.DataFrame, str]:
    """Read the file by extension; return the frame and the sha256 of its bytes."""
    suffix = path.suffix.lower()
    if suffix not in (".csv", ".parquet"):
        raise DataError(f"unsupported file type {path.suffix!r} for {path}: use .csv or .parquet")
    if not path.is_file():
        raise DataError(f"file not found: {path}")
    raw = path.read_bytes()
    try:
        if suffix == ".csv":
            df = pl.read_csv(path, has_header=True, infer_schema_length=None)
        else:
            df = pl.read_parquet(path)
    except (pl.exceptions.PolarsError, OSError, ValueError) as e:
        raise DataError(f"cannot read {path}: {e}") from e
    return df, hashlib.sha256(raw).hexdigest()


def _column(df: pl.DataFrame, name: str, target: str) -> pl.Series:
    if name not in df.columns:
        raise DataError(f"mapped column {name!r} (for {target}) is missing from the file")
    return df[name]


def _us_bounds(now: datetime) -> tuple[int, int]:
    return (_EARLIEST - _EPOCH) // _US, (now + _FUTURE_SLACK - _EPOCH) // _US


def _plausible_us(lo_v: int | None, hi_v: int | None, now: datetime, what: str) -> None:
    lo, hi = _us_bounds(now)
    if (lo_v is not None and lo_v < lo) or (hi_v is not None and hi_v > hi):
        raise DataError(
            f"{what}: timestamps outside [2009-01-01, now + 365 days]; is ts_unit/tz right?"
        )


def _numeric_ts(s: pl.Series, ts_unit: TsUnit | None, now: datetime) -> pl.Series:
    if ts_unit is None:
        raise DataError(f"numeric ts column {s.name!r} needs ts_unit (s, ms or us)")
    if ts_unit not in _UNIT_US:
        raise DataError(f"invalid ts_unit {ts_unit!r}: expected s, ms or us")
    factor = _UNIT_US[ts_unit]
    if s.dtype.is_float():
        if s.is_nan().any() or s.is_infinite().any():
            raise DataError(f"ts column {s.name!r} has non-finite values")
        if (s.drop_nulls() != s.drop_nulls().round(0)).any():
            raise DataError(f"ts column {s.name!r} has fractional epochs; use integer epochs")
    lo_raw, hi_raw = s.min(), s.max()
    if lo_raw is None or hi_raw is None:
        return pl.Series(s.name, [None] * s.len(), dtype=_UTC_US)
    lo_v, hi_v = int(cast(float, lo_raw)) * factor, int(cast(float, hi_raw)) * factor
    _plausible_us(lo_v, hi_v, now, f"ts column {s.name!r}")
    epoch_us = s.cast(pl.Int64) * factor
    return epoch_us.cast(pl.Datetime("us")).dt.replace_time_zone("UTC")


def _first_bad_local(naive: pl.Series, tz: str) -> str | None:
    zone = ZoneInfo(tz)
    for v in naive.drop_nulls().unique(maintain_order=True).to_list():
        d0, d1 = v.replace(tzinfo=zone, fold=0), v.replace(tzinfo=zone, fold=1)
        ambiguous = d0.utcoffset() != d1.utcoffset()
        nonexistent = d0.astimezone(UTC).astimezone(zone).replace(tzinfo=None) != v
        if ambiguous or nonexistent:
            return v.isoformat()
    return None


def _localize(naive: pl.Series, tz: str | None) -> pl.Series:
    if tz is None:
        raise DataError(f"ts column {naive.name!r} is timezone-naive: pass tz (IANA name)")
    try:
        ZoneInfo(tz)
    except (ZoneInfoNotFoundError, ValueError, OSError) as e:
        raise DataError(f"unknown timezone {tz!r}") from e
    try:
        return naive.dt.replace_time_zone(
            tz, ambiguous="raise", non_existent="raise"
        ).dt.convert_time_zone("UTC")
    except pl.exceptions.PolarsError as e:
        bad = _first_bad_local(naive, tz)
        raise DataError(
            f"ts column {naive.name!r}: ambiguous or nonexistent local time in {tz}: {bad}"
        ) from e


def _string_ts(s: pl.Series, tz: str | None) -> pl.Series:
    vals = s.drop_nulls()
    aware = vals.str.contains(_OFFSET_RE)
    if aware.any() and not aware.all():
        raise DataError(f"ts column {s.name!r} mixes timezone-aware and naive values")
    try:
        parsed = s.str.to_datetime(time_unit="us", strict=True)
    except pl.exceptions.PolarsError as e:
        raise DataError(f"ts column {s.name!r}: cannot parse ISO-8601 timestamps: {e}") from e
    if vals.len() and aware.all():
        if tz is not None:
            raise DataError(f"ts column {s.name!r} already carries UTC offsets; remove tz={tz!r}")
        return parsed.dt.convert_time_zone("UTC")
    return _localize(parsed, tz)


def _to_ts(s: pl.Series, ts_unit: TsUnit | None, tz: str | None, now: datetime) -> pl.Series:
    dtype = s.dtype
    if s.len() == 0:
        raise DataError(f"ts column {s.name!r}: no rows in the file")
    if dtype.is_numeric():
        out = _numeric_ts(s, ts_unit, now)
    elif dtype == pl.String:
        out = _string_ts(s, tz)
    elif isinstance(dtype, pl.Datetime):
        out = s.cast(pl.Datetime("us", dtype.time_zone))
        if dtype.time_zone and tz is not None:
            raise DataError(f"ts column {s.name!r} is timezone-aware; remove tz={tz!r}")
        out = out.dt.convert_time_zone("UTC") if dtype.time_zone else _localize(out, tz)
    elif dtype == pl.Date:
        out = _localize(s.cast(pl.Datetime("us")), tz)
    else:
        raise DataError(f"ts column {s.name!r} has unsupported type {dtype}")
    out = out.cast(_UTC_US).alias("ts")
    lo_t, hi_t = out.min(), out.max()
    if isinstance(lo_t, datetime) and isinstance(hi_t, datetime):
        _plausible_us((lo_t - _EPOCH) // _US, (hi_t - _EPOCH) // _US, now, f"ts column {s.name!r}")
    return out


def _cast(s: pl.Series, dtype: pl.DataType, target: str) -> pl.Series:
    if dtype == pl.Int64() and s.dtype.is_float():
        nn = s.drop_nulls()
        if (nn.is_nan() | nn.is_infinite() | (nn != nn.round(0))).any():
            raise DataError(f"column {target!r}: values are not whole numbers")
    try:
        return s.cast(dtype, strict=True).alias(target)
    except pl.exceptions.PolarsError as e:
        raise DataError(f"column {target!r} ({s.name!r}) cannot be cast to {dtype}: {e}") from e


def _kline_frame(
    df: pl.DataFrame, cols: KlineColumns, ts_unit: TsUnit | None, tz: str | None, now: datetime
) -> tuple[pl.DataFrame, bool]:
    """Convert the user's frame to KLINE_SCHEMA; also return whether quote_volume was derived."""
    out: dict[str, pl.Series] = {"ts": _to_ts(_column(df, cols.ts, "ts"), ts_unit, tz, now)}
    for name in ("open", "high", "low", "close", "volume"):
        out[name] = _cast(_column(df, getattr(cols, name), name), pl.Float64(), name)
    derived = cols.quote_volume is None
    if cols.quote_volume is None:
        qv = out["volume"] * (out["high"] + out["low"] + out["close"]) / 3.0
        out["quote_volume"] = qv.alias("quote_volume")
    else:
        qv = _cast(_column(df, cols.quote_volume, "quote_volume"), pl.Float64(), "quote_volume")
        if qv.null_count() or (~qv.drop_nulls().is_finite()).any():
            raise DataError(
                f"quote_volume column {cols.quote_volume!r} has null or non-finite values"
            )
        out["quote_volume"] = qv
    if cols.trades is None:
        out["trades"] = pl.Series("trades", [None] * df.height, dtype=pl.Int64)
    else:
        out["trades"] = _cast(_column(df, cols.trades, "trades"), pl.Int64(), "trades")
    return pl.DataFrame(out).select(list(KLINE_SCHEMA)), derived


def _funding_frame(
    df: pl.DataFrame, cols: FundingColumns, ts_unit: TsUnit | None, tz: str | None, now: datetime
) -> pl.DataFrame:
    out: dict[str, pl.Series] = {"ts": _to_ts(_column(df, cols.ts, "ts"), ts_unit, tz, now)}
    out["rate"] = _cast(_column(df, cols.rate, "rate"), pl.Float64(), "rate")
    if cols.mark_price is None:
        out["mark_price"] = pl.Series("mark_price", [None] * df.height, dtype=pl.Float64)
    else:
        out["mark_price"] = _cast(
            _column(df, cols.mark_price, "mark_price"), pl.Float64(), "mark_price"
        )
    return pl.DataFrame(out).select(list(FUNDING_SCHEMA))


def _provenance(path: Path, digest: str) -> tuple[list[str], dict[str, str]]:
    key = f"file:{path.resolve()}"
    return [key], {key: digest}


def import_klines(
    catalog: Catalog,
    path: Path,
    market: Market,
    timeframe: Timeframe,
    symbol: str,
    *,
    columns: KlineColumns = KlineColumns(),  # noqa: B008
    ts_unit: TsUnit | None = None,
    tz: str | None = None,
    now: datetime,
) -> IngestResult:
    """Import one klines file; store it only if `validate_klines` reports no errors."""
    now = ensure_utc(now, "now")
    check_symbol(symbol)
    catalog.klines_path(market, timeframe, symbol)  # validates market and timeframe
    dataset = f"{market}/klines/{timeframe}/{symbol}"
    raw, digest = _read(path)
    df, derived = _kline_frame(raw, columns, ts_unit, tz, now)
    report = validate_klines(df, timeframe, dataset)
    if not report.ok:
        return IngestResult(dataset, None, report, ())
    sources, checksums = _provenance(path, digest)
    notes = {"quote_volume": "derived"} if derived else None
    entry = catalog.write_klines(
        market, timeframe, symbol, df, sources, checksums, now, notes=notes
    )
    return IngestResult(dataset, entry, report, ())


def _spot_only(catalog: Catalog, symbol: str) -> bool:
    """True when the catalog holds spot klines for `symbol` in this source but no perp ones."""
    pattern = re.compile(
        rf"^{re.escape(catalog.source)}/(spot|perp)/klines/[^/]+/{symbol}\.parquet$"
    )
    markets = {m.group(1) for k in catalog.manifest() if (m := pattern.match(k))}
    return "spot" in markets and "perp" not in markets


def import_funding(
    catalog: Catalog,
    path: Path,
    symbol: str,
    *,
    columns: FundingColumns = FundingColumns(),  # noqa: B008
    ts_unit: TsUnit | None = None,
    tz: str | None = None,
    now: datetime,
) -> IngestResult:
    """Import one funding file for a perp symbol; store it only if `validate_funding` is clean."""
    now = ensure_utc(now, "now")
    check_symbol(symbol)
    if _spot_only(catalog, symbol):
        raise DataError(f"funding is only for perp symbols; {symbol} has only spot klines")
    dataset = f"perp/funding/{symbol}"
    raw, digest = _read(path)
    df = _funding_frame(raw, columns, ts_unit, tz, now)
    report = validate_funding(df, dataset)
    if not report.ok:
        return IngestResult(dataset, None, report, ())
    sources, checksums = _provenance(path, digest)
    entry = catalog.write_funding(symbol, df, sources, checksums, now)
    return IngestResult(dataset, entry, report, ())
