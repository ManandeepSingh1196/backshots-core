"""Binance bulk archive (data.binance.vision): file listing, checksummed download, CSV parsing.

Functions are pure or take an injected `httpx.Client`; nothing here builds its own client.
"""

from __future__ import annotations

import calendar
import contextlib
import csv
import hashlib
import io
import math
import os
import re
import tempfile
import zipfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final
from urllib.parse import urlparse
from zlib import error as zlib_error

import httpx
import polars as pl
from tenacity import (
    RetryError,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from bt.core.errors import ArchiveError, ChecksumMismatchError, DataError
from bt.data.validate import (
    FUNDING_SCHEMA,
    KLINE_SCHEMA,
    METRICS_SCHEMA,
    Market,
    Timeframe,
    check_symbol,
)

ARCHIVE_BASE: Final = "https://data.binance.vision"
MICROS_THRESHOLD: Final = 10**14  # raw ts >= this is microseconds, else milliseconds

_MAX_ATTEMPTS: Final = 3
_BACKOFF_SECONDS: float = 1.0  # exponential-backoff multiplier; tests patch this to 0
_CHECKSUM_LINE: Final = re.compile(r"([0-9a-fA-F]{64})\s+\*?(\S.*)")


@dataclass(frozen=True, slots=True)
class ArchiveFile:
    """One archive zip and its checksum file; `checksum_url == url + ".CHECKSUM"`."""

    url: str
    checksum_url: str
    period: str  # "2024-01" (monthly) or "2024-03-05" (daily)


def _file(url: str, period: str) -> ArchiveFile:
    return ArchiveFile(url=url, checksum_url=url + ".CHECKSUM", period=period)


def _root(market: Market) -> str:
    return "data/spot" if market == "spot" else "data/futures/um"


def _months(start: date, end: date) -> list[date]:
    """First days of every calendar month overlapping [start, end]."""
    out: list[date] = []
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        out.append(date(y, m, 1))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _kline_url(market: Market, symbol: str, tf: Timeframe, kind: str, stamp: str) -> str:
    return f"{ARCHIVE_BASE}/{_root(market)}/{kind}/klines/{symbol}/{tf}/{symbol}-{tf}-{stamp}.zip"


def _check_range(start: date, end: date, today: date) -> date:
    """Validate the range and return `end` clamped to `today`."""
    if start > end:
        raise ValueError(f"start {start} is after end {end}")
    return min(end, today)


def _complete_months(start: date, end: date, today: date) -> list[date]:
    """Months overlapping [start, end] that are strictly before today's month."""
    this_month = today.replace(day=1)
    if start > end:
        return []
    return [m for m in _months(start, end) if m < this_month]


def kline_archive_files(
    market: Market, timeframe: Timeframe, symbol: str, start: date, end: date, today: date
) -> list[ArchiveFile]:
    """Monthly files for complete months, then daily files for the current month so far."""
    check_symbol(symbol)
    end = _check_range(start, end, today)
    files = [
        _file(_kline_url(market, symbol, timeframe, "monthly", f"{m:%Y-%m}"), f"{m:%Y-%m}")
        for m in _complete_months(start, end, today)
    ]
    first = today.replace(day=1)
    if end >= first:
        day = max(start, first)
        last = min(end, today - timedelta(days=1))
        while day <= last:
            files.append(
                _file(
                    _kline_url(market, symbol, timeframe, "daily", f"{day:%Y-%m-%d}"),
                    f"{day:%Y-%m-%d}",
                )
            )
            day += timedelta(days=1)
    return files


def daily_kline_archive_files(
    market: Market, timeframe: Timeframe, symbol: str, month: date
) -> list[ArchiveFile]:
    """One daily file for every day of `month`'s calendar month (`month.day` is ignored)."""
    check_symbol(symbol)
    n = calendar.monthrange(month.year, month.month)[1]
    days = [date(month.year, month.month, d) for d in range(1, n + 1)]
    return [
        _file(_kline_url(market, symbol, timeframe, "daily", f"{d:%Y-%m-%d}"), f"{d:%Y-%m-%d}")
        for d in days
    ]


def funding_archive_files(symbol: str, start: date, end: date, today: date) -> list[ArchiveFile]:
    """Monthly funding files for complete months only (Binance has no daily funding archive)."""
    check_symbol(symbol)
    end = _check_range(start, end, today)
    return [
        _file(
            f"{ARCHIVE_BASE}/data/futures/um/monthly/fundingRate/{symbol}/"
            f"{symbol}-fundingRate-{m:%Y-%m}.zip",
            f"{m:%Y-%m}",
        )
        for m in _complete_months(start, end, today)
    ]


def metrics_archive_files(symbol: str, start: date, end: date, today: date) -> list[ArchiveFile]:
    """Daily open-interest files up to yesterday (Binance has no monthly metrics archive)."""
    check_symbol(symbol)
    end = _check_range(start, end, today)
    last = min(end, today - timedelta(days=1))
    files: list[ArchiveFile] = []
    day = start
    while day <= last:
        url = (
            f"{ARCHIVE_BASE}/data/futures/um/daily/metrics/{symbol}/"
            f"{symbol}-metrics-{day:%Y-%m-%d}.zip"
        )
        files.append(_file(url, f"{day:%Y-%m-%d}"))
        day += timedelta(days=1)
    return files


@dataclass(frozen=True, slots=True)
class ArchiveData:
    """A verified archive: `sha256` is the digest of the zip, `csv` its single member."""

    file: ArchiveFile
    sha256: str
    csv: bytes


class _RetryableError(Exception):
    """Internal marker for a failure worth retrying (transport error, 5xx, 429)."""


def _get(client: httpx.Client, url: str) -> httpx.Response:
    """GET once. Returns 200 or 404; raises _RetryableError or ArchiveError otherwise."""
    try:
        resp = client.get(url)
    except httpx.TransportError as exc:
        raise _RetryableError(f"{url}: {exc!r}") from exc
    code = resp.status_code
    if code in (200, 404):
        return resp
    if code >= 500 or code == 429:
        raise _RetryableError(f"{url}: HTTP {code}")
    raise ArchiveError(f"{url}: HTTP {code}")


def _get_with_retries(client: httpx.Client, url: str) -> httpx.Response:
    retrying = Retrying(
        stop=stop_after_attempt(_MAX_ATTEMPTS),
        wait=wait_exponential(multiplier=_BACKOFF_SECONDS),
        retry=retry_if_exception_type(_RetryableError),
        reraise=False,
    )
    try:
        return retrying(_get, client, url)
    except RetryError as err:
        cause = err.last_attempt.exception()
        raise ArchiveError(f"{url}: failed after {_MAX_ATTEMPTS} attempts: {cause}") from cause


def _parse_checksum(text: bytes, url: str) -> str:
    try:
        decoded = text.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise ArchiveError(f"{url}: checksum file is not UTF-8") from exc
    match = _CHECKSUM_LINE.fullmatch(decoded)
    if match is None:
        raise ArchiveError(f"{url}: malformed checksum file {decoded[:80]!r}")
    return match.group(1).lower()


def _extract_csv(zip_bytes: bytes, url: str) -> bytes:
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            names = [i.filename for i in zf.infolist() if i.filename.lower().endswith(".csv")]
            if len(names) != 1:
                raise ArchiveError(f"{url}: expected exactly one CSV member, found {len(names)}")
            return zf.read(names[0])
    except (zipfile.BadZipFile, zlib_error, EOFError, NotImplementedError) as exc:
        raise ArchiveError(f"{url}: corrupt zip: {exc}") from exc


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _cache_path(cache_dir: Path, url: str) -> Path:
    path = (cache_dir / urlparse(url).path.lstrip("/")).resolve()
    if not path.is_relative_to(cache_dir.resolve()):
        raise ArchiveError(f"{url}: path escapes the cache directory")
    return path


def _from_cache(file: ArchiveFile, zip_path: Path, sum_path: Path) -> ArchiveData | None:
    """Return the cached archive if both files exist and agree; otherwise clear them."""
    if not (zip_path.exists() and sum_path.exists()):
        zip_path.unlink(missing_ok=True)
        sum_path.unlink(missing_ok=True)
        return None
    zip_bytes = zip_path.read_bytes()
    actual = hashlib.sha256(zip_bytes).hexdigest()
    try:
        expected = _parse_checksum(sum_path.read_bytes(), file.checksum_url)
    except ArchiveError:
        expected = ""
    if actual != expected:
        zip_path.unlink()
        sum_path.unlink()
        return None
    try:
        csv = _extract_csv(zip_bytes, file.url)
    except ArchiveError:
        zip_path.unlink()
        sum_path.unlink()
        return None
    return ArchiveData(file=file, sha256=actual, csv=csv)


def download_archive(
    client: httpx.Client, file: ArchiveFile, cache_dir: Path
) -> ArchiveData | None:
    """Download `file` with SHA-256 verification and an on-disk cache.

    Returns None if Binance does not publish it (checksum 404). A verified cache hit makes
    no HTTP request; a cache entry that fails verification is deleted and re-downloaded.
    """
    zip_path = _cache_path(cache_dir, file.url)
    sum_path = _cache_path(cache_dir, file.checksum_url)
    cached = _from_cache(file, zip_path, sum_path)
    if cached is not None:
        return cached
    sum_resp = _get_with_retries(client, file.checksum_url)
    if sum_resp.status_code == 404:
        return None
    expected = _parse_checksum(sum_resp.content, file.checksum_url)
    zip_resp = _get_with_retries(client, file.url)
    if zip_resp.status_code == 404:
        raise ArchiveError(f"{file.url}: checksum published but zip is missing (404)")
    zip_bytes = zip_resp.content
    actual = hashlib.sha256(zip_bytes).hexdigest()
    if actual != expected:
        raise ChecksumMismatchError(f"{file.url}: expected sha256 {expected}, got {actual}")
    csv = _extract_csv(zip_bytes, file.url)
    _atomic_write(zip_path, zip_bytes)
    _atomic_write(sum_path, sum_resp.content)
    return ArchiveData(file=file, sha256=actual, csv=csv)


def prefetch_archives(
    client: httpx.Client, files: Sequence[ArchiveFile], cache_dir: Path, *, concurrency: int = 8
) -> None:
    """Fill the on-disk cache for `files` using up to `concurrency` threads.

    Results are unchanged: a failure here is swallowed and shows up again, in order, when the
    caller later runs `download_archive` over the same files (cache hits make no request).
    404s are not cached, so a missing file is requested again by that pass.
    `concurrency` 1 does nothing, since the sequential pass downloads anyway.
    """
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")
    if concurrency == 1 or len(files) < 2:
        return

    def one(file: ArchiveFile) -> None:
        with contextlib.suppress(DataError):  # incl. ArchiveError, ChecksumMismatchError
            download_archive(client, file, cache_dir)

    with ThreadPoolExecutor(max_workers=min(concurrency, len(files))) as pool:
        list(pool.map(one, files))


_KLINE_COLUMNS: Final = 12
_FUNDING_HEADER: Final = ("calc_time", "funding_interval_hours", "last_funding_rate")
_TS_DTYPE: Final = pl.Datetime("us", "UTC")


def _rows(raw: bytes) -> list[tuple[int, list[str]]]:
    """Non-blank CSV rows as (1-based line number, fields)."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ArchiveError("CSV is not valid UTF-8") from exc
    reader = csv.reader(io.StringIO(text))
    return [(reader.line_num, row) for row in reader if row]


def _to_us(raw_ts: int) -> int:
    """Microseconds since epoch: `raw_ts` is already µs if >= MICROS_THRESHOLD, else ms."""
    return raw_ts if raw_ts >= MICROS_THRESHOLD else raw_ts * 1000


def _num(field: str, line: int, name: str) -> float:
    try:
        value = float(field)
    except ValueError as exc:
        raise ArchiveError(f"line {line}: bad {name} {field!r}") from exc
    if not math.isfinite(value):
        raise ArchiveError(f"line {line}: non-finite {name} {field!r}")
    return value


def _integer(field: str, line: int, name: str) -> int:
    try:
        return int(field)
    except ValueError as exc:
        raise ArchiveError(f"line {line}: bad {name} {field!r}") from exc


def _ts_series(values: list[int]) -> pl.Series:
    return (
        pl.Series("ts", values, dtype=pl.Int64).cast(pl.Datetime("us")).dt.replace_time_zone("UTC")
    )


def parse_klines_csv(raw: bytes) -> pl.DataFrame:
    """Parse a Binance kline CSV (header optional) into KLINE_SCHEMA, sorted by ts.

    Duplicate timestamps are kept; validation reports them.
    """
    rows = _rows(raw)
    if rows and rows[0][1][0].strip() == "open_time":
        rows = rows[1:]
    ts: list[int] = []
    cols: dict[str, list[float]] = {
        k: [] for k in ("open", "high", "low", "close", "volume", "quote_volume")
    }
    trades: list[int] = []
    for line, f in rows:
        if len(f) != _KLINE_COLUMNS:
            raise ArchiveError(f"line {line}: expected {_KLINE_COLUMNS} columns, got {len(f)}")
        ts.append(_to_us(_integer(f[0].strip(), line, "open_time")))
        cols["open"].append(_num(f[1], line, "open"))
        cols["high"].append(_num(f[2], line, "high"))
        cols["low"].append(_num(f[3], line, "low"))
        cols["close"].append(_num(f[4], line, "close"))
        cols["volume"].append(_num(f[5], line, "volume"))
        cols["quote_volume"].append(_num(f[7], line, "quote_volume"))
        trades.append(_integer(f[8].strip(), line, "count"))
    df = pl.DataFrame(
        {"ts": _ts_series(ts), **cols, "trades": pl.Series("trades", trades, dtype=pl.Int64)}
    )
    return df.sort("ts", maintain_order=True).cast(pl.Schema(dict(KLINE_SCHEMA)))


def parse_funding_csv(raw: bytes) -> pl.DataFrame:
    """Parse a Binance fundingRate CSV (header optional) into FUNDING_SCHEMA, sorted by ts.

    `mark_price` is always null: the archive does not carry it.
    """
    rows = _rows(raw)
    t_idx, r_idx, width = 0, 2, len(_FUNDING_HEADER)
    if rows and rows[0][1][0].strip() == "calc_time":
        header = [h.strip() for h in rows[0][1]]
        missing = [h for h in ("calc_time", "last_funding_rate") if h not in header]
        if missing:
            raise ArchiveError(f"line {rows[0][0]}: funding header lacks {missing}")
        t_idx, r_idx, width = (
            header.index("calc_time"),
            header.index("last_funding_rate"),
            len(header),
        )
        rows = rows[1:]
    ts: list[int] = []
    rates: list[float] = []
    for line, f in rows:
        if len(f) != width:
            raise ArchiveError(f"line {line}: expected {width} columns, got {len(f)}")
        ts.append(_to_us(_integer(f[t_idx].strip(), line, "calc_time")))
        rates.append(_num(f[r_idx], line, "last_funding_rate"))
    df = pl.DataFrame(
        {
            "ts": _ts_series(ts),
            "rate": pl.Series("rate", rates, dtype=pl.Float64),
            "mark_price": pl.Series("mark_price", [None] * len(ts), dtype=pl.Float64),
        }
    )
    return df.sort("ts", maintain_order=True).cast(pl.Schema(dict(FUNDING_SCHEMA)))


_METRICS_REQUIRED: Final = ("create_time", "sum_open_interest", "sum_open_interest_value")


def _create_time_us(field: str, line: int) -> int:
    """Microseconds since epoch of a `create_time`: "YYYY-MM-DD HH:MM:SS" (UTC) or an epoch."""
    text = field.strip()
    if text.isdigit():
        return _to_us(int(text))
    try:
        parsed = datetime.strptime(text, "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
    except ValueError as exc:
        raise ArchiveError(f"line {line}: bad create_time {field!r}") from exc
    return int(parsed.timestamp()) * 1_000_000


def parse_metrics_csv(raw: bytes) -> pl.DataFrame:
    """Parse a Binance futures metrics CSV into METRICS_SCHEMA, sorted by ts.

    Reads create_time, sum_open_interest and sum_open_interest_value by header name; the other
    columns (long/short ratios) are ignored. Negative values are kept: validation rejects them.
    """
    rows = _rows(raw)
    if not rows or rows[0][1][0].strip() != "create_time":
        raise ArchiveError("metrics CSV has no header starting with create_time")
    header = [h.strip() for h in rows[0][1]]
    missing = [h for h in _METRICS_REQUIRED if h not in header]
    if missing:
        raise ArchiveError(f"line {rows[0][0]}: metrics header lacks {missing}")
    t_idx, oi_idx, ov_idx = (header.index(h) for h in _METRICS_REQUIRED)
    ts: list[int] = []
    oi: list[float] = []
    ov: list[float] = []
    for line, f in rows[1:]:
        if len(f) != len(header):
            raise ArchiveError(f"line {line}: expected {len(header)} columns, got {len(f)}")
        ts.append(_create_time_us(f[t_idx], line))
        oi.append(_num(f[oi_idx], line, "sum_open_interest"))
        ov.append(_num(f[ov_idx], line, "sum_open_interest_value"))
    df = pl.DataFrame(
        {
            "ts": _ts_series(ts),
            "open_interest": pl.Series("open_interest", oi, dtype=pl.Float64),
            "open_interest_value": pl.Series("open_interest_value", ov, dtype=pl.Float64),
        }
    )
    return df.sort("ts", maintain_order=True).cast(pl.Schema(dict(METRICS_SCHEMA)))
