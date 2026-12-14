"""The backtest DataFeed: reads a validated catalog and never serves a step it has not delivered."""

from bisect import bisect_left
from collections.abc import Iterator, Sequence
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from typing import Protocol

import numpy as np
import polars as pl

from bt.core.calendar import AlwaysOpen, Calendar, daily_bar_day
from bt.core.clock import ensure_utc
from bt.core.errors import DataError, InvariantError, LookAheadError, TimezoneError
from bt.core.types import Bar, FundingEvent, Instrument, InstrumentKind, Step
from bt.data.catalog import Catalog
from bt.data.validate import METRICS_INTERVAL, TIMEFRAME_DELTA, Timeframe
from bt.strategy.context import HistoryView, OpenInterestView, ValidatedHistory

_BAR_COLS = ("open", "high", "low", "close", "volume", "quote_volume")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class DataFeed(Protocol):
    """Swappable data edge."""

    def instruments(self) -> Sequence[Instrument]: ...

    def steps(self) -> Iterator[Step]:
        """Backtest: whole window; live: latest closed step."""
        ...

    def history(self, symbol: str, end: datetime, n: int) -> HistoryView:
        """Read-only arrays, ts strictly increasing, no NaT, none after `end`."""
        ...

    def funding_history(self, symbol: str, end: datetime, n: int) -> Sequence[FundingEvent]: ...

    def trailing_funding(self) -> Sequence[FundingEvent]:
        """Events inside the last bar, (L, L + delta]; LookAheadError until steps() is consumed."""
        ...


class _OpenInterest:
    """An open_interest() result: read-only arrays, one row per bar, oldest first."""

    __slots__ = ("open_interest", "open_interest_value", "ts")

    def __init__(self, ts: np.ndarray, oi: np.ndarray, value: np.ndarray) -> None:
        self.ts = ts
        self.open_interest = oi
        self.open_interest_value = value
        for a in (ts, oi, value):
            a.flags.writeable = False


class _Samples:
    """One perp's open-interest samples as read-only numpy columns, with the sample period."""

    __slots__ = ("open_interest", "open_interest_value", "period", "ts")

    def __init__(self, df: pl.DataFrame, start: datetime, end: datetime) -> None:
        df = df.filter(pl.col("ts") <= end)
        self.ts = df["ts"].dt.epoch("us").to_numpy().astype("datetime64[us]")
        self.open_interest = df["open_interest"].to_numpy().astype(np.float64)
        self.open_interest_value = df["open_interest_value"].to_numpy().astype(np.float64)
        n = len(self.ts)
        if np.isnat(self.ts).any() or (
            n > 1 and not bool((np.diff(self.ts) > np.timedelta64(0, "us")).all())
        ):
            raise DataError("metrics ts must be strictly increasing and free of NaT")
        # The most common spacing of the samples at or before the window start (the warmup
        # data), so no later sample informs it; 5 minutes when there are fewer than two.
        period = np.timedelta64(int(METRICS_INTERVAL.total_seconds() * 1_000_000), "us")
        early = self.ts[self.ts <= np.datetime64(start.replace(tzinfo=None), "us")]
        if early.shape[0] > 1:
            spacings, counts = np.unique(np.diff(early), return_counts=True)
            period = spacings[int(np.argmax(counts))]
        self.period = period
        for a in (self.ts, self.open_interest, self.open_interest_value):
            a.flags.writeable = False


class _History(ValidatedHistory):
    """A history() result: read-only views of one slice of a series.

    The series arrays are read-only and validated once at construction (no NaT, strictly
    increasing ts, equal lengths), so the slices are too. Callers must treat them as
    read-only: flipping the flag on the base array would let feed storage change. Strategies
    never see these views; StepContext copies them first.
    """

    __slots__ = ()

    def __init__(self, s: "_Series", lo: int, hi: int) -> None:
        self.ts = s.ts[lo:hi]
        self.open = s.open[lo:hi]
        self.high = s.high[lo:hi]
        self.low = s.low[lo:hi]
        self.close = s.close[lo:hi]
        self.volume = s.volume[lo:hi]

    def __len__(self) -> int:
        return int(self.ts.shape[0])


class _Series:
    """One symbol's kept bars as read-only numpy columns (window plus warmup)."""

    __slots__ = ("close", "high", "low", "open", "quote_volume", "ts", "volume")

    def __init__(self, df: pl.DataFrame) -> None:
        self.ts = df["ts"].dt.epoch("us").to_numpy().astype("datetime64[us]")
        self.open = df["open"].to_numpy().astype(np.float64)
        self.high = df["high"].to_numpy().astype(np.float64)
        self.low = df["low"].to_numpy().astype(np.float64)
        self.close = df["close"].to_numpy().astype(np.float64)
        self.volume = df["volume"].to_numpy().astype(np.float64)
        self.quote_volume = df["quote_volume"].to_numpy().astype(np.float64)
        n = len(self.ts)
        if np.isnat(self.ts).any() or (
            n > 1 and not bool((np.diff(self.ts) > np.timedelta64(0, "us")).all())
        ):
            raise DataError("kline ts must be strictly increasing and free of NaT")
        cols = (self.open, self.high, self.low, self.close, self.volume, self.quote_volume)
        if not all(len(a) == n for a in cols):
            raise DataError("kline columns have unequal lengths")
        for a in (self.ts, *cols):
            a.flags.writeable = False


class ParquetFeed:
    """DataFeed over a catalog for one backtest window.

    Invariants: everything is loaded at construction; bars with ts >= end are never kept, and
    funding events are kept only up to end (those past the last step go to trailing_funding());
    steps() can be iterated once; history() and funding_history() raise LookAheadError unless
    `end` is strictly before both the next undelivered step and the last delivered step plus one
    bar (no limit once exhausted), and return read-only views of read-only feed storage (ts
    strictly increasing, no NaT); funding ts are floored to the minute; trailing_funding() raises
    LookAheadError until steps() has been fully consumed; the step sequence is deterministic.
    Every symbol has at least one bar in the window but need not have one at every step: a step
    holds only the symbols with a bar at its ts, and history() of a symbol before its first
    bar holds only its warmup rows (normally none). With a calendar other than AlwaysOpen, every
    kept bar (warmup included) must open inside a session part [open, close) of a trading day (it
    may run past the close only as the last bar of the part); a 1d bar's trading day is given by
    bt.core.calendar.daily_bar_day. Anything else is a DataError at construction.
    """

    def __init__(
        self,
        catalog: Catalog,
        instruments: Sequence[Instrument],
        timeframe: Timeframe,
        start: datetime,
        end: datetime,
        warmup_bars: int = 0,
        signals: Sequence[Instrument] = (),
        calendar: Calendar | None = None,
    ) -> None:
        start = ensure_utc(start, "start")
        end = ensure_utc(end, "end")
        if start >= end:
            raise DataError(f"start {start.isoformat()} must be before end {end.isoformat()}")
        if timeframe not in TIMEFRAME_DELTA:
            raise DataError(f"unsupported timeframe {timeframe!r}")
        if isinstance(warmup_bars, bool) or not isinstance(warmup_bars, int):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise DataError(f"warmup_bars must be an int, got {type(warmup_bars).__name__}")
        if warmup_bars < 0:
            raise DataError(f"warmup_bars must be >= 0, got {warmup_bars}")
        if not instruments:
            raise DataError("instruments must be non-empty")
        symbols = [i.symbol for i in instruments]
        if len(set(symbols)) != len(symbols):
            raise DataError(f"duplicate instrument symbols: {sorted(symbols)}")

        sig_symbols = [i.symbol for i in signals]
        if len(set(sig_symbols)) != len(sig_symbols) or set(sig_symbols) & set(symbols):
            raise DataError(f"duplicate signal symbols: {sorted(sig_symbols)}")
        if any(i.kind is not InstrumentKind.PERP for i in signals):
            raise DataError("signals must be perp instruments")
        self._instruments = tuple(sorted(instruments, key=lambda i: i.symbol))
        self._signals = tuple(sorted(signals, key=lambda i: i.symbol))
        self._series: dict[str, _Series] = {}
        self._funding: dict[str, tuple[FundingEvent, ...]] = {}
        self._funding_ts: dict[str, np.ndarray] = {}
        raw_funding: dict[str, tuple[FundingEvent, ...]] = {}
        n_warm: dict[str, int] = {}  # rows of the series before the window start
        for inst in self._instruments:
            df = catalog.read_klines(
                inst.kind.value,
                timeframe,
                inst.venue_symbol,
                start=start,
                end=end,
                warmup_bars=warmup_bars,
            )
            kept, n_warm[inst.symbol] = self._load_bars(inst, df, start, end, warmup_bars)
            self._check_sessions(inst, kept, timeframe, calendar)
            del df
            self._series[inst.symbol] = _Series(kept)
            del kept
            raw_funding[inst.symbol] = self._load_funding(catalog, inst, end)

        # Signals: loaded like traded symbols but kept out of window_bars, so they never make a
        # step, never reach `instruments()` and never carry funding into a Step.
        for inst in self._signals:
            df = catalog.read_klines(
                inst.kind.value,
                timeframe,
                inst.venue_symbol,
                start=start,
                end=end,
                warmup_bars=warmup_bars,
            )
            kept, _ = self._load_bars(inst, df, start, end, warmup_bars)
            self._check_sessions(inst, kept, timeframe, calendar)
            del df
            self._series[inst.symbol] = _Series(kept)
            del kept
            raw_funding[inst.symbol] = self._load_funding(catalog, inst, end)
        self._samples: dict[str, _Samples] = {}
        self._oi_missing: set[str] = set()
        self._perp_symbols = {
            i.symbol for i in (*self._instruments, *self._signals) if i.kind is InstrumentKind.PERP
        }
        for inst in (*self._instruments, *self._signals):
            if inst.kind is not InstrumentKind.PERP:
                continue
            if catalog.metrics_path(inst.venue_symbol).is_file():
                self._samples[inst.symbol] = _Samples(
                    catalog.read_metrics(inst.venue_symbol), start, end
                )

        # Step grid: the union of every traded symbol's window timestamps, as int64 microseconds.
        window_us = {sym: self._window_us(sym, k) for sym, k in n_warm.items()}
        for sym, us in window_us.items():
            if us.shape[0] == 0:
                raise DataError(f"{sym} has no bars in [{start.isoformat()}, {end.isoformat()})")
        grid = np.unique(np.concatenate(list(window_us.values())))
        step_ts = [_EPOCH + timedelta(microseconds=int(u)) for u in grid]
        self._last_bar = {
            sym: _EPOCH + timedelta(microseconds=int(us[-1])) for sym, us in window_us.items()
        }

        # Events after the last step but within one bar are trailing: they never reach
        # funding_history() (L = last step ts); later ones are dropped.
        last = step_ts[-1]
        horizon = last + TIMEFRAME_DELTA[timeframe]
        trailing: list[FundingEvent] = []
        for sym, events in raw_funding.items():
            kept = tuple(ev for ev in events if ev.ts <= last)
            if sym in window_us:  # a signal's funding is never settled
                trailing.extend(ev for ev in events if last < ev.ts <= horizon)
            self._funding[sym] = kept
            self._funding_ts[sym] = np.array(
                [ev.ts.replace(tzinfo=None) for ev in kept], dtype="datetime64[us]"
            )
        self._trailing = tuple(sorted(trailing, key=lambda e: (e.ts, e.symbol)))
        self._delta = TIMEFRAME_DELTA[timeframe]
        self._step_ts = step_ts
        self._chunks = self._funding_chunks(step_ts, window_us, start)
        self._bar_rows = self._row_index(grid, window_us, n_warm)
        self._next_ts: datetime | None = step_ts[0]  # None means +infinity (exhausted)
        self._last_delivered: datetime | None = None
        self._consumed = False
        self._started = False
        # One-entry memo: history() is called several times per step with the same `end`
        # object; the validated UTC value and its datetime64 form are reused, the look-ahead
        # limit is still checked on every call.
        self._memo_in: datetime | None = None
        self._memo_end: datetime | None = None
        self._memo_end64 = np.datetime64(0, "us")

    @staticmethod
    def _load_bars(
        inst: Instrument, df: pl.DataFrame, start: datetime, end: datetime, warmup: int
    ) -> tuple[pl.DataFrame, int]:
        """The kept rows (warmup plus window, none at or after end) and the warmup row count.

        Every kept row is checked as a Bar would be, here, so a bad row fails at construction;
        Bars themselves are built lazily, one step at a time, by _step_at."""
        ts_list = [ensure_utc(t, "kline ts") for t in df["ts"].to_list()]
        hi = bisect_left(ts_list, end)  # rows at or after end are dropped here
        lo = bisect_left(ts_list, start)
        first = max(0, lo - warmup)
        kept = df.slice(first, hi - first)
        cols = [kept[c].to_numpy().astype(np.float64) for c in _BAR_COLS]
        o, h, low, c, v, qv = cols
        with np.errstate(invalid="ignore"):
            ok = (
                np.isfinite(o) & np.isfinite(h) & np.isfinite(low) & np.isfinite(c)
                & np.isfinite(v) & np.isfinite(qv)
                & (low > 0) & (low <= np.minimum(o, c)) & (h >= np.maximum(o, c))
                & (v >= 0) & (qv >= 0)
            )  # fmt: skip
        bad = np.flatnonzero(~ok)
        if bad.shape[0]:
            k = int(bad[0])
            ts = ts_list[first + k]
            try:  # the Bar constructor words the error
                Bar(inst.symbol, ts, *(float(col[k]) for col in cols))
            except (InvariantError, TimezoneError) as exc:
                raise DataError(f"bad bar for {inst.symbol} at {ts.isoformat()}: {exc}") from exc
            # Unreachable while the mask above mirrors every rule of Bar.__post_init__; if Bar
            # gains or changes a rule, update the mask too.
            raise DataError(f"bad bar for {inst.symbol} at {ts.isoformat()}")
        return kept, lo - first

    @staticmethod
    def _check_sessions(
        inst: Instrument, kept: pl.DataFrame, timeframe: Timeframe, calendar: Calendar | None
    ) -> None:
        if calendar is None or isinstance(calendar, AlwaysOpen):
            return
        by_day: dict[date, list[tuple[datetime, datetime]]] = {}
        for ts in kept["ts"].to_list():
            ts = ensure_utc(ts, "kline ts")
            if timeframe == "1d":
                ok = calendar.is_trading_day(daily_bar_day(calendar, ts))
            else:
                day = ts.astimezone(calendar.tz).date()
                if day not in by_day:
                    by_day[day] = calendar.sessions(day)
                ok = any(o <= ts < c for o, c in by_day[day])
            if not ok:
                raise DataError(
                    f"{inst.symbol} bar at {ts.isoformat()} is outside the calendar's sessions"
                )

    @staticmethod
    def _load_funding(
        catalog: Catalog, inst: Instrument, end: datetime
    ) -> tuple[FundingEvent, ...]:
        if inst.kind is not InstrumentKind.PERP:
            return ()
        df = catalog.read_funding(inst.venue_symbol)
        events: list[FundingEvent] = []
        for ts, rate in zip(df["ts"].to_list(), df["rate"].to_list(), strict=True):
            ts = ensure_utc(ts, "funding ts").replace(second=0, microsecond=0)
            if ts > end:  # end itself is read: it may be the trailing event at L + delta
                continue
            try:
                events.append(FundingEvent(inst.symbol, ts, rate))
            except (InvariantError, TimezoneError) as exc:
                raise DataError(
                    f"bad funding event for {inst.symbol} at {ts.isoformat()}: {exc}"
                ) from exc
        events.sort(key=lambda e: e.ts)
        for a, b in pairwise(events):
            if a.ts == b.ts:
                raise DataError(
                    f"{inst.symbol}: two funding events floor to the same minute {a.ts.isoformat()}"
                )
        return tuple(events)

    def _window_us(self, symbol: str, n_warm: int) -> np.ndarray:
        """The symbol's window timestamps (rows after the warmup) as int64 microseconds."""
        return self._series[symbol].ts[n_warm:].astype("int64")

    def _funding_chunks(
        self, step_ts: list[datetime], window_us: dict[str, np.ndarray], start: datetime
    ) -> dict[int, tuple[FundingEvent, ...]]:
        """The funding events each step delivers, by step index; steps with none are absent."""
        all_events = sorted(
            (ev for sym, evs in self._funding.items() if sym in window_us for ev in evs),
            key=lambda e: (e.ts, e.symbol),
        )
        chunks: dict[int, tuple[FundingEvent, ...]] = {}
        cursor = 0
        prev: datetime | None = None
        for i, ts in enumerate(step_ts):
            chunk: list[FundingEvent] = []
            while cursor < len(all_events) and all_events[cursor].ts <= ts:
                ev = all_events[cursor]
                cursor += 1
                if (ev.ts > prev) if prev is not None else (ev.ts >= start):
                    chunk.append(ev)
            if chunk:
                chunks[i] = tuple(chunk)
            prev = ts
        return chunks

    def _row_index(
        self, grid: np.ndarray, window_us: dict[str, np.ndarray], n_warm: dict[str, int]
    ) -> list[tuple[str, np.ndarray]]:
        """Per traded symbol (sorted): the series row of its bar at each grid step, -1 if none."""
        out: list[tuple[str, np.ndarray]] = []
        for sym in sorted(window_us):
            us = window_us[sym]
            pos = np.searchsorted(us, grid)
            safe = np.minimum(pos, us.shape[0] - 1)
            hit = (pos < us.shape[0]) & (us[safe] == grid)
            out.append((sym, np.where(hit, safe + n_warm[sym], -1).astype(np.int32)))
        return out

    def _step_at(self, i: int, ts: datetime) -> Step:
        """Build step i from the columnar series; only the symbols with a bar at ts appear."""
        bars: dict[str, Bar] = {}
        for sym, rows in self._bar_rows:
            r = int(rows[i])
            if r >= 0:
                s = self._series[sym]
                bars[sym] = Bar._trusted(  # pyright: ignore[reportPrivateUsage]
                    sym,
                    ts,
                    float(s.open[r]),
                    float(s.high[r]),
                    float(s.low[r]),
                    float(s.close[r]),
                    float(s.volume[r]),
                    float(s.quote_volume[r]),
                )
        return Step._trusted(ts, bars, self._chunks.get(i, ()))  # pyright: ignore[reportPrivateUsage]

    def instruments(self) -> Sequence[Instrument]:
        return self._instruments

    def signal_instruments(self) -> Sequence[Instrument]:
        """The read-only signal perps, sorted by symbol; never in steps() or instruments()."""
        return self._signals

    def missing_open_interest(self) -> tuple[str, ...]:
        """Symbols whose open interest was read but have no metrics file, sorted."""
        return tuple(sorted(self._oi_missing))

    def last_bar_ts(self, symbol: str) -> datetime:
        """Ts of the symbol's last bar in the window. Engine-only: strategies never see it."""
        ts = self._last_bar.get(symbol)
        if ts is None:
            raise DataError(f"last_bar_ts: unknown symbol {symbol!r}")
        return ts

    def steps(self) -> Iterator[Step]:
        if self._started:
            raise DataError("steps() may be called only once")
        self._started = True
        return self._iterate()

    def _iterate(self) -> Iterator[Step]:
        step_ts = self._step_ts
        for i, ts in enumerate(step_ts):
            self._next_ts = step_ts[i + 1] if i + 1 < len(step_ts) else None
            self._last_delivered = ts
            yield self._step_at(i, ts)
        self._consumed = True

    def trailing_funding(self) -> Sequence[FundingEvent]:
        if not self._consumed:
            raise LookAheadError("trailing_funding: steps() is not fully consumed")
        return self._trailing

    def _check(
        self, kind: str, symbol: str, end: datetime, n: int
    ) -> tuple[datetime, np.datetime64]:
        if not isinstance(symbol, str) or symbol not in self._series:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise DataError(f"{kind}: unknown symbol {symbol!r}")
        if isinstance(n, bool) or not isinstance(n, int):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise DataError(f"{kind}: n must be an int, got {type(n).__name__}")
        if n < 0:
            raise DataError(f"{kind}: n must be >= 0, got {n}")
        if end is self._memo_in and self._memo_end is not None:
            end64 = self._memo_end64
            end = self._memo_end
        else:
            raw_end = end
            end = ensure_utc(end, "end")
            end64 = np.datetime64(end.replace(tzinfo=None), "us")
            self._memo_in, self._memo_end, self._memo_end64 = raw_end, end, end64
        limit = self._next_ts
        if limit is not None and self._last_delivered is not None:
            limit = min(limit, self._last_delivered + self._delta)
        if limit is not None and end >= limit:
            raise LookAheadError(
                f"{kind}({symbol!r}): end {end.isoformat()} is not before the "
                f"limit {limit.isoformat()}"
            )
        return end, end64

    def history(self, symbol: str, end: datetime, n: int) -> HistoryView:
        _, end64 = self._check("history", symbol, end, n)
        s = self._series[symbol]
        hi = int(np.searchsorted(s.ts, end64, "right"))
        lo = max(0, hi - n)
        return _History(s, lo, hi)

    def funding_history(self, symbol: str, end: datetime, n: int) -> Sequence[FundingEvent]:
        _, end64 = self._check("funding_history", symbol, end, n)
        ts = self._funding_ts[symbol]
        hi = int(np.searchsorted(ts, end64, "right"))
        lo = max(0, hi - n)
        return self._funding[symbol][lo:hi]

    def open_interest(self, symbol: str, end: datetime, n: int) -> OpenInterestView:
        """Open interest for the last n bars of `symbol` ending at `end` (same bound as history).

        Per bar: the last sample at or before the bar's close (bar ts + delta), NaN when it is
        older than max(bar delta, sample period) or absent. No sample file: all NaN, and the
        symbol is listed by missing_open_interest().
        """
        _, end64 = self._check("open_interest", symbol, end, n)
        if symbol not in self._perp_symbols:
            raise DataError(f"open_interest: {symbol!r} is not a perp")
        s = self._series[symbol]
        hi = int(np.searchsorted(s.ts, end64, "right"))
        ts = s.ts[max(0, hi - n) : hi]
        oi = np.full(ts.shape[0], np.nan, dtype=np.float64)
        value = oi.copy()
        samples = self._samples.get(symbol)
        if samples is None:
            self._oi_missing.add(symbol)
        elif ts.shape[0] and samples.ts.shape[0]:
            delta = np.timedelta64(int(self._delta.total_seconds() * 1_000_000), "us")
            close = ts + delta
            idx = np.searchsorted(samples.ts, close, "right") - 1
            found = idx >= 0
            safe = np.where(found, idx, 0)
            ok = found & (close - samples.ts[safe] <= np.maximum(delta, samples.period))
            oi[ok] = samples.open_interest[safe[ok]]
            value[ok] = samples.open_interest_value[safe[ok]]
        return _OpenInterest(ts.copy(), oi, value)
