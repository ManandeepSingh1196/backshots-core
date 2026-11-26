"""The strategy's only window on the world: read-only history, pinned to the bar just closed."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from typing import Protocol, cast, get_args, runtime_checkable

import numpy as np

from bt.core.clock import ensure_utc
from bt.core.errors import EngineError, InvariantError, LookAheadError, StrategyError
from bt.core.events import EventLog, LogRecord, LogValue
from bt.core.types import (
    Book,
    FundingEvent,
    Instrument,
    InstrumentKind,
    PortfolioView,
    PositionView,
)


class HistoryView(Protocol):
    """Numpy arrays, flags.writeable = False, oldest first."""

    ts: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray


class OpenInterestView(Protocol):
    """Numpy arrays, flags.writeable = False, oldest first, one row per bar.

    `ts` is the bar ts (datetime64[us]); each value is the last open-interest sample at or
    before the bar's close, NaN when that sample is older than max(bar delta, sample period)
    or absent.
    """

    ts: np.ndarray
    open_interest: np.ndarray
    open_interest_value: np.ndarray


class Context(Protocol):
    """What a strategy may see. Nothing here reaches past `now`.

    `buy_buffer` is a run setting (slippage plus gap buffer, as a fraction), constant for the
    whole run: the extra cash the engine holds back on top of price and fee when it checks a buy.
    """

    @property
    def buy_buffer(self) -> float: ...

    @property
    def now(self) -> datetime:
        """Timestamp of the bar just closed."""
        ...

    @property
    def equity(self) -> float: ...

    @property
    def cash(self) -> float: ...

    def book_cash(self, book: Book) -> float:
        """Available cash of one book; StrategyError if the run has no such book."""
        ...

    def history(self, symbol: str, n: int) -> HistoryView:
        """Last n closed bars, ending at now."""
        ...

    def funding_history(self, symbol: str, n: int) -> Sequence[FundingEvent]: ...

    def open_interest(self, symbol: str, n: int) -> OpenInterestView:
        """Open interest of the last n bars of a perp (traded or signal); see OpenInterestView.
        All NaN when the symbol has no metrics data."""
        ...

    def is_signal(self, symbol: str) -> bool:
        """True for a read-only signal symbol (universe.signals): readable, never tradable."""
        ...

    def sale_credit(self, symbol: str, qty: float) -> float:
        """Haircut net proceeds the engine credits a MARKET SELL of `qty` now:
        qty * last_close * (1 - max fee) * (1 - buy_buffer) minus the sale's tax withholding.
        0.0 when qty exceeds the free holding, qty <= 0, the symbol has no reference price yet,
        or the run is perps. Pure; independent of `engine.same_step_proceeds`."""
        ...

    def position(self, symbol: str) -> PositionView: ...

    def instrument(self, symbol: str) -> Instrument: ...

    def symbols(self) -> Sequence[str]: ...

    def log(self, msg: str, **fields: object) -> None: ...


def _freeze(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def _frozen_copy(x: object, dtype: str | type[np.float64]) -> np.ndarray:
    arr = np.array(x, dtype=dtype, copy=True)
    arr.flags.writeable = False
    return arr


def _plain(value: object) -> object:
    """Convert a numpy scalar to the equivalent Python scalar; pass anything else through."""
    if isinstance(value, np.generic):
        return cast("object", value.item())
    return value


_TS_DTYPE = np.dtype("datetime64[us]")
_F64 = np.dtype(np.float64)


class ValidatedHistory:
    """Marker base for a HistoryView whose producer guarantees the BarHistory invariants.

    Only a source that has itself checked that ts is strictly increasing and free of NaT (the
    backtest feed does, once, at construction) may subclass this. StepContext then skips the
    order and NaT scans and checks only the newest ts against `now`; every other source gets
    the full BarHistory checks and a scan of all ts. Subclasses hold 1-D, equal-length,
    read-only arrays: ts datetime64[us], the rest float64.
    """

    __slots__ = ("close", "high", "low", "open", "ts", "volume")

    ts: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray


def _copy_trusted(arrays: tuple[np.ndarray, ...]) -> "BarHistory | None":
    """A BarHistory over fresh read-only copies of a ValidatedHistory's `arrays`, or None when
    their shapes or dtypes do not fit (the full path then checks and converts them).

    Copies like BarHistory.__post_init__ does but skips the order and NaT scans."""
    ts = arrays[0]
    n = ts.shape[0] if ts.ndim == 1 else -1
    if n < 0 or ts.dtype != _TS_DTYPE:
        return None
    for a in arrays[1:]:
        if a.ndim != 1 or a.shape[0] != n or a.dtype != _F64:
            return None
    bh = BarHistory.__new__(BarHistory)
    bh.ts, bh.open, bh.high, bh.low, bh.close, bh.volume = [_freeze(a.copy()) for a in arrays]
    return bh


@dataclass(slots=True, eq=False)
class BarHistory:
    """Concrete HistoryView.

    Invariants: every array is 1-D, the same length, owns its data (base is None) and is
    read-only; ts is datetime64[us] and strictly increasing; the others are float64.
    Not frozen (the protocol declares writable attributes), but every history() call builds
    a fresh object from fresh copies, so reassigning a field affects only the caller.
    """

    ts: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    def __post_init__(self) -> None:
        self.ts = _frozen_copy(self.ts, "datetime64[us]")
        self.open = _frozen_copy(self.open, np.float64)
        self.high = _frozen_copy(self.high, np.float64)
        self.low = _frozen_copy(self.low, np.float64)
        self.close = _frozen_copy(self.close, np.float64)
        self.volume = _frozen_copy(self.volume, np.float64)
        arrays = (self.ts, self.open, self.high, self.low, self.close, self.volume)
        if any(a.ndim != 1 for a in arrays):
            raise InvariantError("BarHistory: every array must be 1-D")
        if len({a.shape[0] for a in arrays}) != 1:
            raise InvariantError("BarHistory: arrays must all have the same length")
        if np.isnat(self.ts).any():
            raise InvariantError("BarHistory: ts contains NaT")
        if len(self.ts) > 1 and not bool((np.diff(self.ts) > np.timedelta64(0, "us")).all()):
            raise InvariantError("BarHistory: ts must be strictly increasing")

    def __len__(self) -> int:
        return int(self.ts.shape[0])

    @classmethod
    def empty(cls) -> "BarHistory":
        return cls(*(np.empty(0, dtype=np.float64) for _ in range(6)))


class HistorySource(Protocol):
    """What StepContext reads history from; DataFeed satisfies it.

    history() returns arrays that are read-only with ts strictly increasing and free of NaT,
    none after `end`. StepContext re-checks all of that unless the result is a ValidatedHistory,
    which promises the order and NaT rules itself.
    """

    def history(self, symbol: str, end: datetime, n: int) -> HistoryView: ...

    def funding_history(self, symbol: str, end: datetime, n: int) -> Sequence[FundingEvent]: ...


@runtime_checkable
class OpenInterestSource(Protocol):
    """A HistorySource that also serves open interest, bounded by `end` like history()."""

    def open_interest(self, symbol: str, end: datetime, n: int) -> OpenInterestView: ...


@runtime_checkable
class SignalSource(Protocol):
    """A feed with read-only signal symbols (never steps, never traded)."""

    def signal_instruments(self) -> Sequence[Instrument]: ...


@dataclass(slots=True, eq=False)
class OpenInterestArrays:
    """Concrete OpenInterestView.

    Invariants: every array is 1-D, the same length, owns its data and is read-only; ts is
    datetime64[us] and strictly increasing; the other two are float64 (NaN allowed).
    """

    ts: np.ndarray
    open_interest: np.ndarray
    open_interest_value: np.ndarray

    def __post_init__(self) -> None:
        self.ts = _frozen_copy(self.ts, "datetime64[us]")
        self.open_interest = _frozen_copy(self.open_interest, np.float64)
        self.open_interest_value = _frozen_copy(self.open_interest_value, np.float64)
        arrays = (self.ts, self.open_interest, self.open_interest_value)
        if any(a.ndim != 1 for a in arrays) or len({a.shape[0] for a in arrays}) != 1:
            raise InvariantError("OpenInterestArrays: arrays must be 1-D and equally long")
        if np.isnat(self.ts).any():
            raise InvariantError("OpenInterestArrays: ts contains NaT")
        if len(self.ts) > 1 and not bool((np.diff(self.ts) > np.timedelta64(0, "us")).all()):
            raise InvariantError("OpenInterestArrays: ts must be strictly increasing")

    def __len__(self) -> int:
        return int(self.ts.shape[0])


@runtime_checkable
class BookedView(Protocol):
    """A PortfolioView of a mixed run: it knows its books' cash separately."""

    def book_cash(self, book: Book) -> float: ...


class StepContext:
    """The engine's Context implementation; one instance per step.

    Invariants: `now` is UTC and fixed at construction; every history read is bounded by
    `now` and re-checked here (LookAheadError on any later ts: the newest one for a
    ValidatedHistory, every one for any other source); history arrays handed out are
    fresh, owned, read-only copies; no method takes a timestamp or reads the clock. Signal
    symbols (read-only perps of a spot run) are readable through history, funding_history,
    open_interest and instrument under the same `now` bound, but are not in symbols() and
    have no position.
    """

    __slots__ = (
        "_buy_buffer",
        "_instruments",
        "_log",
        "_now",
        "_portfolio",
        "_sale_credit",
        "_signals",
        "_source",
    )

    def __init__(
        self,
        now: datetime,
        source: HistorySource,
        portfolio: PortfolioView,
        instruments: Sequence[Instrument],
        log: EventLog,
        buy_buffer: float = 0.0,
        sale_credit: Callable[[str, float], float] | None = None,
        signals: Sequence[Instrument] = (),
    ) -> None:
        self._sale_credit = sale_credit
        self._now = ensure_utc(now, "StepContext.now")
        if not math.isfinite(buy_buffer) or not 0.0 <= buy_buffer < 1.0:
            raise EngineError(f"StepContext: buy_buffer must be in [0, 1), got {buy_buffer!r}")
        self._buy_buffer = buy_buffer
        if not instruments:
            raise EngineError("StepContext: instruments must be non-empty")
        mapping: dict[str, Instrument] = {}
        for inst in instruments:
            if inst.symbol in mapping:
                raise EngineError(f"StepContext: duplicate instrument {inst.symbol!r}")
            mapping[inst.symbol] = inst
        self._instruments = mapping
        sigs: dict[str, Instrument] = {}
        for inst in signals:
            if inst.symbol in mapping or inst.symbol in sigs:
                raise EngineError(f"StepContext: duplicate signal {inst.symbol!r}")
            sigs[inst.symbol] = inst
        self._signals = sigs
        self._source = source
        self._portfolio = portfolio
        self._log = log

    @property
    def now(self) -> datetime:
        return self._now

    @property
    def buy_buffer(self) -> float:
        return self._buy_buffer

    @property
    def equity(self) -> float:
        return self._portfolio.equity

    @property
    def cash(self) -> float:
        return self._portfolio.cash

    def book_cash(self, book: Book) -> float:
        if book not in get_args(Book):
            raise StrategyError(f"unknown book {book!r}")
        if isinstance(self._portfolio, BookedView):
            return self._portfolio.book_cash(book)
        kinds = {i.kind for i in self._instruments.values()}
        have = InstrumentKind.SPOT if book == "spot" else InstrumentKind.PERP
        if kinds != {have}:
            raise StrategyError(f"this run has no {book} book")
        return self._portfolio.available_cash

    def _known(self, symbol: str) -> None:
        try:
            known = symbol in self._instruments
        except TypeError:
            known = False
        if not known:
            if self.is_signal(symbol):
                raise StrategyError(f"{symbol!r} is a signal symbol and has no position")
            raise StrategyError(f"unknown symbol {symbol!r}")

    def _readable(self, symbol: str) -> None:
        try:
            known = symbol in self._instruments or symbol in self._signals
        except TypeError:
            known = False
        if not known:
            raise StrategyError(f"unknown symbol {symbol!r}")

    def _check_args(self, symbol: str, n: int) -> None:
        self._readable(symbol)
        if isinstance(n, bool) or not isinstance(n, int):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise StrategyError(f"n must be an int, got {type(n).__name__}")
        if n < 0:
            raise StrategyError(f"n must be >= 0, got {n}")

    def history(self, symbol: str, n: int) -> HistoryView:
        self._check_args(symbol, n)
        if n == 0:
            return BarHistory.empty()
        raw = self._source.history(symbol, self._now, n)
        # Read each field exactly once: every later check runs on these locals.
        fields = (raw.ts, raw.open, raw.high, raw.low, raw.close, raw.volume)
        arrays = tuple([f if type(f) is np.ndarray else np.asarray(f) for f in fields])
        for a in arrays:
            if a.flags.writeable:
                raise EngineError(f"history({symbol!r}) returned a writeable array")
        raw_ts = arrays[0]
        if raw_ts.dtype != _TS_DTYPE:
            if not np.issubdtype(raw_ts.dtype, np.datetime64):
                raise EngineError(f"history({symbol!r}) ts dtype {raw_ts.dtype} is not datetime64")
            if not np.array_equal(raw_ts.astype("datetime64[us]").astype(raw_ts.dtype), raw_ts):
                raise EngineError(
                    f"history({symbol!r}) ts loses precision at microsecond resolution"
                )
        now64 = np.datetime64(self._now.replace(tzinfo=None), "us")
        bh = _copy_trusted(arrays) if isinstance(raw, ValidatedHistory) else None
        if bh is None:
            bh = BarHistory(*arrays)
            if len(bh) and bool((bh.ts > now64).any()):
                raise LookAheadError(
                    f"history({symbol!r}) returned ts after now={self._now.isoformat()}"
                )
        else:
            # A ValidatedHistory is strictly increasing with no NaT, so the last ts bounds all.
            if len(bh) and bh.ts[-1] > now64:
                raise LookAheadError(
                    f"history({symbol!r}) returned ts after now={self._now.isoformat()}"
                )
        if len(bh) > n:
            raise EngineError(f"history({symbol!r}) returned {len(bh)} rows for n={n}")
        return bh

    def funding_history(self, symbol: str, n: int) -> Sequence[FundingEvent]:
        self._check_args(symbol, n)
        if n == 0:
            return ()
        events = tuple(self._source.funding_history(symbol, self._now, n))
        if any(ev.ts > self._now for ev in events):
            raise LookAheadError(
                f"funding_history({symbol!r}) returned an event after now={self._now.isoformat()}"
            )
        if len(events) > n:
            raise EngineError(f"funding_history({symbol!r}) returned {len(events)} events, n={n}")
        if any(ev.symbol != symbol for ev in events):
            raise EngineError(f"funding_history({symbol!r}) returned another symbol's events")
        if any(x.ts > y.ts for x, y in pairwise(events)):
            raise EngineError(f"funding_history({symbol!r}) events are not ascending")
        return events

    def open_interest(self, symbol: str, n: int) -> OpenInterestView:
        self._check_args(symbol, n)
        if self.instrument(symbol).kind is not InstrumentKind.PERP:
            raise StrategyError(f"open_interest: {symbol!r} is not a perp")
        if n == 0:
            return OpenInterestArrays(
                np.empty(0, dtype="datetime64[us]"),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )
        source = self._source
        if not isinstance(source, OpenInterestSource):
            raise StrategyError("this data source has no open interest")
        raw = source.open_interest(symbol, self._now, n)
        ts, oi, value = raw.ts, raw.open_interest, raw.open_interest_value
        for a in (ts, oi, value):
            if a.flags.writeable:
                raise EngineError(f"open_interest({symbol!r}) returned a writeable array")
        view = OpenInterestArrays(ts, oi, value)
        now64 = np.datetime64(self._now.replace(tzinfo=None), "us")
        if len(view) and view.ts[-1] > now64:
            raise LookAheadError(
                f"open_interest({symbol!r}) returned ts after now={self._now.isoformat()}"
            )
        if len(view) > n:
            raise EngineError(f"open_interest({symbol!r}) returned {len(view)} rows for n={n}")
        return view

    def is_signal(self, symbol: str) -> bool:
        try:
            return symbol in self._signals
        except TypeError:
            return False

    def sale_credit(self, symbol: str, qty: float) -> float:
        self._known(symbol)
        if self._sale_credit is None:
            return 0.0
        return self._sale_credit(symbol, qty)

    def position(self, symbol: str) -> PositionView:
        self._known(symbol)
        return self._portfolio.position(symbol)

    def instrument(self, symbol: str) -> Instrument:
        self._readable(symbol)
        return self._instruments.get(symbol) or self._signals[symbol]

    def symbols(self) -> Sequence[str]:
        return tuple(sorted(self._instruments))

    def log(self, msg: str, **fields: object) -> None:
        clean: dict[str, LogValue] = {}
        for key, value in fields.items():
            item = _plain(value)
            if item is not None and not isinstance(item, str | int | float | bool):
                raise StrategyError(f"log field {key!r} has unsupported type {type(item).__name__}")
            clean[key] = item
        try:
            record = LogRecord(self._now, msg, tuple(sorted(clean.items())))
        except InvariantError as exc:
            raise StrategyError(f"bad log record: {exc}") from exc
        self._log.record_message(record)
