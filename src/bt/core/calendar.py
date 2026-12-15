"""Trading calendars: which days trade, when the sessions are, and how many periods a year."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from itertools import pairwise
from types import MappingProxyType
from typing import Final, Literal, Protocol
from zoneinfo import ZoneInfo

from bt.core.errors import ConfigError

_DAY: Final = timedelta(days=1)
_YEAR_DAYS: Final = 365.2425  # Gregorian mean year
_SEARCH_DAYS: Final = 3660  # next_trading_day gives up after ten years without a session
_UTC: Final = ZoneInfo("UTC")

Timeframe = Literal["1d", "4h", "1h", "30m", "15m", "5m", "1m"]
TIMEFRAME_DELTA: Final[Mapping[Timeframe, timedelta]] = MappingProxyType(
    {
        "1d": _DAY,
        "4h": timedelta(hours=4),
        "1h": timedelta(hours=1),
        "30m": timedelta(minutes=30),
        "15m": timedelta(minutes=15),
        "5m": timedelta(minutes=5),
        "1m": timedelta(minutes=1),
    }
)


class Calendar(Protocol):
    """Which days trade and when. Sessions are UTC, half-open [open, close), sorted."""

    @property
    def tz(self) -> ZoneInfo: ...

    def is_trading_day(self, d: date) -> bool: ...

    def sessions(self, d: date) -> list[tuple[datetime, datetime]]:
        """The sessions of local date `d`, as UTC instants; [] on a non-trading day."""
        ...

    def next_trading_day(self, d: date) -> date:
        """The first trading day strictly after `d`."""
        ...

    def periods_per_year(self, timeframe: Timeframe) -> float: ...


@dataclass(frozen=True)
class AlwaysOpen:
    """The 24/7 calendar every run without `market.calendar` uses.

    Invariants: tz is UTC; every day trades; the one session of a day is 00:00-24:00 UTC;
    periods_per_year is 365 * bars per day (1d -> 365, 1h -> 8760)."""

    @property
    def tz(self) -> ZoneInfo:
        return _UTC

    def is_trading_day(self, d: date) -> bool:
        return True

    def sessions(self, d: date) -> list[tuple[datetime, datetime]]:
        start = datetime(d.year, d.month, d.day, tzinfo=UTC)
        return [(start, start + _DAY)]

    def next_trading_day(self, d: date) -> date:
        return d + _DAY

    def periods_per_year(self, timeframe: Timeframe) -> float:
        return 365.0 * (_DAY // TIMEFRAME_DELTA[timeframe])


Parts = tuple[tuple[time, time], ...]


def _check_parts(parts: Parts, where: str) -> None:
    for o, c in parts:
        if c <= o:
            raise ConfigError(f"{where}: close {c} must be after open {o} (no midnight crossing)")
    ordered = sorted(parts)
    for (_, c1), (o2, _) in pairwise(ordered):
        if o2 < c1:
            raise ConfigError(f"{where}: session parts overlap")


@dataclass(frozen=True)
class SessionCalendar:
    """Weekly sessions in a timezone, minus holidays, with half days.

    Invariants: every part has close > open (none crosses midnight) and the parts of a day do
    not overlap (else ConfigError at construction); weekday 0 is Monday. A day's sessions are
    [] on a holiday (a holiday wins over a half day), else the half day's parts, else the weekly
    parts of its weekday; a half day on a weekday without weekly sessions is a trading day.
    Local times are converted to UTC with the tz's rules, so DST is respected; a part that starts
    or ends inside a DST gap resolves with fold=0 (the time before the clock change); a part
    left empty that day is dropped and parts left overlapping are merged.

    periods_per_year(tf): trading days a year x bars per average trading day.
    Trading days a year = weekdays with sessions x 365.2425 / 7, minus the holidays that fall on
    a weekday with sessions, averaged over every year from the first to the last holiday year
    inclusive (at least 1 year). Bars per day = the mean over the weekly weekdays of the sum,
    over a day's parts, of ceil(part length / bar length), since a bar opening inside a part
    may run past its close (the last bar of the part); for 1d it is 1. Half days are ignored.
    """

    tz: ZoneInfo
    weekly: Mapping[int, Parts]
    holidays: frozenset[date]
    half_days: Mapping[date, Parts]

    def __post_init__(self) -> None:
        for wd, parts in self.weekly.items():
            if not 0 <= wd <= 6:
                raise ConfigError(f"weekday must be 0-6, got {wd}")
            _check_parts(parts, f"weekday {wd}")
        for d, parts in self.half_days.items():
            _check_parts(parts, f"half day {d}")

    def _parts(self, d: date) -> Parts:
        if d in self.holidays:
            return ()
        if d in self.half_days:
            return self.half_days[d]
        return self.weekly.get(d.weekday(), ())

    def is_trading_day(self, d: date) -> bool:
        return bool(self._parts(d))

    def sessions(self, d: date) -> list[tuple[datetime, datetime]]:
        def utc(t: time) -> datetime:
            return datetime.combine(d, t, tzinfo=self.tz).astimezone(UTC)

        # A DST gap can empty or overlap parts once in UTC: drop the empty, merge the overlapping.
        out: list[tuple[datetime, datetime]] = []
        for o, c in sorted((utc(o), utc(c)) for o, c in self._parts(d)):
            if c <= o:
                continue
            if out and o < out[-1][1]:
                out[-1] = (out[-1][0], max(c, out[-1][1]))
            else:
                out.append((o, c))
        return out

    def next_trading_day(self, d: date) -> date:
        for k in range(1, _SEARCH_DAYS + 1):
            if self.is_trading_day(d + k * _DAY):
                return d + k * _DAY
        raise ConfigError(f"no trading day within {_SEARCH_DAYS} days after {d}")

    def periods_per_year(self, timeframe: Timeframe) -> float:
        days = [wd for wd, parts in self.weekly.items() if parts]
        if not days:
            return 0.0
        years = (
            max(h.year for h in self.holidays) - min(h.year for h in self.holidays) + 1
            if self.holidays
            else 1
        )
        lost = sum(1 for h in self.holidays if self.weekly.get(h.weekday())) / years
        trading_days = len(days) * _YEAR_DAYS / 7 - lost
        if timeframe == "1d":
            return trading_days
        delta = TIMEFRAME_DELTA[timeframe]
        d0 = date(2000, 1, 1)

        def bars(parts: Parts) -> int:
            return sum(
                -(-(datetime.combine(d0, c) - datetime.combine(d0, o)) // delta) for o, c in parts
            )

        return trading_days * sum(bars(self.weekly[wd]) for wd in days) / len(days)


def daily_bar_day(calendar: Calendar, ts: datetime) -> date:
    """The trading day a `1d` bar stamped `ts` (UTC) belongs to: its UTC date when the stamp is
    exactly 00:00 UTC (date-only data), else its date in the calendar's timezone (a local-midnight
    or session-open stamp)."""
    if ts.hour == ts.minute == ts.second == ts.microsecond == 0:
        return ts.date()
    return ts.astimezone(calendar.tz).date()


def bar_day(
    calendar: Calendar,
    ts: datetime,
    timeframe: Timeframe,
    cache: dict[date, list[tuple[datetime, datetime]]] | None = None,
) -> date | None:
    """The trading day of a bar opening at `ts` (UTC), or None when it is outside the sessions.

    A 1d bar: daily_bar_day, if that is a trading day. An intraday bar: its date in the
    calendar's timezone, if it opens inside one of that date's sessions ([open, close)).
    `cache` keeps each day's sessions between calls."""
    if timeframe == "1d":
        d = daily_bar_day(calendar, ts)
        return d if calendar.is_trading_day(d) else None
    d = ts.astimezone(calendar.tz).date()
    if cache is None:
        cache = {}
    if d not in cache:
        cache[d] = calendar.sessions(d)
    return d if any(o <= ts < c for o, c in cache[d]) else None


ALWAYS_OPEN: Final = AlwaysOpen()
