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
        """The sessions that open on local date `d`, as UTC instants (a close may be on `d + 1`);
        [] on a non-trading day."""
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


def _span(o: time, c: time) -> tuple[datetime, datetime]:
    """A part as naive times on a reference day; a close before its open is on the next day."""
    d0 = date(2000, 1, 1)
    return datetime.combine(d0, o), datetime.combine(d0 + _DAY if c < o else d0, c)


def _check_parts(parts: Parts, where: str) -> None:
    for o, c in parts:
        if c == o:
            raise ConfigError(f"{where}: close {c} must differ from open {o}")
    for (_, c1), (o2, _) in pairwise(sorted(_span(o, c) for o, c in parts)):
        if o2 < c1:
            raise ConfigError(f"{where}: session parts overlap")


def _check_next(parts: Parts, following: Parts, where: str) -> None:
    """A part that crosses midnight must end by the first open of the following day."""
    if following and any(c < o and min(following)[0] < c for o, c in parts):
        raise ConfigError(f"{where}: session parts overlap")


@dataclass(frozen=True)
class SessionCalendar:
    """Weekly sessions in a timezone, minus holidays, with half days.

    A part whose close is before its open ends on the next local date. A session belongs to the
    trading day it opens on, all of it, so an exchange that labels an evening session with the
    next day's date sees it one day earlier here.

    Invariants: no part has close == open, the parts of a day do not overlap, and a part that
    crosses midnight does not overlap the following day's parts (else ConfigError at construction);
    weekday 0 is Monday. A day's sessions are those that open on it: [] on a holiday (a holiday wins
    over a half day), else the half day's parts, else the weekly parts of its weekday; a half day on
    a weekday without weekly sessions is a trading day. A holiday or half day replaces only the
    parts that open on it: the previous day's tail still trades in its first hours.
    Local times are converted to UTC with the tz's rules, each end on its own local date, so DST is
    respected; a part that starts or ends inside a DST gap resolves with fold=0 (the time before the
    clock change); a part left empty that day is dropped and parts of one day left overlapping are
    merged. If a gap leaves a tail overlapping the next day's first part, bar_day gives the bar to
    the next day.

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
        for wd, parts in self.weekly.items():
            following = self.weekly.get((wd + 1) % 7, ())
            _check_next(parts, following, f"weekday {wd} into the next day")
        for h in self.half_days:
            if h in (date.min, date.max):
                raise ConfigError(f"half day {h}: no date on both sides of it")
            for d in (h - _DAY, h):
                _check_next(self._parts(d), self._parts(d + _DAY), f"{d} into the next day")

    def _parts(self, d: date) -> Parts:
        if d in self.holidays:
            return ()
        if d in self.half_days:
            return self.half_days[d]
        return self.weekly.get(d.weekday(), ())

    def is_trading_day(self, d: date) -> bool:
        return bool(self._parts(d))

    def sessions(self, d: date) -> list[tuple[datetime, datetime]]:
        def utc(day: date, t: time) -> datetime:
            return datetime.combine(day, t, tzinfo=self.tz).astimezone(UTC)

        # A DST gap can empty or overlap parts once in UTC: drop the empty, merge the overlapping.
        out: list[tuple[datetime, datetime]] = []
        for o, c in sorted(
            (utc(d, o), utc(d + _DAY if c < o else d, c)) for o, c in self._parts(d)
        ):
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

        def bars(parts: Parts) -> int:
            return sum(-(-(end - start) // delta) for start, end in (_span(*p) for p in parts))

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

    A 1d bar: daily_bar_day, if that is a trading day. An intraday bar: the date of the session
    it opens inside ([open, close)), looked for among those of its date in the calendar's
    timezone, then among those of the two dates before it (a tail after midnight; two, because a
    zone that moves across the date line skips a date).
    `cache` keeps each day's sessions between calls."""
    if timeframe == "1d":
        d = daily_bar_day(calendar, ts)
        return d if calendar.is_trading_day(d) else None
    local = ts.astimezone(calendar.tz).date()
    if cache is None:
        cache = {}
    for n in range(local.toordinal(), max(local.toordinal() - 3, 0), -1):  # 1 is date.min
        d = date.fromordinal(n)
        if d not in cache:
            cache[d] = calendar.sessions(d)
        if any(o <= ts < c for o, c in cache[d]):
            return d
    return None


ALWAYS_OPEN: Final = AlwaysOpen()
