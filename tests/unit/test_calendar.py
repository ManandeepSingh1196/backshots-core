"""Trading calendars (T110): sessions, DST, holidays, periods a year, config section.
Sessions that cross midnight (T121)."""

import datetime as dt
import math
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from bt.analytics.metrics import curve_stats, daily_points
from bt.analytics.report import _window_short  # pyright: ignore[reportPrivateUsage]
from bt.core.calendar import ALWAYS_OPEN, AlwaysOpen, SessionCalendar, bar_day, daily_bar_day
from bt.core.errors import ConfigError, DataError
from bt.core.types import Instrument, InstrumentKind
from bt.data.feed import ParquetFeed
from bt.runs.config import CalendarSection, calendar_of, config_to_toml, load_config

NY = ZoneInfo("America/New_York")
T = dt.time
D = dt.date
WEEK = {wd: ((T(9, 30), T(16, 0)),) for wd in range(5)}
CAL = SessionCalendar(
    NY, WEEK, frozenset({D(2025, 7, 4)}), {D(2025, 11, 28): ((T(9, 30), T(13, 0)),)}
)


def _utc(*a: int) -> dt.datetime:
    return dt.datetime(*a, tzinfo=dt.UTC)


def test_sessions_around_dst_start() -> None:
    assert CAL.sessions(D(2025, 3, 7)) == [(_utc(2025, 3, 7, 14, 30), _utc(2025, 3, 7, 21))]  # EST
    assert CAL.sessions(D(2025, 3, 10)) == [
        (_utc(2025, 3, 10, 13, 30), _utc(2025, 3, 10, 20))
    ]  # EDT


def test_sessions_around_dst_end() -> None:
    assert CAL.sessions(D(2025, 10, 31)) == [(_utc(2025, 10, 31, 13, 30), _utc(2025, 10, 31, 20))]
    assert CAL.sessions(D(2025, 11, 3)) == [(_utc(2025, 11, 3, 14, 30), _utc(2025, 11, 3, 21))]


def test_half_day_holiday_weekend() -> None:
    assert CAL.sessions(D(2025, 11, 28)) == [(_utc(2025, 11, 28, 14, 30), _utc(2025, 11, 28, 18))]
    assert not CAL.is_trading_day(D(2025, 7, 4))
    assert CAL.sessions(D(2025, 7, 4)) == []
    assert not CAL.is_trading_day(D(2025, 7, 5))  # Saturday
    assert CAL.is_trading_day(D(2025, 7, 3))
    assert CAL.next_trading_day(D(2025, 7, 3)) == D(2025, 7, 7)
    assert CAL.next_trading_day(D(2025, 7, 5)) == D(2025, 7, 7)


def test_two_parts_tokyo() -> None:
    parts = ((T(9), T(11, 30)), (T(13), T(15)))
    cal = SessionCalendar(ZoneInfo("Asia/Tokyo"), {0: parts}, frozenset(), {})
    assert cal.sessions(D(2025, 1, 6)) == [
        (_utc(2025, 1, 6, 0), _utc(2025, 1, 6, 2, 30)),
        (_utc(2025, 1, 6, 4), _utc(2025, 1, 6, 6)),
    ]


def test_bad_parts_are_config_errors() -> None:
    for parts in (((T(9), T(12)), (T(11), T(15))), ((T(9), T(9)),)):
        with pytest.raises(ConfigError):
            SessionCalendar(NY, {0: parts}, frozenset(), {})
    with pytest.raises(ConfigError):
        SessionCalendar(NY, {0: ((T(9), T(10)),)}, frozenset(), {D(2025, 1, 1): ((T(9), T(9)),)})
    # touching parts are fine (half-open)
    SessionCalendar(NY, {0: ((T(9), T(10)), (T(10), T(11)))}, frozenset(), {})


def test_periods_per_year_always_open() -> None:
    assert AlwaysOpen().periods_per_year("1d") == pytest.approx(365.0, abs=1e-9)
    assert AlwaysOpen().periods_per_year("1h") == pytest.approx(8760.0, abs=1e-9)
    assert AlwaysOpen().periods_per_year("1m") == pytest.approx(525_600.0, abs=1e-9)
    assert ALWAYS_OPEN.sessions(D(2025, 1, 1)) == [(_utc(2025, 1, 1), _utc(2025, 1, 2))]
    assert ALWAYS_OPEN.next_trading_day(D(2025, 12, 31)) == D(2026, 1, 1)


def test_periods_per_year_ny() -> None:
    # 5 weekdays x 365.2425 / 7 = 260.8875, less the one 2025 holiday on a weekday = 259.8875.
    days = 5 * 365.2425 / 7 - 1
    assert CAL.periods_per_year("1d") == pytest.approx(days, abs=1e-9)
    # 09:30-16:00 is 6.5 hours: 7 1h bars (the last is the 15:30 stub), 13 of 30m, 2 of 4h.
    assert CAL.periods_per_year("1h") == pytest.approx(days * 7, abs=1e-9)
    assert CAL.periods_per_year("30m") == pytest.approx(days * 13, abs=1e-9)
    assert CAL.periods_per_year("4h") == pytest.approx(days * 2, abs=1e-9)


def test_periods_per_year_averages_holidays_over_the_year_span() -> None:
    # holidays in 2024 and 2026 (a Thursday and a Friday): 3 years from first to last, 2 lost.
    cal = SessionCalendar(NY, WEEK, frozenset({D(2024, 7, 4), D(2026, 12, 25)}), {})
    assert cal.periods_per_year("1d") == pytest.approx(5 * 365.2425 / 7 - 2 / 3, abs=1e-9)
    # a holiday on a weekend costs nothing
    sat = SessionCalendar(NY, WEEK, frozenset({D(2025, 7, 5)}), {})
    assert sat.periods_per_year("1d") == pytest.approx(5 * 365.2425 / 7, abs=1e-9)


def test_timeframes_are_shared_with_the_data_layer() -> None:
    from bt.core import calendar as c
    from bt.data import validate as v

    assert v.TIMEFRAME_DELTA is c.TIMEFRAME_DELTA


def test_daily_bar_day_rule() -> None:
    tokyo = SessionCalendar(ZoneInfo("Asia/Tokyo"), {}, frozenset(), {})
    kolkata = SessionCalendar(ZoneInfo("Asia/Kolkata"), {}, frozenset(), {})
    assert daily_bar_day(tokyo, _utc(2025, 1, 5, 15)) == D(2025, 1, 6)  # Tokyo midnight
    assert daily_bar_day(kolkata, _utc(2025, 1, 5, 18, 30)) == D(2025, 1, 6)  # Kolkata midnight
    assert daily_bar_day(CAL, _utc(2025, 1, 6)) == D(2025, 1, 6)  # date-only data, 00:00 UTC
    assert daily_bar_day(CAL, _utc(2025, 1, 6, 5)) == D(2025, 1, 6)  # NY local midnight


def test_config_weekday_order_and_holiday_half_day_clash() -> None:
    a = load_config(None, [*_BASE, *_RAW[:2], 'market.calendar.weekdays=["fri", "mon"]'])
    b = load_config(None, [*_BASE, *_RAW[:2], 'market.calendar.weekdays=["mon", "fri"]'])
    assert a == b
    assert a.market.calendar is not None
    assert a.market.calendar.weekdays == ("mon", "fri")
    with pytest.raises(ConfigError, match="both a holiday and a half day"):
        load_config(
            None,
            [*_BASE, *_RAW[:2], 'market.calendar.holidays=["2025-11-28"]', _RAW[3]],
        )


def test_daily_points_use_calendar_tz() -> None:
    ts = [_utc(2025, 1, 6, h) for h in (13, 14, 15)]  # closes 14:00, 15:00, 16:00 UTC
    assert daily_points(ts, "1h") == [0, 2]
    allday = ((T(0), T(23, 59)),)
    tokyo = SessionCalendar(ZoneInfo("Asia/Tokyo"), {0: allday, 1: allday}, frozenset(), {})
    assert daily_points(ts, "1h", tokyo) == [0, 1, 2]  # 15:00 UTC is Tuesday 00:00 in Tokyo


def test_daily_points_skip_benchmark_rows_outside_sessions() -> None:
    # 24/7 hourly rows Fri 3 Jan .. Mon 6 Jan 2025: the sample starts at the first in-session
    # row (Fri 10:00 New York, 15:00 UTC) and takes the last ones of Fri and Mon (15:00 local);
    # overnight and weekend rows are skipped
    ts = [_utc(2025, 1, 3) + dt.timedelta(hours=h) for h in range(4 * 24)]
    assert daily_points(ts, "1h", CAL) == [15, 20, 92]
    days = [_utc(2025, 1, d) for d in range(3, 8)]  # daily Fri..Tue
    assert daily_points(days, "1d", CAL) == [0, 3, 4]


def test_curve_wiped_out_before_the_first_session() -> None:
    ts = [_utc(2025, 1, 3) + dt.timedelta(hours=h) for h in range(4 * 24)]
    e = [100.0] + [0.0] * (len(ts) - 1)  # the first in-session row (15) is already zero
    # one daily return of -100%, from row 0, instead of a division by zero
    p = 5 * 365.2425 / 7 - 1  # CAL: five weekly sessions, one weekday holiday a year
    assert curve_stats(ts, e, "1h", CAL).sortino == pytest.approx(-math.sqrt(p), rel=1e-12)


def test_daily_points_keep_every_1d_row_over_a_dst_change() -> None:
    fri_sun = {wd: ((T(8), T(16)),) for wd in (4, 5, 6)}
    london = SessionCalendar(ZoneInfo("Europe/London"), fri_sun, frozenset(), {})
    assert daily_points([_utc(2025, 10, d) for d in (24, 25, 26)], "1d", london) == [0, 1, 2]


def test_daily_points_keep_a_last_bar_past_midnight_in_its_day() -> None:
    week = {wd: ((T(9), T(23, 59)),) for wd in range(5)}
    kolkata = SessionCalendar(ZoneInfo("Asia/Kolkata"), week, frozenset(), {})
    ts = [_utc(2025, 1, 3, h) for h in (16, 17, 18)]  # Fri 21:30, 22:30, 23:30 local
    assert daily_points(ts, "1h", kolkata) == [0, 2]


def test_sessions_in_a_dst_gap_are_dropped_or_merged() -> None:
    gap = SessionCalendar(NY, {6: ((T(2, 30), T(3)),)}, frozenset(), {})
    assert gap.sessions(D(2025, 3, 9)) == []
    assert gap.sessions(D(2025, 3, 2)) == [(_utc(2025, 3, 2, 7, 30), _utc(2025, 3, 2, 8))]
    split = SessionCalendar(NY, {6: ((T(2), T(2, 30)), (T(3), T(3, 30)))}, frozenset(), {})
    assert split.sessions(D(2025, 3, 9)) == [(_utc(2025, 3, 9, 7), _utc(2025, 3, 9, 7, 30))]


def _short(sets: list[str], hours: range, day: tuple[int, int, int]) -> bool:
    cfg = load_config(None, ["run.strategy=buy_hold", "run.timeframe=1h", *sets])
    return _window_short(cfg, [_utc(*day, h) for h in hours])


def test_window_uses_the_utc_bar_grid_and_the_utc_window() -> None:
    utc = ["run.start=2025-01-06", "run.end=2025-01-06", "market.calendar.tz=UTC"]
    utc.append('market.calendar.sessions=["09:30-16:00"]')
    assert not _short(utc, range(10, 16), (2025, 1, 6))  # hourly bars 10:00 .. 15:00
    assert _short(utc, range(11, 16), (2025, 1, 6))
    # Tokyo 00:00-06:00 on Tuesday is Monday 15:00-21:00 UTC, inside a Monday-only run
    tokyo = ["run.start=2025-07-07", "run.end=2025-07-07", "market.calendar.tz=Asia/Tokyo"]
    tokyo.append('market.calendar.sessions=["00:00-06:00"]')
    assert not _short(tokyo, range(15, 21), (2025, 7, 7))
    assert _short(tokyo, range(15, 20), (2025, 7, 7))


_RAW = [
    "market.calendar.tz=America/New_York",
    'market.calendar.sessions=["09:30-16:00"]',
    'market.calendar.holidays=["2025-07-04"]',
    'market.calendar.half_days={ "2025-11-28" = ["09:30-13:00"] }',
]
_BASE = ["run.strategy=buy_hold", "run.start=2025-01-01", "run.end=2025-02-01"]


def test_config_builds_the_calendar() -> None:
    cfg = load_config(None, [*_BASE, *_RAW])
    assert calendar_of(cfg) == CAL
    again = load_config(None, [*_BASE, *_RAW])
    assert again == cfg
    assert "[market.calendar]" in config_to_toml(cfg)


def test_config_without_section_is_unchanged() -> None:
    cfg = load_config(None, _BASE)
    assert calendar_of(cfg) is ALWAYS_OPEN
    assert "market" not in cfg.model_dump(mode="json")
    assert "market" not in config_to_toml(cfg)


@pytest.mark.parametrize(
    "bad",
    [
        ["market.calendar.tz=Mars/Base"],
        ['market.calendar.sessions=["9:30-16:00"]'],
        ['market.calendar.sessions=["18:00-18:00"]'],
        ['market.calendar.sessions=["18:00-02:00", "01:00-05:00"]'],
        ['market.calendar.sessions=["09:00-12:00", "11:00-15:00"]'],
        ['market.calendar.sessions=["09:00-25:00"]'],
        ["market.calendar.sessions=[]"],
        ['market.calendar.weekdays=["mon", "funday"]'],
        ['market.calendar.weekdays=["mon", "mon"]'],
        ['market.calendar.holidays=["2025-02-30"]'],
        ['market.calendar.holidays=["not a date"]'],
        ['market.calendar.half_days={ "2025-13-01" = ["09:30-13:00"] }'],
        ['market.calendar.half_days={ "9999-12-31" = ["09:30-13:00"] }'],
        ['market.calendar.half_days={ "0001-01-01" = ["09:30-13:00"] }'],
        ['market.calendar.half_days={ "2025-11-28" = ["13:00-13:00"] }'],
        ["market.calendar.nope=1"],
        ["market.nope=1"],
    ],
)
def test_config_rejects(bad: list[str]) -> None:
    ok = ["market.calendar.tz=America/New_York", 'market.calendar.sessions=["09:30-16:00"]']
    with pytest.raises(ConfigError):
        load_config(None, [*_BASE, *ok, *bad])


def test_config_section_requires_tz_and_sessions() -> None:
    with pytest.raises(ConfigError):
        load_config(None, [*_BASE, "market.calendar.tz=UTC"])
    assert CalendarSection(tz="UTC", sessions=("00:00-23:59",)).weekdays == (
        "mon", "tue", "wed", "thu", "fri",
    )  # fmt: skip


@pytest.mark.parametrize(
    ("tz", "stamp", "sunday"),
    [
        ("Asia/Tokyo", _utc(2025, 1, 5, 15), _utc(2025, 1, 11, 15)),  # local midnight Mon / Sun
        ("Asia/Kolkata", _utc(2025, 1, 5, 18, 30), _utc(2025, 1, 11, 18, 30)),
        ("America/New_York", _utc(2025, 1, 6), _utc(2025, 1, 5)),  # date-only data
    ],
)
def test_feed_accepts_daily_stamps_per_rule_and_rejects_sunday(
    tz: str, stamp: dt.datetime, sunday: dt.datetime
) -> None:
    cal = SessionCalendar(ZoneInfo(tz), {wd: ((T(9), T(15)),) for wd in range(5)}, frozenset(), {})
    inst = Instrument("X", "X", InstrumentKind.SPOT, "X", "USDT", 0.001, 0.001, 5.0, 0.01, 0.0, 0.0)
    check = ParquetFeed._check_sessions  # pyright: ignore[reportPrivateUsage]
    check(inst, pl.DataFrame({"ts": [stamp]}), "1d", cal)  # Monday: accepted
    with pytest.raises(DataError, match="outside the calendar"):
        check(inst, pl.DataFrame({"ts": [sunday]}), "1d", cal)


# --- sessions that cross midnight (T121) ---

IST = ZoneInfo("Asia/Kolkata")  # UTC+5:30
EVENING = (T(18), T(2))


def _evening(holidays: frozenset[dt.date] = frozenset()) -> SessionCalendar:
    return SessionCalendar(IST, {wd: (EVENING,) for wd in range(5)}, holidays, {})


def _ist(day: int, hour: int, minute: int = 0) -> dt.datetime:
    """A January 2025 Kolkata wall time as UTC; the 3rd is a Friday."""
    return dt.datetime(2025, 1, day, hour, minute, tzinfo=IST).astimezone(dt.UTC)


def test_a_crossing_session_belongs_to_the_day_it_opens() -> None:
    cal = _evening()
    fri = D(2025, 1, 3)
    assert cal.sessions(fri) == [(_utc(2025, 1, 3, 12, 30), _utc(2025, 1, 3, 20, 30))]
    cache: dict[dt.date, list[tuple[dt.datetime, dt.datetime]]] = {}
    for ts in (_ist(3, 18), _ist(3, 23, 30), _ist(4, 1, 30)):
        assert bar_day(cal, ts, "30m") == fri
        assert bar_day(cal, ts, "30m", cache) == fri
    # the close, Saturday evening, and Monday's small hours (Sunday has no session)
    for ts in (_ist(4, 2), _ist(4, 18), _ist(6, 1)):
        assert bar_day(cal, ts, "30m") is None
        assert bar_day(cal, ts, "30m", cache) is None


def test_a_holiday_drops_the_parts_that_open_on_it() -> None:
    cal = _evening(frozenset({D(2025, 1, 3)}))
    assert cal.sessions(D(2025, 1, 3)) == []
    assert bar_day(cal, _ist(4, 1, 30), "30m") is None
    assert bar_day(cal, _ist(3, 1), "30m") == D(2025, 1, 2)  # Thursday's tail still trades


def test_a_close_at_midnight_ends_the_next_date() -> None:
    cal = SessionCalendar(IST, {4: ((T(18), T(0)),)}, frozenset(), {})
    assert cal.sessions(D(2025, 1, 3)) == [(_utc(2025, 1, 3, 12, 30), _utc(2025, 1, 3, 18, 30))]
    assert bar_day(cal, _ist(3, 23, 30), "30m") == D(2025, 1, 3)
    assert bar_day(cal, _ist(4, 0), "30m") is None


@pytest.mark.parametrize(
    "weekly",
    [
        {0: (EVENING,), 1: (EVENING, (T(1), T(5)))},  # into one of Tuesday's two parts
        {0: (EVENING, (T(20), T(21)))},  # inside the crossing part of its own day
        {0: (EVENING,), 1: ((T(1), T(5)),)},
        {6: (EVENING,), 0: ((T(1), T(5)),)},  # Sunday into Monday
    ],
)
def test_overlapping_crossing_parts_are_config_errors(
    weekly: dict[int, tuple[tuple[dt.time, dt.time], ...]],
) -> None:
    with pytest.raises(ConfigError, match="overlap"):
        SessionCalendar(IST, weekly, frozenset(), {})


def test_crossing_parts_may_touch() -> None:
    parts = ((T(9), T(17)), EVENING)
    SessionCalendar(IST, {0: parts, 1: parts}, frozenset(), {})
    SessionCalendar(IST, {6: (EVENING,), 0: ((T(2), T(5)),)}, frozenset(), {})


def test_half_days_are_checked_against_their_neighbours() -> None:
    wed = D(2025, 1, 8)
    week = {wd: (EVENING,) for wd in range(5)}
    days = {wd: ((T(9), T(17)),) for wd in range(5)}
    with pytest.raises(ConfigError, match="overlap"):  # Tuesday's tail into the half day
        SessionCalendar(IST, week, frozenset(), {wed: ((T(1), T(5)),)})
    with pytest.raises(ConfigError, match="overlap"):  # the half day's tail into Thursday
        SessionCalendar(IST, days, frozenset(), {wed: ((T(23), T(10)),)})
    with pytest.raises(ConfigError, match="overlap"):  # half day into half day
        SessionCalendar(IST, {}, frozenset(), {wed: (EVENING,), D(2025, 1, 9): ((T(1), T(5)),)})
    SessionCalendar(IST, week, frozenset(), {wed: ((T(2), T(5)),)})  # touching
    SessionCalendar(IST, days, frozenset(), {wed: ((T(23), T(9)),)})
    # a holiday has no parts, so nothing runs into the half day
    SessionCalendar(IST, week, frozenset({D(2025, 1, 7)}), {wed: ((T(1), T(5)),)})


@pytest.mark.parametrize(
    ("sat", "open_", "close", "hours"),
    [
        (D(2025, 3, 8), _utc(2025, 3, 8, 23), _utc(2025, 3, 9, 8), 9),  # spring forward
        (D(2025, 11, 1), _utc(2025, 11, 1, 22), _utc(2025, 11, 2, 9), 11),  # fall back
    ],
)
def test_crossing_session_over_a_dst_change(
    sat: dt.date, open_: dt.datetime, close: dt.datetime, hours: int
) -> None:
    cal = SessionCalendar(NY, {5: ((T(18), T(4)),)}, frozenset(), {})
    assert cal.sessions(sat) == [(open_, close)]
    assert close - open_ == dt.timedelta(hours=hours)
    assert bar_day(cal, close - dt.timedelta(hours=1), "1h") == sat
    assert bar_day(cal, close, "1h") is None


def test_a_tail_closing_in_a_dst_gap_yields_to_the_next_day() -> None:
    # 02:30 does not exist on 9 March: fold=0 puts the close at 07:30 UTC, after Sunday's 03:00
    # EDT open (07:00 UTC)
    cal = SessionCalendar(NY, {5: ((T(22), T(2, 30)),), 6: ((T(3), T(5)),)}, frozenset(), {})
    assert bar_day(cal, _utc(2025, 3, 9, 6, 45), "15m") == D(2025, 3, 8)
    assert bar_day(cal, _utc(2025, 3, 9, 7, 15), "15m") == D(2025, 3, 9)


def test_periods_per_year_counts_the_true_length() -> None:
    days = 5 * 365.2425 / 7
    assert _evening().periods_per_year("1h") == pytest.approx(days * 8, abs=1e-9)
    assert _evening().periods_per_year("1d") == pytest.approx(days, abs=1e-9)


def test_daily_points_take_the_last_bar_after_midnight() -> None:
    # Thursday and Friday sessions, hourly bars 13:00 .. 20:00 UTC (the last is 01:30 local)
    ts = [_utc(2025, 1, d, h) for d in (2, 3) for h in range(13, 21)]
    assert daily_points(ts, "1h", _evening()) == [0, 7, 15]


def test_window_covers_a_tail_from_the_day_before() -> None:
    utc = ["run.start=2025-01-07", "run.end=2025-01-07", "market.calendar.tz=UTC"]
    utc.append('market.calendar.sessions=["18:00-02:00"]')
    cfg = load_config(None, ["run.strategy=buy_hold", "run.timeframe=1h", *utc])
    ts = [_utc(2025, 1, 7, h) for h in (0, 1, 18, 19, 20, 21, 22, 23)]
    assert not _window_short(cfg, ts)
    assert _window_short(cfg, ts[1:])
    assert _window_short(cfg, ts[2:])
    assert _window_short(cfg, ts[:-1])


def test_window_covers_a_session_that_opened_two_local_dates_before() -> None:
    # UTC-12: Sunday's 23:00-22:00 session ends Tuesday 10:00 UTC
    sets = ["run.start=2025-01-07", "run.end=2025-01-07", "market.calendar.tz=Etc/GMT+12"]
    sets.append('market.calendar.sessions=["23:00-22:00"]')
    sets.append('market.calendar.weekdays=["mon","tue","wed","thu","fri","sat","sun"]')
    cfg = load_config(None, ["run.strategy=buy_hold", "run.timeframe=1h", *sets])
    ts = [_utc(2025, 1, 7, h) for h in range(24) if h != 10]
    assert not _window_short(cfg, ts)
    assert _window_short(cfg, ts[10:])


def test_window_at_the_first_dates_does_not_overflow() -> None:
    sets = ["run.start=0001-01-02", "run.end=0001-01-02", "market.calendar.tz=UTC"]
    sets.append('market.calendar.sessions=["09:30-16:00"]')
    assert not _short(sets, range(10, 16), (1, 1, 2))
    assert _short(sets, range(11, 16), (1, 1, 2))


def test_window_at_the_last_dates_does_not_overflow() -> None:
    sets = ["run.start=9999-12-28", "run.end=9999-12-30", "market.calendar.tz=UTC"]
    sets.append('market.calendar.sessions=["18:00-02:00"]')
    cfg = load_config(None, ["run.strategy=buy_hold", "run.timeframe=1h", *sets])
    ts = [_utc(9999, 12, d, h) for d in (28, 29, 30) for h in (0, 1, 18, 19, 20, 21, 22, 23)]
    assert not _window_short(cfg, ts)
    assert _window_short(cfg, ts[1:])


def test_tail_over_a_skipped_local_date() -> None:
    # Apia skipped 2011-12-30 (UTC-10 -> UTC+14 at 10:00 UTC): Thursday 29's 18:00-02:00 session
    # is 04:00-12:00 UTC on the 30th, and from 10:00 UTC the local date is already the 31st.
    apia = SessionCalendar(ZoneInfo("Pacific/Apia"), {3: ((T(18), T(2)),)}, frozenset(), {})
    days = [bar_day(apia, _utc(2011, 12, 30, h), "1h") for h in (3, 4, 9, 10, 11, 12)]
    thu = D(2011, 12, 29)
    assert days == [None, thu, thu, thu, thu, None]


def test_bar_day_on_the_first_dates() -> None:
    cal = SessionCalendar(ZoneInfo("UTC"), {0: ((T(9), T(17)),)}, frozenset(), {})
    assert bar_day(cal, _utc(1, 1, 1, 10), "1h") == D(1, 1, 1)  # a Monday
    assert bar_day(cal, _utc(1, 1, 1, 8), "1h") is None
    assert bar_day(cal, _utc(1, 1, 2, 10), "1h") is None


def test_window_ends_with_a_tail_that_outlasts_the_next_session() -> None:
    # New York, clocks forward on 2025-03-09: Saturday's 22:00-02:30 is 03:00-07:30 UTC and
    # Sunday's 03:00-03:15 is 07:00-07:15 UTC, so the last 15m bar is the tail's, at 07:15.
    sets = ["run.start=2025-03-09", "run.end=2025-03-09", "run.timeframe=15m"]
    sets += ["market.calendar.tz=America/New_York", 'market.calendar.sessions=["09:30-16:00"]']
    sets.append(
        'market.calendar.half_days={"2025-03-08"=["22:00-02:30"],"2025-03-09"=["03:00-03:15"]}'
    )
    cfg = load_config(None, ["run.strategy=buy_hold", *sets])
    ts = [_utc(2025, 3, 9, 3) + k * dt.timedelta(minutes=15) for k in range(18)]  # .. 07:15
    assert not _window_short(cfg, ts)
    assert _window_short(cfg, ts[:-1])
