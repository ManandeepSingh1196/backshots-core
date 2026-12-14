"""Trading calendars (T110): sessions, DST, holidays, periods a year, config section."""

import datetime as dt
from typing import get_args
from zoneinfo import ZoneInfo

import pytest

from bt.analytics.metrics import daily_points
from bt.core.calendar import ALWAYS_OPEN, AlwaysOpen, SessionCalendar
from bt.core.errors import ConfigError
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
    for parts in (((T(9), T(12)), (T(11), T(15))), ((T(9), T(9)),), ((T(10), T(9)),)):
        with pytest.raises(ConfigError):
            SessionCalendar(NY, {0: parts}, frozenset(), {})
    with pytest.raises(ConfigError):
        SessionCalendar(NY, {0: ((T(9), T(10)),)}, frozenset(), {D(2025, 1, 1): ((T(9), T(8)),)})
    # touching parts are fine (half-open)
    SessionCalendar(NY, {0: ((T(9), T(10)), (T(10), T(11)))}, frozenset(), {})


def test_periods_per_year_always_open() -> None:
    assert AlwaysOpen().periods_per_year("1d") == 365.0
    assert AlwaysOpen().periods_per_year("1h") == 8760.0
    assert AlwaysOpen().periods_per_year("1m") == 525_600.0
    assert ALWAYS_OPEN.sessions(D(2025, 1, 1)) == [(_utc(2025, 1, 1), _utc(2025, 1, 2))]
    assert ALWAYS_OPEN.next_trading_day(D(2025, 12, 31)) == D(2026, 1, 1)


def test_periods_per_year_ny() -> None:
    # 5 weekdays x 365.2425 / 7 = 260.8875, less the one 2025 holiday on a weekday = 259.8875.
    days = 5 * 365.2425 / 7 - 1
    assert CAL.periods_per_year("1d") == pytest.approx(days, abs=1e-9)
    # 09:30-16:00 holds 6 whole 1h bars, 13 of 30m bars, 1 of 4h.
    assert CAL.periods_per_year("1h") == pytest.approx(days * 6, abs=1e-9)
    assert CAL.periods_per_year("30m") == pytest.approx(days * 13, abs=1e-9)
    assert CAL.periods_per_year("4h") == pytest.approx(days, abs=1e-9)


def test_daily_points_use_calendar_tz() -> None:
    ts = [_utc(2025, 1, 6, h) for h in (13, 14, 15)]  # closes 14:00, 15:00, 16:00 UTC
    assert daily_points(ts, "1h") == [0, 2]
    tokyo = SessionCalendar(ZoneInfo("Asia/Tokyo"), {}, frozenset(), {})  # 15:00 UTC is Tokyo 00:00
    assert daily_points(ts, "1h", tokyo) == [0, 1, 2]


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
        ['market.calendar.sessions=["16:00-09:30"]'],
        ['market.calendar.sessions=["09:00-12:00", "11:00-15:00"]'],
        ['market.calendar.sessions=["09:00-25:00"]'],
        ["market.calendar.sessions=[]"],
        ['market.calendar.weekdays=["mon", "funday"]'],
        ['market.calendar.weekdays=["mon", "mon"]'],
        ['market.calendar.holidays=["2025-02-30"]'],
        ['market.calendar.holidays=["not a date"]'],
        ['market.calendar.half_days={ "2025-13-01" = ["09:30-13:00"] }'],
        ['market.calendar.half_days={ "2025-11-28" = ["13:00-09:30"] }'],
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


def test_calendar_timeframes_mirror_the_data_layer() -> None:
    from bt.core import calendar as c
    from bt.data import validate as v

    assert dict(c.TIMEFRAME_DELTA) == dict(v.TIMEFRAME_DELTA)
    assert get_args(c.Timeframe) == get_args(v.Timeframe)
