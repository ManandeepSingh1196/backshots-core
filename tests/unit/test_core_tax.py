import pickle
from datetime import UTC, datetime, timedelta

import pytest

from bt.core.errors import ConfigError, TimezoneError
from bt.core.events import EquitySnapshot, EventLog
from bt.core.tax import TaxEvent, TaxYear

_US = timedelta(microseconds=1)


def _check_boundary(ty: TaxYear, start: datetime, year: int) -> None:
    """`start` is the first instant of tax year `year`: one microsecond earlier is the year
    before, `end_of` is the first instant of the next one."""
    assert ty.year_of(start - _US) == year - 1
    assert ty.year_of(start) == year
    assert ty.year_of(start + _US) == year
    assert ty.end_of(year - 1) == start
    assert ty.year_of(ty.end_of(year)) == year + 1
    assert ty.year_of(ty.end_of(year) - _US) == year


def test_tax_year_calendar_utc_boundaries() -> None:
    ty = TaxYear()
    assert (ty.start_month, ty.start_day, ty.tz) == (1, 1, "UTC")
    assert ty.starts_on_january_first
    _check_boundary(ty, datetime(2025, 1, 1, tzinfo=UTC), 2025)
    assert ty.end_of(2024) == datetime(2025, 1, 1, tzinfo=UTC)


def test_tax_year_april_kolkata_boundaries() -> None:
    ty = TaxYear(4, 1, "Asia/Kolkata")
    assert not ty.starts_on_january_first
    start = datetime(2025, 3, 31, 18, 30, tzinfo=UTC)  # 1 April 00:00 at UTC+05:30
    _check_boundary(ty, start, 2025)
    assert ty.end_of(2024) == start
    assert ty.year_of(datetime(2024, 1, 15, tzinfo=UTC)) == 2023
    assert ty.year_of(datetime(2024, 4, 1, tzinfo=UTC)) == 2024


def test_tax_year_july_sydney_boundaries_across_dst() -> None:
    ty = TaxYear(7, 1, "Australia/Sydney")  # 1 July is AEST, UTC+10 (DST ends in April)
    start = datetime(2024, 6, 30, 14, 0, tzinfo=UTC)
    _check_boundary(ty, start, 2024)
    assert ty.end_of(2023) == start
    # the January half of the same tax year is in DST (UTC+11), the year does not change
    assert ty.year_of(datetime(2025, 1, 15, tzinfo=UTC)) == 2024
    assert ty.year_of(datetime(2025, 6, 30, 13, 59, 59, tzinfo=UTC)) == 2024
    assert ty.year_of(datetime(2025, 6, 30, 14, 0, tzinfo=UTC)) == 2025


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ((13, 1, "UTC"), "not a valid date"),
        ((0, 1, "UTC"), "not a valid date"),
        ((4, 31, "UTC"), "not a valid date"),
        ((2, 29, "UTC"), "not a valid date"),
        ((1, 1, "Mars/Olympus"), "IANA"),
        ((1, 1, ""), "IANA"),
    ],
)
def test_tax_year_invalid_settings_raise_config_error(
    args: tuple[int, int, str], match: str
) -> None:
    with pytest.raises(ConfigError, match=match):
        TaxYear(*args)


@pytest.mark.parametrize("tz", [None, 5, b"UTC"])
def test_tax_year_non_string_tz_is_a_config_error(tz: object) -> None:
    with pytest.raises(ConfigError, match="time zone"):
        TaxYear(1, 1, tz)  # type: ignore[arg-type]


def test_tax_year_naive_raises() -> None:
    with pytest.raises(TimezoneError):
        TaxYear().year_of(datetime(2024, 4, 1))  # noqa: DTZ001


def test_naive_raises() -> None:
    with pytest.raises(TimezoneError):
        TaxEvent(datetime(2024, 4, 1), "X", "disposal", 1.0, 0.3)  # noqa: DTZ001


def test_tax_event_pickle_hash_default_tax_year() -> None:
    ev = TaxEvent(datetime(2024, 4, 1, tzinfo=UTC), "X", "disposal", 1.0, 0.3)
    assert ev.tax_year is None
    assert pickle.loads(pickle.dumps(ev, protocol=5)) == ev
    assert hash(ev) == hash(TaxEvent(ev.ts, "X", "disposal", 1.0, 0.3))


def test_event_log_taxes_in_order_and_snapshot_pickle() -> None:
    log = EventLog()
    t = datetime(2024, 4, 1, tzinfo=UTC)
    evs = [
        TaxEvent(t, "A", "disposal", 5.0, 1.56, 2024),
        TaxEvent(t, "A", "withheld", 9.0, 0.09, 2024),
    ]
    for e in evs:
        log.record_tax(e)
    assert log.taxes() == tuple(evs)
    snap = EquitySnapshot(t, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, withheld_held=0.5)
    assert pickle.loads(pickle.dumps(snap, protocol=5)) == snap
    assert isinstance(hash(snap), int)
