import pickle
from datetime import UTC, datetime

import pytest

from bt.core.errors import TimezoneError
from bt.core.events import EquitySnapshot, EventLog
from bt.core.tax import TaxEvent, fiscal_year, fiscal_year_end


def test_fiscal_year_boundaries() -> None:
    assert fiscal_year(datetime(2025, 3, 31, 18, 29, 59, tzinfo=UTC)) == 2024
    assert fiscal_year(datetime(2025, 3, 31, 18, 30, 0, tzinfo=UTC)) == 2025
    assert fiscal_year(datetime(2024, 4, 1, tzinfo=UTC)) == 2024
    assert fiscal_year(datetime(2024, 1, 15, tzinfo=UTC)) == 2023


def test_fiscal_year_end() -> None:
    assert fiscal_year_end(2024) == datetime(2025, 3, 31, 18, 30, tzinfo=UTC)
    assert fiscal_year(fiscal_year_end(2024)) == 2025


def test_naive_raises() -> None:
    with pytest.raises(TimezoneError):
        fiscal_year(datetime(2024, 4, 1))  # noqa: DTZ001
    with pytest.raises(TimezoneError):
        TaxEvent(datetime(2024, 4, 1), "X", "disposal", 1.0, 0.3)  # noqa: DTZ001


def test_tax_event_pickle_hash_default_fy() -> None:
    ev = TaxEvent(datetime(2024, 4, 1, tzinfo=UTC), "X", "disposal", 1.0, 0.3)
    assert ev.fy is None
    assert pickle.loads(pickle.dumps(ev, protocol=5)) == ev
    assert hash(ev) == hash(TaxEvent(ev.ts, "X", "disposal", 1.0, 0.3))


def test_event_log_taxes_in_order_and_snapshot_pickle() -> None:
    log = EventLog()
    t = datetime(2024, 4, 1, tzinfo=UTC)
    evs = [
        TaxEvent(t, "A", "disposal", 5.0, 1.56, 2024),
        TaxEvent(t, "A", "tds_withheld", 9.0, 0.09, 2024),
    ]
    for e in evs:
        log.record_tax(e)
    assert log.taxes() == tuple(evs)
    snap = EquitySnapshot(t, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, tds_held=0.5)
    assert pickle.loads(pickle.dumps(snap, protocol=5)) == snap
    assert isinstance(hash(snap), int)
