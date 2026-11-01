"""MemoryFeed mirrors ParquetFeed's trailing_funding and tightened guard (T044)."""

from datetime import UTC, datetime, timedelta

import pytest

from bt.core.errors import LookAheadError
from bt.core.types import Bar, FundingEvent, Instrument, InstrumentKind
from tests.support.memory_feed import MemoryFeed


def D(day: int, hour: int = 0) -> datetime:  # noqa: N802
    return datetime(2024, 1, day, hour, tzinfo=UTC)


def perp(sym: str) -> Instrument:
    return Instrument(
        sym, sym, InstrumentKind.PERP, sym[:3], "USDT", 0.0, 0.001, 0.0, 0.01, 0.001, 0.001, 5.0
    )


def bar(sym: str, ts: datetime) -> Bar:
    return Bar(sym, ts, 100.0, 101.0, 99.0, 100.0, 1.0, 100.0)


A, B = perp("A-PERP"), perp("B-PERP")


def test_trailing_and_history_cut() -> None:
    evs = [FundingEvent("A-PERP", D(d, h), 0.0001) for d in (1, 2, 3, 4) for h in (0, 8, 16)]
    feed = MemoryFeed([A], [bar("A-PERP", D(d)) for d in (1, 2, 3)], evs)
    with pytest.raises(LookAheadError):
        feed.trailing_funding()
    it = feed.steps()
    for step in it:
        if step.ts == D(3):
            with pytest.raises(LookAheadError):
                feed.trailing_funding()
    assert [e.ts for e in feed.trailing_funding()] == [D(3, 8), D(3, 16), D(4)]
    assert feed.trailing_funding() == feed.trailing_funding()
    assert max(e.ts for e in feed.funding_history("A-PERP", D(9), 100)) == D(3)


def test_trailing_ordered_by_ts_symbol_and_bar_delta() -> None:
    evs = [
        FundingEvent("B-PERP", D(1, 8), 0.0),
        FundingEvent("A-PERP", D(1, 8), 0.0),
        FundingEvent("A-PERP", D(1, 4), 0.0),
        FundingEvent("A-PERP", D(1, 20), 0.0),
    ]
    bars = [bar(s, D(1)) for s in ("A-PERP", "B-PERP")]
    feed = MemoryFeed([A, B], bars, evs, bar_delta=timedelta(hours=8))
    list(feed.steps())
    got = [(e.ts, e.symbol) for e in feed.trailing_funding()]
    assert got == [(D(1, 4), "A-PERP"), (D(1, 8), "A-PERP"), (D(1, 8), "B-PERP")]


def test_guard_after_gap() -> None:
    feed = MemoryFeed([A], [bar("A-PERP", D(d)) for d in (1, 2, 5)])
    with pytest.raises(LookAheadError):
        feed.history("A-PERP", D(1), 10)
    it = feed.steps()
    next(it)
    next(it)
    assert len(feed.history("A-PERP", D(3) - timedelta(microseconds=1), 10).ts) == 2
    assert feed.funding_history("A-PERP", D(3) - timedelta(microseconds=1), 10) == ()
    with pytest.raises(LookAheadError):
        feed.history("A-PERP", D(3), 10)
    with pytest.raises(LookAheadError):
        feed.funding_history("A-PERP", D(3), 10)
    list(it)
    assert len(feed.history("A-PERP", D(30), 10).ts) == 3
