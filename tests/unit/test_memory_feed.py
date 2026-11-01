"""MemoryFeed mirrors ParquetFeed's trailing_funding and tightened guard (T044)."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from bt.core.errors import LookAheadError
from bt.core.types import Bar, FundingEvent, Instrument, InstrumentKind
from bt.data.catalog import Catalog
from bt.data.feed import DataFeed, ParquetFeed
from bt.data.validate import FUNDING_SCHEMA, KLINE_SCHEMA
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
        FundingEvent("B-PERP", D(1, 4), 0.0),
        FundingEvent("A-PERP", D(1, 20), 0.0),
    ]
    bars = [bar(s, D(1)) for s in ("A-PERP", "B-PERP")]
    feed = MemoryFeed([A, B], bars, evs, bar_delta=timedelta(hours=8))
    list(feed.steps())
    got = [(e.ts, e.symbol) for e in feed.trailing_funding()]
    assert got == [(D(1, 4), "B-PERP"), (D(1, 8), "A-PERP"), (D(1, 8), "B-PERP")]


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


DAYS = (1, 2, 5)  # d3 and d4 are missing
STAMPS = [D(1), D(2), D(2, 8), D(5), D(5, 8), D(5, 16), D(6), D(6, 8)]


def _memory(tmp_path: Path) -> DataFeed:
    evs = [FundingEvent("AAAUSDT-PERP", t, 0.0001) for t in STAMPS]
    return MemoryFeed([perp("AAAUSDT-PERP")], [bar("AAAUSDT-PERP", D(d)) for d in DAYS], evs)


def _parquet(tmp_path: Path) -> DataFeed:
    c = Catalog(tmp_path)
    n = len(DAYS)
    kl = pl.DataFrame(
        {
            "ts": [D(d) for d in DAYS],
            "open": [100.0] * n,
            "high": [101.0] * n,
            "low": [99.0] * n,
            "close": [100.0] * n,
            "volume": [1.0] * n,
            "quote_volume": [100.0] * n,
            "trades": [1] * n,
        },
        schema=dict(KLINE_SCHEMA),
    )
    c.write_klines("perp", "1d", "AAAUSDT", kl, (), {}, D(9))
    fd = pl.DataFrame(
        {"ts": STAMPS, "rate": [0.0001] * len(STAMPS), "mark_price": [None] * len(STAMPS)},
        schema=dict(FUNDING_SCHEMA),
    )
    c.write_funding("AAAUSDT", fd, (), {}, D(9))
    inst = Instrument(
        "AAAUSDT-PERP",
        "AAAUSDT",
        InstrumentKind.PERP,
        "AAA",
        "USDT",
        0.0,
        0.001,
        0.0,
        0.01,
        0.001,
        0.001,
        5.0,
    )
    return ParquetFeed(c, [inst], "1d", D(1), D(7))


@pytest.mark.parametrize("build", [_memory, _parquet])
def test_both_feeds_trailing_and_guard(build: Callable[[Path], DataFeed], tmp_path: Path) -> None:
    feed = build(tmp_path)
    sym = "AAAUSDT-PERP"
    with pytest.raises(LookAheadError):
        feed.trailing_funding()
    with pytest.raises(LookAheadError):
        feed.funding_history(sym, D(1), 10)
    it = feed.steps()
    next(it)
    next(it)
    assert feed.funding_history(sym, D(3) - timedelta(microseconds=1), 10)
    with pytest.raises(LookAheadError):
        feed.funding_history(sym, D(3), 10)
    with pytest.raises(LookAheadError):
        feed.history(sym, D(3), 10)
    step5 = next(it)
    assert [e.ts for e in step5.funding] == [D(2, 8), D(5)]
    with pytest.raises(LookAheadError):
        feed.trailing_funding()
    assert list(it) == []
    assert [e.ts for e in feed.trailing_funding()] == [D(5, 8), D(5, 16), D(6)]
    assert max(e.ts for e in feed.funding_history(sym, D(30), 100)) == D(5)
