"""Tests for bt.data.feed (ParquetFeed and its look-ahead guard)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from bt.core.errors import DataError, InvariantError, LookAheadError, TimezoneError
from bt.core.types import Instrument, InstrumentKind
from bt.data.catalog import Catalog
from bt.data.feed import DataFeed, ParquetFeed
from bt.data.validate import FUNDING_SCHEMA, KLINE_SCHEMA, Market, Timeframe

T0 = datetime(2024, 3, 10, tzinfo=UTC)
NAIVE = datetime(2024, 1, 5)  # noqa: DTZ001


def D(day: int, hour: int = 0) -> datetime:  # noqa: N802
    return datetime(2024, 1, day, hour, tzinfo=UTC)


def inst(venue: str, kind: InstrumentKind = InstrumentKind.SPOT) -> Instrument:
    symbol = venue if kind is InstrumentKind.SPOT else f"{venue}-PERP"
    lev = 1.0 if kind is InstrumentKind.SPOT else 5.0
    return Instrument(
        symbol, venue, kind, venue[:3], "USDT", 0.0, 0.001, 0.0, 0.01, 0.001, 0.001, lev
    )


AAA = inst("AAAUSDT")
BBB = inst("BBBUSDT")
AAA_PERP = inst("AAAUSDT", InstrumentKind.PERP)


def klines(first_close: float, days: range, skip: tuple[int, ...] = ()) -> pl.DataFrame:
    days_kept = [d for d in days if d not in skip]
    closes = [first_close + (d - days.start) for d in days_kept]
    n = len(days_kept)
    return pl.DataFrame(
        {
            "ts": [D(d) for d in days_kept],
            "open": closes,
            "high": [c + 1 for c in closes],
            "low": [c - 1 for c in closes],
            "close": closes,
            "volume": [10.0] * n,
            "quote_volume": [1000.0] * n,
            "trades": [5] * n,
        },
        schema=dict(KLINE_SCHEMA),
    )


def funding(n: int = 15) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ts": [D(1) + timedelta(hours=8 * i) for i in range(n)],
            "rate": [0.0001] * n,
            "mark_price": [None] * n,
        },
        schema=dict(FUNDING_SCHEMA),
    )


def put(cat: Catalog, market: Market, venue: str, df: pl.DataFrame) -> None:
    cat.write_klines(market, "1d", venue, df, (), {}, T0)


@pytest.fixture
def cat(tmp_path: Path) -> Catalog:
    c = Catalog(tmp_path)
    put(c, "spot", "AAAUSDT", klines(100.0, range(1, 7)))
    put(c, "spot", "BBBUSDT", klines(20.0, range(1, 7), skip=(3,)))
    return c


def make(cat: Catalog, start: int = 2, end: int = 6, warmup: int = 2) -> ParquetFeed:
    return ParquetFeed(cat, [AAA, BBB], "1d", D(start), D(end), warmup_bars=warmup)


def test_steps_and_missing_bar(cat: Catalog) -> None:
    steps = list(make(cat).steps())
    assert [s.ts for s in steps] == [D(2), D(3), D(4), D(5)]
    assert list(steps[1].bars) == ["AAAUSDT"]
    for s in (steps[0], steps[2], steps[3]):
        assert list(s.bars) == ["AAAUSDT", "BBBUSDT"]
    assert all(s.funding == () for s in steps)


def test_keys_sorted_regardless_of_input_order(cat: Catalog) -> None:
    feed = ParquetFeed(cat, [BBB, AAA], "1d", D(2), D(6))
    assert [i.symbol for i in feed.instruments()] == ["AAAUSDT", "BBBUSDT"]
    assert list(next(feed.steps()).bars) == ["AAAUSDT", "BBBUSDT"]


def test_guard_before_iterating(cat: Catalog) -> None:
    feed = make(cat)
    assert list(feed.history("AAAUSDT", D(1), 5).close) == [100.0]
    with pytest.raises(LookAheadError):
        feed.history("AAAUSDT", D(2), 5)


def test_guard_before_iterating_applies_even_after_steps_called(cat: Catalog) -> None:
    feed = make(cat)
    it = feed.steps()  # not advanced yet
    with pytest.raises(LookAheadError):
        feed.history("AAAUSDT", D(2), 5)
    next(it)


def test_guard_after_first_step(cat: Catalog) -> None:
    feed = make(cat)
    it = feed.steps()
    next(it)
    assert list(feed.history("AAAUSDT", D(2), 5).close) == [100.0, 101.0]
    with pytest.raises(LookAheadError, match="2024-01-03"):
        feed.history("AAAUSDT", D(3), 1)
    assert list(feed.history("BBBUSDT", D(2), 1).close) == [21.0]


def test_guard_boundary_is_exact(cat: Catalog) -> None:
    feed = make(cat)
    it = feed.steps()
    next(it)
    just_before = D(3) - timedelta(microseconds=1)
    assert list(feed.history("AAAUSDT", just_before, 1).close) == [101.0]
    with pytest.raises(LookAheadError):
        feed.history("AAAUSDT", D(3), 1)
    with pytest.raises(LookAheadError):
        feed.history("AAAUSDT", D(3) + timedelta(microseconds=1), 1)


def test_guard_message_has_end_and_next(cat: Catalog) -> None:
    feed = make(cat)
    next(feed.steps())
    with pytest.raises(LookAheadError) as e:
        feed.history("AAAUSDT", D(4), 1)
    assert D(4).isoformat() in str(e.value)
    assert D(3).isoformat() in str(e.value)


def test_guard_advances_with_missing_bar_step(cat: Catalog) -> None:
    feed = make(cat)
    it = feed.steps()
    next(it)
    next(it)  # step 01-03, BBB has no bar
    assert list(feed.history("BBBUSDT", D(3), 2).close) == [20.0, 21.0]
    with pytest.raises(LookAheadError):
        feed.history("BBBUSDT", D(4), 1)


def test_guard_on_every_step(cat: Catalog) -> None:
    feed = make(cat)
    steps = list(feed.steps())  # exhausted: no limit
    del steps
    feed = make(cat)
    it = feed.steps()
    all_ts = [D(2), D(3), D(4), D(5)]
    for i, step in enumerate(it):
        assert step.ts == all_ts[i]
        feed.history("AAAUSDT", step.ts, 1)
        if i + 1 < len(all_ts):
            with pytest.raises(LookAheadError):
                feed.history("AAAUSDT", all_ts[i + 1], 1)


def test_after_exhaustion_no_limit_and_end_row_never_loaded(cat: Catalog) -> None:
    feed = make(cat)
    list(feed.steps())
    h = feed.history("AAAUSDT", datetime(2030, 1, 1, tzinfo=UTC), 100)
    assert len(h.close) == 5  # 01-01 .. 01-05; 01-06 (== end) was never loaded
    assert h.close[-1] == pytest.approx(104.0, abs=1e-12)


def test_no_rows_at_or_after_end_loaded_even_when_not_exhausted(cat: Catalog) -> None:
    feed = make(cat, end=5)
    list(feed.steps())
    h = feed.history("AAAUSDT", datetime(2030, 1, 1, tzinfo=UTC), 100)
    assert h.close[-1] == pytest.approx(103.0, abs=1e-12)
    assert len(h.close) == 4


def test_history_arguments(cat: Catalog) -> None:
    feed = make(cat)
    list(feed.steps())
    end = D(5)
    assert len(feed.history("AAAUSDT", end, 0).close) == 0
    with pytest.raises(DataError):
        feed.history("AAAUSDT", end, -1)
    with pytest.raises(DataError):
        feed.history("AAAUSDT", end, True)
    with pytest.raises(DataError):
        feed.history("ZZZUSDT", end, 1)
    with pytest.raises(TimezoneError):
        feed.history("AAAUSDT", NAIVE, 1)
    with pytest.raises(DataError):
        feed.funding_history("AAAUSDT", end, -1)
    with pytest.raises(DataError):
        feed.funding_history("AAAUSDT", end, True)
    with pytest.raises(DataError):
        feed.funding_history("ZZZUSDT", end, 1)
    with pytest.raises(TimezoneError):
        feed.funding_history("AAAUSDT", NAIVE, 1)


def test_history_is_readonly_view(cat: Catalog) -> None:
    feed = make(cat)
    list(feed.steps())
    h = feed.history("AAAUSDT", D(5), 3)
    assert not h.close.flags.writeable
    again = feed.history("AAAUSDT", D(5), 3)
    assert list(again.close) == [102.0, 103.0, 104.0]
    for arr in (h.ts, h.open, h.high, h.low, h.close, h.volume):
        assert not arr.flags.writeable
        with pytest.raises(ValueError, match="WRITEABLE"):
            arr.flags.writeable = True  # a view of read-only storage cannot be re-enabled


def test_steps_once_checked_at_call_time(cat: Catalog) -> None:
    feed = make(cat)
    feed.steps()  # never iterated
    with pytest.raises(DataError):
        feed.steps()


def test_late_listing_symbol_is_allowed(cat: Catalog) -> None:
    # Replaces test_coverage_first_step: BBB has no bar at the first step (day 3) any more.
    feed = make(cat, start=3, warmup=0)
    steps = list(feed.steps())
    assert [s.ts for s in steps] == [D(3), D(4), D(5)]
    assert sorted(steps[0].bars) == ["AAAUSDT"]
    assert sorted(steps[1].bars) == ["AAAUSDT", "BBBUSDT"]
    assert feed.last_bar_ts("BBBUSDT") == D(5)


def test_early_delisting_symbol_is_allowed(tmp_path: Path) -> None:
    # Replaces test_coverage_last_step ("does not cover the window"): ending early is allowed.
    c = Catalog(tmp_path)
    put(c, "spot", "AAAUSDT", klines(100.0, range(1, 7), skip=(5,)))
    put(c, "spot", "BBBUSDT", klines(20.0, range(1, 7)))
    feed = make(c)
    steps = list(feed.steps())
    assert steps[-1].ts == D(5)
    assert sorted(steps[-1].bars) == ["BBBUSDT"]
    assert feed.last_bar_ts("AAAUSDT") == D(4)
    assert feed.last_bar_ts("BBBUSDT") == D(5)
    with pytest.raises(DataError):
        feed.last_bar_ts("ZZZUSDT")


def test_history_before_first_bar_is_empty(tmp_path: Path) -> None:
    c = Catalog(tmp_path)
    put(c, "spot", "AAAUSDT", klines(100.0, range(1, 7)))
    put(c, "spot", "BBBUSDT", klines(20.0, range(4, 7)))
    feed = make(c, start=2, warmup=2)
    it = feed.steps()
    next(it)  # day 2
    assert len(feed.history("BBBUSDT", D(2), 5).ts) == 0
    next(it)  # day 3
    assert len(feed.history("BBBUSDT", D(3), 5).ts) == 0
    assert len(feed.history("AAAUSDT", D(3), 5).ts) == 3
    next(it)  # day 4
    assert len(feed.history("BBBUSDT", D(4), 5).ts) == 1


def test_symbol_without_window_rows(tmp_path: Path) -> None:
    c = Catalog(tmp_path)
    put(c, "spot", "AAAUSDT", klines(100.0, range(1, 7)))
    put(c, "spot", "BBBUSDT", klines(20.0, range(1, 3)))
    with pytest.raises(DataError, match="BBBUSDT"):
        make(c, start=4)


def test_bad_arguments(cat: Catalog) -> None:
    with pytest.raises(DataError):
        make(cat, start=5, end=5)
    with pytest.raises(DataError):
        make(cat, start=6, end=2)
    with pytest.raises(DataError):
        make(cat, warmup=-1)
    with pytest.raises(DataError):
        ParquetFeed(cat, [AAA], "2h", D(2), D(6))  # pyright: ignore[reportArgumentType]
    with pytest.raises(DataError):
        ParquetFeed(cat, [AAA, AAA], "1d", D(2), D(6))
    with pytest.raises(DataError):
        ParquetFeed(cat, [], "1d", D(2), D(6))
    with pytest.raises(DataError):
        ParquetFeed(cat, [AAA], "1d", D(2), D(6), warmup_bars=True)
    with pytest.raises(TimezoneError):
        ParquetFeed(cat, [AAA], "1d", NAIVE, D(6))


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DataError):
        ParquetFeed(Catalog(tmp_path), [AAA], "1d", D(2), D(6))


def test_bad_row_becomes_data_error(cat: Catalog) -> None:
    class Bad(Catalog):
        def read_klines(
            self,
            market: Market,
            timeframe: Timeframe,
            symbol: str,
            *,
            start: datetime | None = None,
            end: datetime | None = None,
            warmup_bars: int = 0,
        ) -> pl.DataFrame:
            df = super().read_klines(
                market, timeframe, symbol, start=start, end=end, warmup_bars=warmup_bars
            )
            return df.with_columns(low=pl.col("open") + 1.0)

    bad = Bad(cat.root)
    with pytest.raises(DataError) as e:
        ParquetFeed(bad, [AAA], "1d", D(2), D(6))
    assert isinstance(e.value.__cause__, InvariantError)
    assert "AAAUSDT" in str(e.value)


def test_bad_warmup_row_also_rejected(cat: Catalog) -> None:
    class Bad(Catalog):
        def read_klines(
            self,
            market: Market,
            timeframe: Timeframe,
            symbol: str,
            *,
            start: datetime | None = None,
            end: datetime | None = None,
            warmup_bars: int = 0,
        ) -> pl.DataFrame:
            df = super().read_klines(
                market, timeframe, symbol, start=start, end=end, warmup_bars=warmup_bars
            )
            return df.with_columns(
                low=pl.when(pl.col("ts") == D(1))
                .then(pl.col("open") + 1.0)
                .otherwise(pl.col("low"))
            )

    with pytest.raises(DataError):
        ParquetFeed(Bad(cat.root), [AAA], "1d", D(2), D(6), warmup_bars=1)


@pytest.fixture
def perp_cat(tmp_path: Path) -> Catalog:
    c = Catalog(tmp_path)
    put(c, "perp", "AAAUSDT", klines(100.0, range(1, 7)))
    c.write_funding("AAAUSDT", funding(), (), {}, T0)
    return c


def test_perp_funding_per_step(perp_cat: Catalog) -> None:
    feed = ParquetFeed(perp_cat, [AAA_PERP], "1d", D(2), D(6))
    steps = list(feed.steps())
    assert [e.ts for e in steps[0].funding] == [D(2)]
    assert [e.ts for e in steps[1].funding] == [D(2, 8), D(2, 16), D(3)]
    assert [e.ts for e in steps[3].funding] == [D(4, 8), D(4, 16), D(5)]
    for s in steps:
        assert all(e.symbol == "AAAUSDT-PERP" for e in s.funding)
        assert all(b.symbol == "AAAUSDT-PERP" for b in s.bars.values())
        assert list(s.bars) == ["AAAUSDT-PERP"]
    assert steps[0].funding[0].rate == pytest.approx(0.0001, abs=1e-12)


def test_perp_funding_history_guarded(perp_cat: Catalog) -> None:
    feed = ParquetFeed(perp_cat, [AAA_PERP], "1d", D(2), D(6))
    with pytest.raises(LookAheadError):
        feed.funding_history("AAAUSDT-PERP", D(2), 10)
    it = feed.steps()
    next(it)
    got = feed.funding_history("AAAUSDT-PERP", D(2), 10)
    assert len(got) == 4
    assert got[-1].ts == D(2)
    assert len(feed.funding_history("AAAUSDT-PERP", D(2), 2)) == 2
    assert feed.funding_history("AAAUSDT-PERP", D(2), 0) == ()
    assert len(feed.funding_history("AAAUSDT-PERP", D(2, 8), 10)) == 5  # still before step 01-03
    with pytest.raises(LookAheadError):
        feed.funding_history("AAAUSDT-PERP", D(3), 10)


def test_funding_at_or_after_end_not_kept(perp_cat: Catalog) -> None:
    feed = ParquetFeed(perp_cat, [AAA_PERP], "1d", D(2), D(4))
    list(feed.steps())
    got = feed.funding_history("AAAUSDT-PERP", datetime(2030, 1, 1, tzinfo=UTC), 100)
    # last step is D(3): D(3,8) and D(3,16) are inside its bar, so they are trailing
    assert max(e.ts for e in got) == D(3)
    assert len(got) == 7  # 01-01T00:00 .. 01-03T00:00
    assert [e.ts for e in feed.trailing_funding()] == [D(3, 8), D(3, 16), D(4)]


def test_funding_before_start_not_delivered_in_steps(perp_cat: Catalog) -> None:
    feed = ParquetFeed(perp_cat, [AAA_PERP], "1d", D(3), D(5))
    first = next(feed.steps())
    assert [e.ts for e in first.funding] == [D(3)]


def test_spot_funding_history_empty(cat: Catalog) -> None:
    feed = make(cat)
    next(feed.steps())
    assert feed.funding_history("AAAUSDT", D(2), 10) == ()
    with pytest.raises(LookAheadError):
        feed.funding_history("AAAUSDT", D(3), 10)


def test_deterministic(perp_cat: Catalog) -> None:
    a = list(ParquetFeed(perp_cat, [AAA_PERP], "1d", D(2), D(6), 2).steps())
    b = list(ParquetFeed(perp_cat, [AAA_PERP], "1d", D(2), D(6), 2).steps())
    assert a == b


def test_satisfies_protocol(cat: Catalog) -> None:
    f: DataFeed = make(cat)
    assert len(f.instruments()) == 2


# --- T044: funding minute floor, trailing_funding, tightened guard ---

PERP = "AAAUSDT-PERP"
BBB_PERP = inst("BBBUSDT", InstrumentKind.PERP)


def fdf(stamps: list[datetime], rate: float = 0.0001) -> pl.DataFrame:
    n = len(stamps)
    return pl.DataFrame(
        {"ts": stamps, "rate": [rate] * n, "mark_price": [None] * n},
        schema=dict(FUNDING_SCHEMA),
    )


def eight_hourly(first_day: int, last_day: int) -> list[datetime]:
    out: list[datetime] = []
    for d in range(first_day, last_day + 1):
        out.extend(D(d, h) for h in (0, 8, 16))
    return out


def perp_feed(
    tmp_path: Path, stamps: list[datetime], start: int, end: int, skip: tuple[int, ...] = ()
) -> ParquetFeed:
    c = Catalog(tmp_path)
    put(c, "perp", "AAAUSDT", klines(100.0, range(1, 8), skip=skip))
    c.write_funding("AAAUSDT", fdf(stamps), (), {}, T0)
    return ParquetFeed(c, [AAA_PERP], "1d", D(start), D(end))


def test_funding_floored_to_minute_lands_in_its_step(tmp_path: Path) -> None:
    raw = D(2) + timedelta(milliseconds=1)
    feed = perp_feed(tmp_path, [D(1), raw, D(2, 8)], 1, 4)
    steps = list(feed.steps())
    assert [e.ts for e in steps[0].funding] == [D(1)]
    assert [e.ts for e in steps[1].funding] == [D(2)]
    assert [e.ts for e in steps[2].funding] == [D(2, 8)]
    assert Catalog(tmp_path).read_funding("AAAUSDT")["ts"].to_list()[1] == raw  # file untouched


def test_funding_floor_keeps_late_second_in_same_step(tmp_path: Path) -> None:
    raw = D(1, 7) + timedelta(minutes=59, seconds=59, milliseconds=999)
    feed = perp_feed(tmp_path, [raw], 1, 4)
    got = list(feed.steps())[1].funding  # (d1, d2] holds it
    assert [e.ts for e in got] == [D(1, 7) + timedelta(minutes=59)]


def test_funding_floor_collision_is_data_error(tmp_path: Path) -> None:
    # the validator rejects such a file, so write it behind the catalog's back
    c = Catalog(tmp_path)
    put(c, "perp", "AAAUSDT", klines(100.0, range(1, 8)))
    path = c.funding_path("AAAUSDT")
    path.parent.mkdir(parents=True, exist_ok=True)
    fdf([D(1), D(1, 8), D(1, 8) + timedelta(seconds=30)]).write_parquet(path)
    with pytest.raises(DataError, match="same minute"):
        ParquetFeed(c, [AAA_PERP], "1d", D(1), D(4))


def test_funding_window_exact_per_step(tmp_path: Path) -> None:
    feed = perp_feed(tmp_path, eight_hourly(1, 4), 1, 4)
    steps = list(feed.steps())
    assert [e.ts for e in steps[0].funding] == [D(1)]
    assert [e.ts for e in steps[1].funding] == [D(1, 8), D(1, 16), D(2)]


def test_funding_4h_bars(tmp_path: Path) -> None:
    c = Catalog(tmp_path)
    bar_ts = [D(1) + timedelta(hours=4 * i) for i in range(6)]
    df = (
        klines(100.0, range(1, 7))
        .head(6)
        .with_columns(pl.Series("ts", bar_ts, dtype=pl.Datetime("us", "UTC")))
    )
    c.write_klines("perp", "4h", "AAAUSDT", df, (), {}, T0)
    c.write_funding("AAAUSDT", fdf([D(1), D(1, 8), D(1, 10), D(1, 16)]), (), {}, T0)
    feed = ParquetFeed(c, [AAA_PERP], "4h", D(1), D(2))
    by_ts = {s.ts: [e.ts for e in s.funding] for s in feed.steps()}
    assert by_ts[D(1, 8)] == [D(1, 8)]
    assert by_ts[D(1, 12)] == [D(1, 10)]
    assert by_ts[D(1, 4)] == []


def trailing_feed(tmp_path: Path) -> ParquetFeed:
    stamps = [*eight_hourly(1, 3), D(4), D(4, 8)]
    return perp_feed(tmp_path, stamps, 1, 4)  # last step d3, end = d4


def test_trailing_funding_contents_and_history_cut(tmp_path: Path) -> None:
    feed = trailing_feed(tmp_path)
    list(feed.steps())
    assert [e.ts for e in feed.trailing_funding()] == [D(3, 8), D(3, 16), D(4)]
    assert feed.trailing_funding() == feed.trailing_funding()
    for end in (D(3), D(4), D(5), datetime(2030, 1, 1, tzinfo=UTC)):
        got = feed.funding_history(PERP, end, 100)
        assert max(e.ts for e in got) == D(3)


def test_trailing_funding_drops_events_past_one_bar(tmp_path: Path) -> None:
    stamps = [*eight_hourly(1, 3), D(4), D(4, 8), D(5)]
    feed = perp_feed(tmp_path, stamps, 1, 6, skip=(4, 5, 6, 7))  # last step d3, end far later
    list(feed.steps())
    assert [e.ts for e in feed.trailing_funding()] == [D(3, 8), D(3, 16), D(4)]
    assert max(e.ts for e in feed.funding_history(PERP, D(30), 100)) == D(3)


def test_trailing_funding_guard(tmp_path: Path) -> None:
    feed = trailing_feed(tmp_path)
    with pytest.raises(LookAheadError):
        feed.trailing_funding()
    it = feed.steps()
    with pytest.raises(LookAheadError):
        feed.trailing_funding()
    for step in it:
        if step.ts == D(3):
            with pytest.raises(LookAheadError):  # last step held, iterator not finished
                feed.trailing_funding()
    assert len(feed.trailing_funding()) == 3


def test_trailing_funding_two_symbols_ordered(tmp_path: Path) -> None:
    c = Catalog(tmp_path)
    for v in ("AAAUSDT", "BBBUSDT"):
        put(c, "perp", v, klines(100.0, range(1, 7)))
    c.write_funding("AAAUSDT", fdf([D(1), D(3, 8), D(3, 16)]), (), {}, T0)
    c.write_funding("BBBUSDT", fdf([D(1), D(3, 8), D(3, 12)]), (), {}, T0)
    feed = ParquetFeed(c, [AAA_PERP, BBB_PERP], "1d", D(1), D(4))
    list(feed.steps())
    got = [(e.ts, e.symbol) for e in feed.trailing_funding()]
    assert got == sorted(got)
    assert len(got) == 4
    assert got[0] == (D(3, 8), "AAAUSDT-PERP")
    assert got[1] == (D(3, 8), "BBBUSDT-PERP")


def test_spot_trailing_funding_empty(cat: Catalog) -> None:
    feed = make(cat)
    with pytest.raises(LookAheadError):
        feed.trailing_funding()
    list(feed.steps())
    assert feed.trailing_funding() == ()


def test_guard_limited_to_one_bar_after_gap(cat: Catalog, tmp_path: Path) -> None:
    c = Catalog(tmp_path)
    put(c, "spot", "AAAUSDT", klines(100.0, range(1, 7), skip=(3, 4)))
    feed = ParquetFeed(c, [AAA], "1d", D(1), D(6))
    it = feed.steps()
    with pytest.raises(LookAheadError):
        feed.history("AAAUSDT", D(1), 10)
    next(it)
    next(it)
    edge = D(2) + timedelta(days=1) - timedelta(microseconds=1)
    assert len(feed.history("AAAUSDT", edge, 10).ts) == 2
    with pytest.raises(LookAheadError):
        feed.history("AAAUSDT", D(3), 10)
    next(it)
    assert len(feed.history("AAAUSDT", D(5), 10).ts) == 3  # last step: no limit
    list(it)
    assert len(feed.history("AAAUSDT", D(30), 10).ts) == 3


def test_guard_limited_funding_history_after_gap(tmp_path: Path) -> None:
    feed = perp_feed(tmp_path, eight_hourly(1, 6), 1, 6, skip=(3, 4))
    it = feed.steps()
    next(it)
    next(it)
    edge = D(3) - timedelta(microseconds=1)
    assert feed.funding_history(PERP, edge, 100)
    with pytest.raises(LookAheadError):
        feed.funding_history(PERP, D(3), 10)


def test_feed_reads_only_the_window(cat: Catalog) -> None:
    """The feed asks the catalog for [start, end) plus warmup, and never holds later bars."""
    seen: list[pl.DataFrame] = []

    class Spy(Catalog):
        def read_klines(
            self,
            market: Market,
            timeframe: Timeframe,
            symbol: str,
            *,
            start: datetime | None = None,
            end: datetime | None = None,
            warmup_bars: int = 0,
        ) -> pl.DataFrame:
            assert (start, end, warmup_bars) == (D(3), D(6), 2)
            df = super().read_klines(
                market, timeframe, symbol, start=start, end=end, warmup_bars=warmup_bars
            )
            seen.append(df)
            return df

    feed = ParquetFeed(Spy(cat.root), [AAA], "1d", D(3), D(6), warmup_bars=2)
    assert [df["ts"].to_list() for df in seen] == [[D(1), D(2), D(3), D(4), D(5)]]
    assert [s.ts for s in feed.steps()] == [D(3), D(4), D(5)]


def test_unsorted_catalog_ts_is_a_data_error(cat: Catalog) -> None:
    class Shuffled(Catalog):
        def read_klines(
            self,
            market: Market,
            timeframe: Timeframe,
            symbol: str,
            *,
            start: datetime | None = None,
            end: datetime | None = None,
            warmup_bars: int = 0,
        ) -> pl.DataFrame:
            return super().read_klines(market, timeframe, symbol).reverse()

    with pytest.raises(DataError):
        ParquetFeed(Shuffled(cat.root), [AAA], "1d", D(2), D(6))


# ------------------------------------------------------------------ signals + open interest

PERP_A = inst("AAAUSDT", InstrumentKind.PERP)
MIN = timedelta(minutes=1)


def hourly_klines(first: datetime, n: int, minutes: int = 60) -> pl.DataFrame:
    step = timedelta(minutes=minutes)
    closes = [100.0 + i for i in range(n)]
    return pl.DataFrame(
        {
            "ts": [first + step * i for i in range(n)],
            "open": closes,
            "high": [c + 1 for c in closes],
            "low": [c - 1 for c in closes],
            "close": closes,
            "volume": [10.0] * n,
            "quote_volume": [1000.0] * n,
            "trades": [5] * n,
        },
        schema=dict(KLINE_SCHEMA),
    )


def put_metrics(cat: Catalog, venue: str, stamps: list[datetime]) -> None:
    from bt.data.catalog import ManifestEntry

    df = pl.DataFrame(
        {
            "ts": stamps,
            "open_interest": [float(i) + 1.0 for i in range(len(stamps))],
            "open_interest_value": [(float(i) + 1.0) * 10 for i in range(len(stamps))],
        },
        schema={
            "ts": pl.Datetime("us", "UTC"),
            "open_interest": pl.Float64(),
            "open_interest_value": pl.Float64(),
        },
    )
    entry = ManifestEntry("", (), {}, 0, stamps[0], stamps[-1], T0, "")
    cat.write_metrics(venue, df, entry)


def samples(first: datetime, last: datetime, every: int = 5) -> list[datetime]:
    out: list[datetime] = []
    t = first
    while t <= last:
        out.append(t)
        t += timedelta(minutes=every)
    return out


def at_h(h: int, m: int = 0) -> datetime:
    return datetime(2024, 1, 1, h, m, tzinfo=UTC)


def signal_feed(tmp_path: Path, tf: Timeframe = "1d") -> ParquetFeed:
    c = Catalog(tmp_path)
    put(c, "spot", "AAAUSDT", klines(100.0, range(1, 8)))
    put(c, "perp", "AAAUSDT", klines(200.0, range(1, 8)))
    c.write_funding("AAAUSDT", fdf(eight_hourly(1, 8)), (), {}, T0)
    return ParquetFeed(c, [AAA], tf, D(3), D(7), warmup_bars=2, signals=[PERP_A])


def test_signals_not_in_steps_or_instruments(tmp_path: Path) -> None:
    feed = signal_feed(tmp_path)
    assert [i.symbol for i in feed.instruments()] == ["AAAUSDT"]
    assert [i.symbol for i in feed.signal_instruments()] == ["AAAUSDT-PERP"]
    steps = list(feed.steps())
    assert all(list(s.bars) == ["AAAUSDT"] for s in steps)
    assert all(s.funding == () for s in steps)
    assert feed.trailing_funding() == ()


def test_signal_history_and_funding_use_the_same_bound(tmp_path: Path) -> None:
    feed = signal_feed(tmp_path)
    it = feed.steps()
    next(it)  # step D(3)
    h = feed.history("AAAUSDT-PERP", D(3), 10)
    assert h.close.tolist() == pytest.approx([200.0, 201.0, 202.0], abs=1e-12)  # incl. warmup
    assert max(e.ts for e in feed.funding_history("AAAUSDT-PERP", D(3), 50)) == D(3)
    with pytest.raises(LookAheadError):
        feed.history("AAAUSDT-PERP", D(4), 1)
    with pytest.raises(LookAheadError):
        feed.funding_history("AAAUSDT-PERP", D(4), 1)
    with pytest.raises(LookAheadError):
        feed.open_interest("AAAUSDT-PERP", D(4), 1)


def test_signal_must_be_perp_and_distinct(tmp_path: Path) -> None:
    c = Catalog(tmp_path)
    put(c, "spot", "AAAUSDT", klines(100.0, range(1, 8)))
    with pytest.raises(DataError, match="perp"):
        ParquetFeed(c, [BBB], "1d", D(3), D(7), signals=[AAA])
    with pytest.raises(DataError, match="duplicate signal"):
        ParquetFeed(c, [AAA], "1d", D(3), D(7), signals=[AAA_PERP, AAA_PERP])


def oi_feed(
    tmp_path: Path, stamps: list[datetime], tf: Timeframe, n: int, step_min: int
) -> ParquetFeed:
    c = Catalog(tmp_path)
    c.write_klines("perp", tf, "AAAUSDT", hourly_klines(at_h(0), n, step_min), (), {}, T0)
    c.write_funding("AAAUSDT", fdf([at_h(0), at_h(8)]), (), {}, T0)
    put_metrics(c, "AAAUSDT", stamps)
    return ParquetFeed(c, [PERP_A], tf, at_h(0), at_h(0) + timedelta(minutes=n * step_min))


def advance_to(feed: ParquetFeed, ts: datetime) -> None:
    it = feed.steps()
    for s in it:
        if s.ts == ts:
            return
    raise AssertionError("step not reached")


def test_open_interest_1h_takes_close_sample_not_later(tmp_path: Path) -> None:
    feed = oi_feed(tmp_path, samples(at_h(0), at_h(12)), "1h", 12, 60)
    advance_to(feed, at_h(10))
    v = feed.open_interest("AAAUSDT-PERP", at_h(10), 1)
    # bar 10:00 closes 11:00 -> sample 11:00 is index 132 -> value 133, not the 11:05 one (134)
    assert v.ts.tolist() == [np.datetime64("2024-01-01T10:00", "us")]
    assert v.open_interest.tolist() == pytest.approx([133.0], abs=1e-12)
    assert v.open_interest_value.tolist() == pytest.approx([1330.0], abs=1e-9)
    assert not v.open_interest.flags.writeable


def test_open_interest_1h_stale_after_samples_stop(tmp_path: Path) -> None:
    feed = oi_feed(tmp_path, samples(at_h(0), at_h(9, 30)), "1h", 12, 60)
    advance_to(feed, at_h(11))
    v = feed.open_interest("AAAUSDT-PERP", at_h(11), 12)
    got = v.open_interest
    # bar 8:00 closes 9:00 (sample 9:00, fresh); bar 9:00 closes 10:00 (9:30 is 30 min old: ok)
    assert not np.isnan(got[8])
    assert not np.isnan(got[9])
    # bar 10:00 closes 11:00: newest sample 09:30 is 90 min old > 1h
    assert np.isnan(got[10])
    assert np.isnan(got[11])


def oi_1m(tmp_path: Path, last_sample: datetime) -> ParquetFeed:
    c = Catalog(tmp_path)
    first = at_h(9)
    c.write_klines("perp", "1m", "AAAUSDT", hourly_klines(first, 120, 1), (), {}, T0)
    c.write_funding("AAAUSDT", fdf([at_h(8), at_h(16)]), (), {}, T0)
    put_metrics(c, "AAAUSDT", samples(at_h(9), last_sample))
    return ParquetFeed(c, [PERP_A], "1m", first, first + timedelta(minutes=120))


def test_open_interest_1m_bar_gets_last_5min_sample(tmp_path: Path) -> None:
    feed = oi_1m(tmp_path, at_h(10, 30))
    advance_to(feed, at_h(10, 2))
    v = feed.open_interest("AAAUSDT-PERP", at_h(10, 2), 1)
    # bar 10:02 closes 10:03 -> the 10:00 sample (index 12 -> value 13), 3 min old
    assert v.open_interest.tolist() == pytest.approx([13.0], abs=1e-12)


def test_open_interest_1m_nan_when_samples_stopped(tmp_path: Path) -> None:
    feed = oi_1m(tmp_path, at_h(9, 55))
    advance_to(feed, at_h(10, 2))
    v = feed.open_interest("AAAUSDT-PERP", at_h(10, 2), 4)
    # bars 09:59..10:02; sample 09:55 is 8 min old at 10:03 > 5 min; 6 min at 10:01 > 5 min
    assert np.isnan(v.open_interest[-1])
    assert np.isnan(v.open_interest_value[-1])
    assert not np.isnan(v.open_interest[0])  # bar 09:59 closes 10:00: 5 min old, boundary ok


def test_open_interest_without_metrics_is_nan_and_noted(tmp_path: Path) -> None:
    c = Catalog(tmp_path)
    put(c, "perp", "AAAUSDT", klines(100.0, range(1, 8)))
    c.write_funding("AAAUSDT", fdf(eight_hourly(1, 8)), (), {}, T0)
    feed = ParquetFeed(c, [AAA_PERP], "1d", D(2), D(6))
    assert feed.missing_open_interest() == ()
    next(feed.steps())
    v = feed.open_interest("AAAUSDT-PERP", D(2), 2)
    assert np.isnan(v.open_interest).all()
    assert len(v.ts) == 1
    assert feed.missing_open_interest() == ("AAAUSDT-PERP",)


def test_open_interest_unknown_symbol_and_bad_n(tmp_path: Path) -> None:
    feed = signal_feed(tmp_path)
    with pytest.raises(DataError):
        feed.open_interest("NOPE", D(1), 1)
    with pytest.raises(DataError):
        feed.open_interest("AAAUSDT-PERP", D(1), -1)


def test_sample_period_ignores_samples_after_window_start() -> None:
    from bt.data.feed import _Samples  # pyright: ignore[reportPrivateUsage]

    early = samples(at_h(8), at_h(9), 10)  # 10-minute spacing up to the window start
    late = samples(at_h(9, 1), at_h(9, 30), 1)  # a flood of 1-minute samples afterwards
    stamps = early + late
    df = pl.DataFrame(
        {
            "ts": stamps,
            "open_interest": [1.0] * len(stamps),
            "open_interest_value": [1.0] * len(stamps),
        },
        schema={
            "ts": pl.Datetime("us", "UTC"),
            "open_interest": pl.Float64(),
            "open_interest_value": pl.Float64(),
        },
    )
    s = _Samples(df, at_h(9), at_h(10))
    assert s.period == np.timedelta64(10 * 60 * 1_000_000, "us")
    one = _Samples(df.head(1), at_h(9), at_h(10))
    assert one.period == np.timedelta64(5 * 60 * 1_000_000, "us")


def test_open_interest_on_spot_symbol_is_data_error_and_not_noted(tmp_path: Path) -> None:
    feed = signal_feed(tmp_path)
    next(feed.steps())
    with pytest.raises(DataError, match="not a perp"):
        feed.open_interest("AAAUSDT", D(3), 1)
    assert feed.missing_open_interest() == ()


def _bad_row(df: pl.DataFrame, row: int, col: str, value: float) -> pl.DataFrame:
    vals = df[col].to_list()
    vals[row] = value
    return df.with_columns(pl.Series(col, vals, dtype=pl.Float64))


@pytest.mark.parametrize(
    ("col", "value"), [("close", float("nan")), ("low", 1000.0), ("volume", -1.0)]
)
@pytest.mark.parametrize(("row", "day"), [(0, 1), (3, 4)])  # a warmup row and a window row
def test_bad_bar_fails_at_construction(
    tmp_path: Path, col: str, value: float, row: int, day: int
) -> None:
    c = Catalog(tmp_path)
    put(c, "spot", "AAAUSDT", klines(100.0, range(1, 7)))
    # write_klines validates, so corrupt the file behind the catalog's back
    bad = _bad_row(klines(100.0, range(1, 7)), row, col, value)
    bad.write_parquet(c.klines_path("spot", "1d", "AAAUSDT"))
    with pytest.raises(
        DataError, match=rf"bad bar for AAAUSDT at 2024-01-0{day}T00:00:00\+00:00: "
    ):
        ParquetFeed(c, [AAA], "1d", D(3), D(7), warmup_bars=2)
