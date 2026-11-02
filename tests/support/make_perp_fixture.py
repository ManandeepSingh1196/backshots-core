"""Writes the committed golden_m6 catalog: four perps, five 1d bars each, 8h funding.

Run once: `uv run python -m tests.support.make_perp_fixture`.

The literal tables below are the single source of truth; the golden test asserts that the
committed Parquet files read back equal to them. Independent of `bt.engine`.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import polars as pl

from bt.core.types import Instrument, InstrumentKind
from bt.data.catalog import Catalog
from bt.data.validate import FUNDING_SCHEMA, KLINE_SCHEMA

FIXTURE_DIR: Final = Path(__file__).resolve().parents[1] / "fixtures" / "golden_m6"
INGESTED_AT: Final = datetime(2024, 2, 1, tzinfo=UTC)
D1: Final = datetime(2024, 1, 1, tzinfo=UTC)
JITTER: Final = timedelta(milliseconds=1)

# (open, high, low, close) for d1..d5; volume 10, quote_volume 10*close, trades 1.
Ohlc = tuple[float, float, float, float]
BARS: Final[dict[str, tuple[Ohlc, ...]]] = {
    "AAA": (
        (100.0, 101.0, 99.0, 100.0),
        (100.0, 106.0, 99.0, 105.0),
        (105.0, 110.0, 104.0, 108.0),
        (108.0, 109.0, 100.0, 102.0),
        (102.0, 104.0, 101.0, 103.0),
    ),
    "BBB": (
        (100.0, 101.0, 99.0, 100.0),
        (100.0, 101.0, 99.0, 100.0),
        (100.0, 100.5, 51.4, 60.0),
        (60.0, 62.0, 58.0, 61.0),
        (61.0, 62.0, 60.0, 61.0),
    ),
    "CCC": (
        (100.0, 101.0, 99.0, 100.0),
        (100.0, 101.0, 99.0, 100.0),
        (100.0, 146.2, 99.0, 140.0),
        (140.0, 141.0, 138.0, 139.0),
        (139.0, 140.0, 138.0, 139.0),
    ),
    "DDD": (
        (100.0, 101.0, 99.0, 100.0),
        (100.0, 101.0, 99.0, 100.0),
        (100.0, 100.0, 52.0, 52.0),
        (50.0, 53.0, 49.0, 52.0),
        (52.0, 53.0, 51.0, 52.0),
    ),
}

# AAA: d1 00:00, 08:00, ..., d6 08:00 (17 events), in order.
AAA_RATES: Final[tuple[float, ...]] = (
    *(0.0003,) * 4,
    0.0001,
    0.0002,
    -0.0001,
    0.0002,
    0.0002,
    0.0001,
    -0.0002,
    0.0001,
    0.0001,
    0.0003,
    0.0001,
    0.0002,
    0.0009,
)
N_EVENTS: Final = 17
BBB_SPIKE: Final = 4  # d2 08:00 is the fifth event of the 8h grid from d1 00:00
SYMBOLS: Final = tuple(BARS)


def _instrument(sym: str) -> Instrument:
    return Instrument(
        symbol=f"{sym}USDT-PERP",
        venue_symbol=f"{sym}USDT",
        kind=InstrumentKind.PERP,
        base=sym,
        quote="USDT",
        min_qty=0.001,
        qty_step=0.001,
        min_notional=5.0,
        price_tick=0.01,
        maker_fee=0.0002,
        taker_fee=0.0005,
        max_leverage=20.0,
        maint_margin_rate=0.025,
    )


INSTRUMENTS: Final = tuple(_instrument(s) for s in SYMBOLS)


def day(i: int) -> datetime:
    """Day i, 1-based: day(1) is 2024-01-01 UTC."""
    return D1 + timedelta(days=i - 1)


def rates(sym: str) -> tuple[float, ...]:
    if sym == "AAA":
        return AAA_RATES
    if sym == "BBB":
        return tuple(0.001 if i == BBB_SPIKE else 0.0 for i in range(N_EVENTS))
    return (0.0,) * N_EVENTS


def event_ts(sym: str, i: int) -> datetime:
    ts = D1 + timedelta(hours=8 * i)
    return ts + JITTER if sym == "AAA" and i == 3 else ts  # AAA d2 00:00 carries jitter


def kline_frame(bars: tuple[Ohlc, ...]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ts": [day(i + 1) for i in range(len(bars))],
            "open": [b[0] for b in bars],
            "high": [b[1] for b in bars],
            "low": [b[2] for b in bars],
            "close": [b[3] for b in bars],
            "volume": [10.0] * len(bars),
            "quote_volume": [10.0 * b[3] for b in bars],
            "trades": [1] * len(bars),
        },
        schema=dict(KLINE_SCHEMA),
    )


def funding_frame(sym: str) -> pl.DataFrame:
    r = rates(sym)
    return pl.DataFrame(
        {
            "ts": [event_ts(sym, i) for i in range(len(r))],
            "rate": list(r),
            "mark_price": [100.0] * len(r),
        },
        schema=dict(FUNDING_SCHEMA),
    )


def write_fixture(root: Path) -> Catalog:
    cat = Catalog(root)
    for sym in SYMBOLS:
        name = f"{sym}USDT"
        cat.write_klines("perp", "1d", name, kline_frame(BARS[sym]), ("golden",), {}, INGESTED_AT)
        cat.write_funding(name, funding_frame(sym), ("golden",), {}, INGESTED_AT)
    cat.write_instruments(INSTRUMENTS, INGESTED_AT)
    return cat


if __name__ == "__main__":
    write_fixture(FIXTURE_DIR)
