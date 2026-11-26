"""Writes the committed golden_perp_tax catalog: one perp, 34 flat-ish 1d bars, two funding events.

Run once: `uv run python -m tests.support.make_perp_tax_fixture`.

The literal tables below are the single source of truth (and the golden test asserts the
committed Parquet files read back equal to them). Day d is 2024-03-01 + d days; a decision on
day d fills at the open of day d+1. Independent of `bt.engine`.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import polars as pl

from bt.core.types import Instrument, InstrumentKind
from bt.data.catalog import Catalog
from bt.data.validate import FUNDING_SCHEMA, KLINE_SCHEMA

FIXTURE_DIR: Final = Path(__file__).resolve().parents[1] / "fixtures" / "golden_perp_tax"
INGESTED_AT: Final = datetime(2024, 4, 10, tzinfo=UTC)
D0: Final = datetime(2024, 3, 1, tzinfo=UTC)
N_DAYS: Final = 34  # 2024-03-01 .. 2024-04-03

# Open price per day; every bar is flat (open = high = low = close) except day 18.
OPENS: Final[tuple[float, ...]] = (
    100.0, 100.0, 120.0, 110.0, 100.0, 100.0, 90.0, 90.0, 95.0, 100.0,  # d0-d9
    110.0, 105.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 60.0,  # d10-d19
    55.0, *(55.0,) * 13,  # d20-d33
)  # fmt: skip
# Day 18: the liquidation bar (open 100, low 50, close 60).
LIQ_DAY: Final = 18
LIQ_BAR: Final = (100.0, 100.0, 50.0, 60.0)

# Entry i = the order decided on day i (fills at day i+1's open).
SCRIPT: Final[tuple[str, ...]] = (
    "B1", "S1",  # a long winner: 100 -> 120
    "S2", "B2",  # b short winner: 110 -> 100
    "B1", "S1",  # c loser: 100 -> 90
    "B1", "S1",  # d next winner: 90 -> 95
    "B2", "S1",  # e partial: 100 -> 110
    "S3", "B2",  # f flip at 105 (closes the long 1), then close the 2 short at 100
    "B1", "", "", "S1",  # g long 1 @100 over two funding events, closed @100
    "B1", "", "S1", "B1",  # h long 1 @100 (liquidated on day 18), i short 60 -> 55
)  # fmt: skip
# Funding: 00:00 UTC of days 14 and 15 (rate +0.0001 pays, rate -0.0002 receives).
FUNDING: Final[tuple[tuple[int, float], ...]] = ((14, 0.0001), (15, -0.0002))
SYMBOL: Final = "AAAUSDT-PERP"
VENUE: Final = "AAAUSDT"


def day(d: int) -> datetime:
    return D0 + timedelta(days=d)


INSTRUMENT: Final = Instrument(
    symbol=SYMBOL,
    venue_symbol=VENUE,
    kind=InstrumentKind.PERP,
    base="AAA",
    quote="USDT",
    min_qty=0.001,
    qty_step=0.001,
    min_notional=5.0,
    price_tick=0.01,
    maker_fee=0.0,
    taker_fee=0.0,
    max_leverage=20.0,
    maint_margin_rate=0.05,
)


def kline_frame() -> pl.DataFrame:
    bars = [(o, o, o, o) for o in OPENS]
    bars[LIQ_DAY] = LIQ_BAR
    return pl.DataFrame(
        {
            "ts": [day(d) for d in range(N_DAYS)],
            "open": [b[0] for b in bars],
            "high": [b[1] for b in bars],
            "low": [b[2] for b in bars],
            "close": [b[3] for b in bars],
            "volume": [10.0] * N_DAYS,
            "quote_volume": [10.0 * b[3] for b in bars],
            "trades": [1] * N_DAYS,
        },
        schema=dict(KLINE_SCHEMA),
    )


def funding_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ts": [day(d) for d, _ in FUNDING],
            "rate": [r for _, r in FUNDING],
            "mark_price": [100.0] * len(FUNDING),
        },
        schema=dict(FUNDING_SCHEMA),
    )


def write_fixture(root: Path) -> Catalog:
    cat = Catalog(root)
    cat.write_klines("perp", "1d", VENUE, kline_frame(), ("golden",), {}, INGESTED_AT)
    cat.write_funding(VENUE, funding_frame(), ("golden",), {}, INGESTED_AT)
    cat.write_instruments((INSTRUMENT,), INGESTED_AT)
    return cat


if __name__ == "__main__":
    write_fixture(FIXTURE_DIR)
