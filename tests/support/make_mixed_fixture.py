"""Writes the committed golden_mixed catalogs: BTCUSDT spot and BTCUSDT-PERP with identical bars.

Run once: `uv run python -m tests.support.make_mixed_fixture`.

Day d is 2024-01-01 + d days; a decision on day d fills at the open of day d+1. The literal
tables below are the single source of truth (the golden test asserts the committed Parquet files
read back equal to them). Bars are flat (open = high = low = close) from d0 to d3 at 100, 100,
120, 140; the cases differ after that: A d4 flat 80; B d4 and d5 flat 130; C d4 = (140, 150, 140,
145). One funding event at d3 00:00 (rate 0.0001). Independent of `bt.engine`.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import polars as pl

from bt.core.types import Instrument, InstrumentKind
from bt.data.catalog import Catalog
from bt.data.validate import FUNDING_SCHEMA, KLINE_SCHEMA

FIXTURE_ROOT: Final = Path(__file__).resolve().parents[1] / "fixtures" / "golden_mixed"
INGESTED_AT: Final = datetime(2024, 2, 1, tzinfo=UTC)
D0: Final = datetime(2024, 1, 1, tzinfo=UTC)
VENUE: Final = "BTCUSDT"
SPOT: Final = "BTCUSDT"
PERP: Final = "BTCUSDT-PERP"
Bar = tuple[float, float, float, float]  # open, high, low, close


def _flat(p: float) -> Bar:
    return (p, p, p, p)


COMMON: Final[tuple[Bar, ...]] = (_flat(100.0), _flat(100.0), _flat(120.0), _flat(140.0))
CASES: Final[dict[str, tuple[Bar, ...]]] = {
    "a": (*COMMON, _flat(80.0)),
    "b": (*COMMON, _flat(130.0), _flat(130.0)),
    "c": (*COMMON, (140.0, 150.0, 140.0, 145.0)),
}
FUNDING: Final = ((3, 0.0001),)  # (day, rate)


def day(d: int) -> datetime:
    return D0 + timedelta(days=d)


def _instrument(kind: InstrumentKind) -> Instrument:
    perp = kind == InstrumentKind.PERP
    return Instrument(
        symbol=PERP if perp else SPOT,
        venue_symbol=VENUE,
        kind=kind,
        base="BTC",
        quote="USDT",
        min_qty=0.001,
        qty_step=0.001,
        min_notional=5.0,
        price_tick=0.01,
        maker_fee=0.0,
        taker_fee=0.0,
        max_leverage=20.0 if perp else 1.0,
        maint_margin_rate=0.05 if perp else 0.0,
    )


INSTRUMENTS: Final = (_instrument(InstrumentKind.SPOT), _instrument(InstrumentKind.PERP))


def kline_frame(case: str) -> pl.DataFrame:
    bars = CASES[case]
    return pl.DataFrame(
        {
            "ts": [day(d) for d in range(len(bars))],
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


def funding_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ts": [day(d) for d, _ in FUNDING],
            "rate": [r for _, r in FUNDING],
            "mark_price": [120.0] * len(FUNDING),
        },
        schema=dict(FUNDING_SCHEMA),
    )


def write_case(root: Path, case: str) -> Catalog:
    cat = Catalog(root)
    for market in ("spot", "perp"):
        cat.write_klines(market, "1d", VENUE, kline_frame(case), ("golden",), {}, INGESTED_AT)
    cat.write_funding(VENUE, funding_frame(), ("golden",), {}, INGESTED_AT)
    cat.write_instruments(INSTRUMENTS, INGESTED_AT)
    return cat


if __name__ == "__main__":
    for name in CASES:
        write_case(FIXTURE_ROOT / name, name)
