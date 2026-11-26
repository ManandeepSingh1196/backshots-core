"""A small perp catalog for the research tools: the crosscheck spot data plus perp twins.

`build_perp_research_catalog(root)` copies the crosscheck catalog (BTCUSDT and ETHUSDT spot, so
the BTCUSDT spot benchmark exists) and adds a BTCUSDT-PERP and an ETHUSDT-PERP with the same
daily bars, 8h funding (positive rates, a deterministic wobble) and non-zero fees.
"""

import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import polars as pl

from bt.core.types import Instrument, InstrumentKind
from bt.data.catalog import Catalog
from bt.data.validate import FUNDING_SCHEMA
from tests.support.make_crosscheck_fixture import CROSSCHECK_DIR, N_BARS, START

SYMBOLS: Final = ("BTCUSDT", "ETHUSDT")
INGESTED_AT: Final = datetime(2024, 3, 2, tzinfo=UTC)


def _perp(venue: str) -> Instrument:
    return Instrument(
        symbol=f"{venue}-PERP",
        venue_symbol=venue,
        kind=InstrumentKind.PERP,
        base=venue.removesuffix("USDT"),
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


def build_perp_research_catalog(root: Path) -> Path:
    """Copy the crosscheck catalog to `root` and add the perp twins; returns `root`."""
    shutil.copytree(CROSSCHECK_DIR, root, dirs_exist_ok=True)
    cat = Catalog(root)
    spot, _ = cat.read_instruments()
    n_events = 3 * (N_BARS + 2)
    for sym in SYMBOLS:
        bars = cat.read_klines("spot", "1d", sym)
        cat.write_klines("perp", "1d", sym, bars, (), {}, INGESTED_AT)
        funding = pl.DataFrame(
            {
                "ts": [START + timedelta(hours=8 * i) for i in range(n_events)],
                "rate": [0.0001 + 0.00005 * ((i % 7) - 3) / 3 for i in range(n_events)],
                "mark_price": [float(bars["close"][0])] * n_events,
            },
            schema=dict(FUNDING_SCHEMA),
        )
        cat.write_funding(sym, funding, (), {}, INGESTED_AT)
    cat.write_instruments([*spot, *(_perp(s) for s in SYMBOLS)], INGESTED_AT)
    return root
