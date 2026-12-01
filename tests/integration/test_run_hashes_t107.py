"""Run files of a staggered-listing perp run stay byte-identical (ticket T107).

The hashes in tests/fixtures/run_hashes_pre_t107.json were generated from the code before the
memory changes. meta.json and report.txt are not hashed (clock values and git state). Regenerate
only with `BT_WRITE_RUN_HASHES=1 uv run pytest tests/integration/test_run_hashes_t107.py`, and
only when a result is meant to change.
"""

import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from bt.core.types import Instrument, InstrumentKind
from bt.data.catalog import Catalog
from bt.data.validate import FUNDING_SCHEMA, KLINE_SCHEMA
from bt.engine.backtest import run_backtest
from bt.runs.config import RunConfig, load_config
from bt.runs.writer import RUN_FILES
from tests.support.tax_settings import tax_set

HASHES = Path(__file__).resolve().parents[1] / "fixtures" / "run_hashes_pre_t107.json"
START = dt.datetime(2024, 1, 1, tzinfo=dt.UTC)
INGESTED_AT = dt.datetime(2024, 3, 1, tzinfo=dt.UTC)
N_BARS = 24 * 20
N_SYMBOLS = 9
HASHED = tuple(f for f in RUN_FILES if f not in ("meta.json", "report.txt"))
# (first bar, one past the last bar) per symbol: some list late, some delist early
SPANS = [
    (0, N_BARS), (0, N_BARS), (50, N_BARS), (120, N_BARS), (0, 300),
    (0, N_BARS), (200, N_BARS), (0, 411), (31, 390),
]  # fmt: skip


def _klines(rng: np.random.Generator, first: int, last: int, p0: float) -> pl.DataFrame:
    n = last - first
    close = np.round(p0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n))), 6)
    open_ = np.concatenate([[close[0]], close[:-1]])
    vol = np.round(rng.uniform(100.0, 1000.0, n), 3)
    return pl.DataFrame(
        {
            "ts": [START + dt.timedelta(hours=first + i) for i in range(n)],
            "open": open_,
            "high": np.round(np.maximum(open_, close) * 1.002, 6),
            "low": np.round(np.minimum(open_, close) * 0.998, 6),
            "close": close,
            "volume": vol,
            "quote_volume": np.round(vol * close, 3),
            "trades": [100] * n,
        },
        schema=dict(KLINE_SCHEMA),
    )


def _funding(rng: np.random.Generator, first: int, last: int, p0: float) -> pl.DataFrame:
    hours = list(range(-(-first // 8) * 8, last, 8))
    return pl.DataFrame(
        {
            "ts": [START + dt.timedelta(hours=h) for h in hours],
            "rate": np.round(rng.uniform(-0.0001, 0.0003, len(hours)), 8),
            "mark_price": [p0] * len(hours),
        },
        schema=dict(FUNDING_SCHEMA),
    )


def _inst(sym: str) -> Instrument:
    return Instrument(
        f"{sym}-PERP", sym, InstrumentKind.PERP, sym[:3], "USDT",
        0.001, 0.001, 5.0, 0.01, 0.0002, 0.0005, 20.0, 0.025,
    )  # fmt: skip


def _catalog(root: Path) -> list[str]:
    rng = np.random.default_rng(107)
    cat = Catalog(root)
    names: list[str] = []
    insts: list[Instrument] = []
    for k, (first, last) in enumerate(SPANS[:N_SYMBOLS]):
        sym = f"S{k:02d}USDT"
        p0 = float(rng.uniform(1.0, 300.0))
        cat.write_klines(
            "perp", "1h", sym, _klines(rng, first, last, p0), ("synthetic",), {}, INGESTED_AT
        )
        cat.write_funding(sym, _funding(rng, first, last, p0), ("synthetic",), {}, INGESTED_AT)
        names.append(sym)
        insts.append(_inst(sym))
    cat.write_instruments(tuple(insts), INGESTED_AT)
    return names


def _cfg(names: list[str], tax: str) -> RunConfig:
    quoted = ", ".join(f'"{n}"' for n in names)
    return load_config(
        None,
        [
            "run.strategy=equal_weight",
            "run.start=2024-01-02",
            "run.end=2024-01-19",
            "run.timeframe=1h",
            "run.initial_equity=10000",
            f"universe.symbols=[{quoted}]",
            "universe.kind=perp",
            "costs.slippage.bps=5",
            tax_set(tax),
            "engine.perp_leverage=2",
            'engine.max_drawdown_kill="off"',
            "params.gross=1.0",
            "params.rebalance_every=6",
        ],
    )


def _hash_dir(d: Path) -> dict[str, str]:
    return {f: hashlib.sha256((d / f).read_bytes()).hexdigest() for f in HASHED}


def generate(tmp: Path) -> dict[str, dict[str, str]]:
    data = tmp / "data"
    names = _catalog(data)
    out: dict[str, dict[str, str]] = {}
    for tax in ("none", "per_disposal"):
        res = run_backtest(_cfg(names, tax), data_dir=data, runs_dir=tmp / f"runs-{tax}")
        out[tax] = _hash_dir(res.run_dir)
    return out


def test_staggered_perp_run_files_match_pre_t107_hashes(tmp_path: Path) -> None:
    got = generate(tmp_path)
    if os.environ.get("BT_WRITE_RUN_HASHES") == "1":
        HASHES.write_text(json.dumps(got, indent=2, sort_keys=True) + "\n")
        pytest.skip("hashes rewritten")
    assert got == json.loads(HASHES.read_text())
