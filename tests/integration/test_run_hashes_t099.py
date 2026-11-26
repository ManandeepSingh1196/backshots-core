"""Run files of small 1d, 4h and 5m (and one perp) runs stay byte-identical (ticket T099).

The hashes in tests/fixtures/run_hashes_pre_t099.json were generated from the code before any
performance change. meta.json (timestamps, git state) and report.txt are not hashed:
report.txt is excluded in DETERMINISTIC_FILES and meta.json carries clock values. Regenerate
only with `BT_WRITE_RUN_HASHES=1 uv run pytest tests/integration/test_run_hashes_t099.py`,
and only when a result is meant to change.
"""

import datetime as dt
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from bt.core.types import Instrument, InstrumentKind
from bt.data.catalog import Catalog
from bt.data.validate import KLINE_SCHEMA, TIMEFRAME_DELTA, Timeframe
from bt.engine.backtest import run_backtest
from bt.runs.config import RunConfig, load_config
from bt.runs.writer import RUN_FILES
from tests.support.examples import EXAMPLES_SOURCE
from tests.support.make_perp_fixture import FIXTURE_DIR as PERP_FIXTURE_DIR
from tests.support.target_weights import TestWeights

HASHES = Path(__file__).resolve().parents[1] / "fixtures" / "run_hashes_pre_t099.json"
DATA_START = dt.datetime(2023, 1, 1, tzinfo=dt.UTC)
INGESTED_AT = dt.datetime(2024, 3, 1, tzinfo=dt.UTC)
SYMBOLS = {"BTCUSDT": (51, 20000.0), "ETHUSDT": (52, 1500.0)}
HASHED = tuple(f for f in RUN_FILES if f not in ("meta.json", "report.txt"))
# (timeframe, bars of data, run.start, run.end)
CASES: dict[str, tuple[Timeframe, int, str, str]] = {
    "1d": ("1d", 400, "2023-06-01", "2024-01-15"),
    "4h": ("4h", 1200, "2023-03-01", "2023-06-01"),
    "5m": ("5m", 5760, "2023-01-05", "2023-01-18"),
}


def _bars(tf: Timeframe, n: int, seed: int, p0: float) -> pl.DataFrame:
    delta = TIMEFRAME_DELTA[tf]
    rng = np.random.default_rng(seed)
    sigma = 0.004 * (delta / dt.timedelta(hours=1)) ** 0.5
    steps = rng.normal(0.0, sigma, n) + 0.01 * np.sin(
        np.arange(n) / (30.0 * (delta.total_seconds() / 3600))
    )
    close = np.round(p0 * np.exp(np.cumsum(steps)), 6)
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.round(np.maximum(open_, close) * 1.001, 6)
    low = np.round(np.minimum(open_, close) * 0.999, 6)
    vol = np.round(rng.uniform(100.0, 1000.0, n), 3)
    return pl.DataFrame(
        {
            "ts": [DATA_START + i * delta for i in range(n)],
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "quote_volume": np.round(vol * close, 3),
            "trades": [100] * n,
        },
        schema=dict(KLINE_SCHEMA),
    )


def _inst(symbol: str) -> Instrument:
    return Instrument(
        symbol, symbol, InstrumentKind.SPOT, symbol.removesuffix("USDT"), "USDT",
        0.001, 0.001, 5.0, 0.01, 0.001, 0.001,
    )  # fmt: skip


def _catalog(root: Path, tf: Timeframe, n: int) -> None:
    cat = Catalog(root)
    for sym, (seed, p0) in SYMBOLS.items():
        cat.write_klines("spot", tf, sym, _bars(tf, n, seed, p0), ("synthetic",), {}, INGESTED_AT)
    cat.write_instruments(tuple(_inst(s) for s in SYMBOLS), INGESTED_AT)


def _cfg(tf: Timeframe, start: str, end: str) -> RunConfig:
    return load_config(
        None,
        [
            "run.strategy=ma_cross",
            f'run.strategies=["{EXAMPLES_SOURCE}"]',
            f"run.start={start}",
            f"run.end={end}",
            f"run.timeframe={tf}",
            'universe.symbols=["BTCUSDT", "ETHUSDT"]',
            "universe.kind=spot",
            "costs.slippage.model=fixed_bps",
            "costs.slippage.bps=5",
            "costs.tax.model=none",
            "params.fast=5",
            "params.slow=30",
        ],
    )


def _perp_cfg() -> RunConfig:
    assert TestWeights.__name__  # importing the module registers test_weights
    return load_config(
        None,
        [
            "run.strategy=test_weights",
            "run.start=2024-01-01",
            "run.end=2024-01-05",
            "run.initial_equity=1000",
            'run.report_currency="INR"',
            "run.report_fx=85",
            'universe.symbols=["AAAUSDT"]',
            "universe.kind=perp",
            "params.targets=[{AAAUSDT-PERP=1.0}]",
            "costs.slippage.bps=10",
            "costs.tax.model=none",
            "engine.gap_buffer=0",
            "engine.perp_leverage=2",
            'engine.max_drawdown_kill="off"',
        ],
    )


def _hash_dir(d: Path) -> dict[str, str]:
    return {f: hashlib.sha256((d / f).read_bytes()).hexdigest() for f in HASHED}


def generate(tmp: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for name, (tf, n, start, end) in CASES.items():
        data = tmp / f"data-{name}"
        _catalog(data, tf, n)
        res = run_backtest(_cfg(tf, start, end), data_dir=data, runs_dir=tmp / f"runs-{name}")
        out[name] = _hash_dir(res.run_dir)
    res = run_backtest(_perp_cfg(), data_dir=PERP_FIXTURE_DIR, runs_dir=tmp / "runs-perp")
    out["perp_1h"] = _hash_dir(res.run_dir)
    return out


def test_run_files_match_pre_t099_hashes(tmp_path: Path) -> None:
    got = generate(tmp_path)
    if os.environ.get("BT_WRITE_RUN_HASHES") == "1":
        HASHES.write_text(json.dumps(got, indent=2, sort_keys=True) + "\n")
        pytest.skip("hashes rewritten")
    want = json.loads(HASHES.read_text())
    assert got == want
    shutil.rmtree(tmp_path, ignore_errors=True)
