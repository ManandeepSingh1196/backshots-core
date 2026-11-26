"""Benchmark intraday runs on a synthetic 5m catalog (ticket T099). No network, not part of pytest.

Builds BTCUSDT, ETHUSDT and SOLUSDT spot random walks at 5m over 2019-2025 (seed 7) in a temp
directory, then times (a) one ma_cross backtest on BTCUSDT for 2024 and (b) `bt gate` with a
3x3 (fast x slow) grid on the three symbols, default settings. Prints the CPU model and cores.

Run: uv run python scripts/bench_intraday.py [--skip-gate] [--keep DIR]
"""

import argparse
import datetime as dt
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl

from bt.core.types import Instrument, InstrumentKind
from bt.data.catalog import Catalog
from bt.data.validate import KLINE_SCHEMA
from bt.engine.backtest import run_backtest
from bt.runs.config import load_config

SEED = 7
START = dt.datetime(2019, 1, 1, tzinfo=dt.UTC)
END = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
STEP = dt.timedelta(minutes=5)
N_BARS = (END - START) // STEP  # 736,416
SYMBOLS = {"BTCUSDT": 8000.0, "ETHUSDT": 300.0, "SOLUSDT": 50.0}
INGESTED_AT = dt.datetime(2026, 1, 2, tzinfo=dt.UTC)
GRID_TOML = "[params]\nfast = [5, 10, 20]\nslow = [50, 100, 200]\n"
COMMON_SETS = [
    "run.strategy=ma_cross",
    "run.timeframe=5m",
    "universe.kind=spot",
    "costs.slippage.model=fixed_bps",
    "costs.slippage.bps=5",
    "costs.tax.model=none",
    "params.fast=10",
    "params.slow=100",
]


def _bars(rng: np.random.Generator, p0: float) -> pl.DataFrame:
    n = N_BARS
    close = np.round(p0 * np.exp(np.cumsum(rng.normal(0.0, 0.0012, n))), 6)
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.round(np.maximum(open_, close) * 1.0005, 6)
    low = np.round(np.minimum(open_, close) * 0.9995, 6)
    vol = np.round(rng.uniform(100.0, 1000.0, n), 3)
    return pl.DataFrame(
        {
            "ts": pl.datetime_range(START, END - STEP, STEP, time_zone="UTC", eager=True),
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "quote_volume": np.round(vol * close, 3),
            "trades": np.full(n, 100, dtype=np.int64),
        },
        schema=dict(KLINE_SCHEMA),
    )


def _inst(symbol: str) -> Instrument:
    return Instrument(
        symbol, symbol, InstrumentKind.SPOT, symbol.removesuffix("USDT"), "USDT",
        0.001, 0.001, 5.0, 0.01, 0.001, 0.001,
    )  # fmt: skip


def build_catalog(root: Path) -> None:
    rng = np.random.default_rng(SEED)
    cat = Catalog(root)
    for sym, p0 in SYMBOLS.items():
        cat.write_klines("spot", "5m", sym, _bars(rng, p0), ("synthetic",), {}, INGESTED_AT)
    cat.write_instruments(tuple(_inst(s) for s in SYMBOLS), INGESTED_AT)


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def bench_single(data: Path, runs: Path) -> float:
    cfg = load_config(
        None,
        [
            *COMMON_SETS,
            "run.start=2024-01-01",
            "run.end=2024-12-31",
            'universe.symbols=["BTCUSDT"]',
        ],
    )
    t0 = time.perf_counter()
    run_backtest(cfg, data_dir=data, runs_dir=runs)
    return time.perf_counter() - t0


def bench_gate(data: Path, runs: Path, grid: Path) -> float:
    args = [
        "gate",
        "--grid",
        str(grid),
        "--dataset",
        "validation",
        "--prior-trials",
        "0",
        "--data-dir",
        str(data),
        "--runs-dir",
        str(runs),
    ]
    for s in [
        *COMMON_SETS,
        "run.start=2019-01-01",
        "run.end=2025-12-31",
        'universe.symbols=["BTCUSDT", "ETHUSDT", "SOLUSDT"]',
    ]:
        args += ["--set", s]
    code = "from bt.cli.main import app; app()"
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "-c", code, *args], check=True, stdout=subprocess.DEVNULL)
    return time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-gate", action="store_true")
    ap.add_argument("--keep", type=Path, help="build or reuse the catalog in this directory")
    ns = ap.parse_args()
    print(f"cpu: {cpu_model()}, cores: {os.cpu_count()}")
    with tempfile.TemporaryDirectory() as tmp:
        root = ns.keep or Path(tmp)
        data = root / "data"
        if not data.exists():
            t0 = time.perf_counter()
            build_catalog(data)
            print(f"catalog built in {time.perf_counter() - t0:.1f}s ({N_BARS} bars x 3)")
        runs = Path(tmp) / "runs"
        print(f"(a) single ma_cross run, BTCUSDT 5m, 2024: {bench_single(data, runs):.1f}s")
        if not ns.skip_gate:
            grid = Path(tmp) / "grid.toml"
            grid.write_text(GRID_TOML)
            secs = bench_gate(data, runs, grid)
            print(f"(b) gate, 9-point grid, 3 symbols, 5m, 2019-2025: {secs:.1f}s")


if __name__ == "__main__":
    main()
