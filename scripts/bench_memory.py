"""Benchmark peak memory of a large intraday perp run (ticket T107). No network, not part of pytest.

Builds a synthetic catalog in the system temp dir (260 USDT-M perps, 1h bars, 2020-02-01 to
2023-12-31, funding every 8h, about 60% listed late and 15% delisted early; seed 7), runs one
backtest of a strategy that holds about 20 positions and rebalances daily in a child process,
and prints that child's peak RSS and runtime. The catalog is deleted afterwards.

Run: uv run python scripts/bench_memory.py [--symbols N] [--limit-gb 1.5]
Exit status is 1 when the peak RSS is over the limit.
"""

import argparse
import datetime as dt
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from bt.core.types import Instrument, InstrumentKind
from bt.data.catalog import Catalog
from bt.data.validate import FUNDING_SCHEMA, KLINE_SCHEMA
from bt.strategy.base import Intent, NoAction, Strategy, TargetWeights
from bt.strategy.context import Context
from bt.strategy.helpers import has_bar_now
from bt.strategy.registry import register

SEED = 7
START = dt.datetime(2020, 2, 1, tzinfo=dt.UTC)
END = dt.datetime(2024, 1, 1, tzinfo=dt.UTC)
STEP = dt.timedelta(hours=1)
N_BARS = (END - START) // STEP
INGESTED_AT = dt.datetime(2024, 1, 2, tzinfo=dt.UTC)
SETS = [
    "run.strategy=bench_top_n",
    "run.start=2020-02-01",
    "run.end=2023-12-31",
    "run.timeframe=1h",
    "run.initial_equity=100000",
    "universe.kind=perp",
    "costs.slippage.model=fixed_bps",
    "costs.slippage.bps=5",
    "engine.perp_leverage=2",
    'engine.max_drawdown_kill="off"',
    "params.n=20",
    "params.every=24",
]


class TopNParams(BaseModel):
    """n positions, rebalanced every `every` calls."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n: int = Field(default=20, ge=1)
    every: int = Field(default=24, ge=1)


@register("bench_top_n")
class TopN(Strategy):
    """Equal weight over the first `n` symbols (by name) with a bar now, every `every` calls."""

    Params = TopNParams

    def __init__(self, params: BaseModel, instruments: Sequence[Instrument]) -> None:
        super().__init__(params, instruments)
        assert isinstance(params, TopNParams)
        self._calls = 0

    def warmup_bars(self) -> int:
        return 0

    def on_bar(self, ctx: Context) -> Intent:
        p = self.params
        assert isinstance(p, TopNParams)
        self._calls += 1
        if (self._calls - 1) % p.every != 0:
            return NoAction()
        live = [s for s in ctx.symbols() if has_bar_now(ctx, s)][: p.n]
        if not live:
            return NoAction()
        return TargetWeights({s: 1.0 / len(live) for s in live})


def _bars(rng: np.random.Generator, first: int, last: int, p0: float) -> pl.DataFrame:
    n = last - first
    close = np.round(p0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n))), 6)
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.round(np.maximum(open_, close) * 1.002, 6)
    low = np.round(np.minimum(open_, close) * 0.998, 6)
    vol = np.round(rng.uniform(100.0, 1000.0, n), 3)
    return pl.DataFrame(
        {
            "ts": pl.datetime_range(
                START + first * STEP, START + (last - 1) * STEP, STEP, time_zone="UTC", eager=True
            ),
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


def _funding(rng: np.random.Generator, first: int, last: int, p0: float) -> pl.DataFrame:
    h0 = -(-first // 8) * 8  # first multiple of 8 hours at or after the listing
    idx = np.arange(h0, last, 8)
    return pl.DataFrame(
        {
            "ts": [START + int(i) * STEP for i in idx],
            "rate": np.round(rng.uniform(-0.0001, 0.0003, len(idx)), 8),
            "mark_price": np.full(len(idx), p0),
        },
        schema=dict(FUNDING_SCHEMA),
    )


def _inst(symbol: str) -> Instrument:
    return Instrument(
        f"{symbol}-PERP", symbol, InstrumentKind.PERP, symbol.removesuffix("USDT"), "USDT",
        0.001, 0.001, 5.0, 0.01, 0.0002, 0.0005, 20.0, 0.025,
    )  # fmt: skip


def build_catalog(root: Path, n_symbols: int) -> None:
    rng = np.random.default_rng(SEED)
    cat = Catalog(root)
    insts: list[Instrument] = []
    for k in range(n_symbols):
        sym = f"S{k:03d}USDT"
        first = int(rng.integers(0, N_BARS * 3 // 4)) if rng.random() < 0.6 else 0
        last = int(rng.integers(first + N_BARS // 4, N_BARS)) if rng.random() < 0.15 else N_BARS
        last = max(last, first + 1000)
        p0 = float(rng.uniform(0.5, 500.0))
        cat.write_klines(
            "perp", "1h", sym, _bars(rng, first, last, p0), ("synthetic",), {}, INGESTED_AT
        )
        cat.write_funding(sym, _funding(rng, first, last, p0), ("synthetic",), {}, INGESTED_AT)
        insts.append(_inst(sym))
    cat.write_instruments(tuple(insts), INGESTED_AT)


def _child(data: Path, runs: Path, n_symbols: int, tax: str) -> None:
    from bt.engine.backtest import run_backtest
    from bt.runs.config import load_config

    names = ", ".join(f'"S{k:03d}USDT"' for k in range(n_symbols))
    carry = ",carry_forward_years=4" if tax == "yearly_net" else ""
    tax_table = (
        'costs.tax={model="none"}'
        if tax == "none"
        else f'costs.tax={{model="{tax}",rate=0.30{carry}}}'
    )
    cfg = load_config(None, [*SETS, tax_table, f"universe.symbols=[{names}]"])
    t0 = time.perf_counter()
    res = run_backtest(cfg, data_dir=data, runs_dir=runs)
    print(f"run {res.run_dir.name}: {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols", type=int, default=260)
    ap.add_argument(
        "--tax",
        default="none",
        help="costs.tax.model (none, per_disposal, yearly_net); a taxed run does two passes",
    )
    ap.add_argument("--limit-gb", type=float, default=1.5)
    ap.add_argument("--child", nargs=2, type=Path, help=argparse.SUPPRESS)
    ns = ap.parse_args()
    if ns.child:
        _child(ns.child[0], ns.child[1], ns.symbols, ns.tax)
        return
    tmp = Path(tempfile.mkdtemp(prefix="bt_bench_memory_"))
    try:
        t0 = time.perf_counter()
        build_catalog(tmp / "data", ns.symbols)
        print(f"catalog built in {time.perf_counter() - t0:.1f}s ({ns.symbols} perps, 1h)")
        cmd = [
            sys.executable,
            __file__,
            "--child",
            str(tmp / "data"),
            str(tmp / "runs"),
            "--symbols",
            str(ns.symbols),
            "--tax",
            ns.tax,
        ]
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        wall = time.perf_counter() - t0
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024 / 1e9  # KiB -> GB
        print(f"child wall {wall:.1f}s, peak RSS {peak:.2f} GB (limit {ns.limit_gb:g} GB)")
        if peak > ns.limit_gb:
            sys.exit(1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
