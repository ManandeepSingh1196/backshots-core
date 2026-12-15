"""bt research gate end to end at 1h and 5m on small synthetic catalogs (ticket T098).

Also pins that the BTC benchmark curve is built from bars of the run's own timeframe.
"""

import datetime as dt
import itertools
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from bt.analytics.metrics import daily_points
from bt.core.types import Instrument, InstrumentKind
from bt.data.catalog import Catalog
from bt.data.validate import KLINE_SCHEMA, TIMEFRAME_DELTA, Timeframe
from bt.research import gate_run
from bt.research.deflated import DeflatedSharpe
from bt.research.gate_run import GatePlan, run_gate
from bt.research.grid import ParamGrid
from bt.research.simulate import benchmark_curve, simulate
from bt.runs.config import RunConfig, load_config
from tests.support.examples import EXAMPLES_SOURCE

START = dt.datetime(2023, 1, 1, tzinfo=dt.UTC)
INGESTED_AT = dt.datetime(2024, 3, 1, tzinfo=dt.UTC)
SYMBOLS: Mapping[str, tuple[int, float]] = {"BTCUSDT": (51, 20000.0), "ETHUSDT": (52, 1500.0)}
GRID = ParamGrid(axes=(("fast", (5, 10)), ("slow", (30, 60))))
PLAN = GatePlan(dt.date(2023, 1, 1), dt.date(2023, 3, 1), 1, 1)  # two 1-month folds
END = dt.date(2023, 3, 1)


def _bars(tf: Timeframe, days: int, seed: int, p0: float) -> pl.DataFrame:
    delta = TIMEFRAME_DELTA[tf]
    n = days * (dt.timedelta(days=1) // delta)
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
            "ts": [START + i * delta for i in range(n)],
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


def _catalog(root: Path, tf: Timeframe, days: int) -> None:
    cat = Catalog(root)
    for sym, (seed, p0) in SYMBOLS.items():
        cat.write_klines(
            "spot", tf, sym, _bars(tf, days, seed, p0), ("synthetic",), {}, INGESTED_AT
        )
    cat.write_instruments(tuple(_inst(s) for s in SYMBOLS), INGESTED_AT)


def _cfg(tf: Timeframe) -> RunConfig:
    return load_config(
        None,
        [
            "run.strategy=ma_cross",
            f'run.strategies=["{EXAMPLES_SOURCE}"]',
            "run.start=2023-01-01",
            f"run.end={END}",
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


@pytest.mark.parametrize(("tf", "days"), [("1h", 62), ("5m", 62)])
def test_gate_runs_end_to_end(tf: Timeframe, days: int, tmp_path: Path) -> None:
    _catalog(tmp_path / "data", tf, days)
    t0 = time.perf_counter()
    r = run_gate(
        _cfg(tf),
        GRID,
        prior_trials=1,
        access="design",
        plan=PLAN,
        data_dir=tmp_path / "data",
        research_dir=tmp_path / "out",
    )
    print(f"bt research gate at {tf}: {time.perf_counter() - t0:.1f}s ({days} days)")
    assert r.result.verdict in {"pass", "fail"}
    assert r.run_dir is not None
    assert (r.run_dir / "report.txt").is_file()
    assert r.evidence.n_runs > 0
    assert r.deflated.n_obs == 28  # one daily return per UTC day of the test span


def test_benchmark_curve_is_at_the_run_timeframe(tmp_path: Path) -> None:
    _catalog(tmp_path / "data", "1h", 20)
    cfg = _cfg("1h")
    cfg = cfg.model_copy(update={"run": cfg.run.model_copy(update={"end": dt.date(2023, 1, 15)})})
    sim = simulate(cfg, data_dir=tmp_path / "data")
    bts, beq = benchmark_curve(cfg, data_dir=tmp_path / "data", access="design") or ((), ())
    assert len(bts) == len(sim.ts) > 24 * 10
    assert all(b - a == dt.timedelta(hours=1) for a, b in itertools.pairwise(bts))
    assert len(beq) == len(bts)
    assert len(daily_points(list(bts), "1h")) == 16  # row 0 plus one per UTC day (15 days)


def test_gate_deflated_sharpe_uses_the_calendars_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # T111: seven weekly sessions and no holidays -> 7 * 365.2425 / 7 trading days a year
    _catalog(tmp_path / "data", "1d", 62)
    cfg = load_config(
        None,
        [
            "run.strategy=ma_cross",
            f'run.strategies=["{EXAMPLES_SOURCE}"]',
            "run.start=2023-01-01",
            f"run.end={END}",
            "run.timeframe=1d",
            'universe.symbols=["BTCUSDT", "ETHUSDT"]',
            "universe.kind=spot",
            "costs.slippage.model=fixed_bps",
            "costs.slippage.bps=5",
            "costs.tax.model=none",
            "params.fast=5",
            "params.slow=30",
            "market.calendar.tz=UTC",
            'market.calendar.sessions=["00:00-23:59"]',
            'market.calendar.weekdays=["mon","tue","wed","thu","fri","sat","sun"]',
        ],
    )
    seen: list[float] = []
    real = gate_run.deflated_sharpe

    def spy(
        returns: Sequence[float],
        trial_sharpes: Sequence[float],
        n_trials: int,
        periods_per_year: float,
    ) -> DeflatedSharpe:
        seen.append(periods_per_year)
        return real(returns, trial_sharpes, n_trials, periods_per_year)

    monkeypatch.setattr(gate_run, "deflated_sharpe", spy)
    run_gate(
        cfg,
        GRID,
        prior_trials=1,
        access="design",
        plan=PLAN,
        data_dir=tmp_path / "data",
        research_dir=tmp_path / "out",
    )
    assert seen == [pytest.approx(365.2425, abs=1e-9)]
