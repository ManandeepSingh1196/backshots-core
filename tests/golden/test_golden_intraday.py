"""ma_cross at 1h and 5m: the same hand-computed run (ticket T097), plus a 1m `bt run`."""

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from bt.analytics.metrics import compute_metrics
from bt.cli.main import app
from bt.core.events import EventLog
from bt.core.types import Side
from bt.data.catalog import Catalog
from bt.data.feed import ParquetFeed
from bt.data.validate import KLINE_SCHEMA, TIMEFRAME_DELTA, Timeframe
from bt.engine.loop import EngineConfig, EngineResult, run_engine
from bt.execution.broker_sim import BrokerSim
from bt.execution.fees import VenueFees
from bt.execution.slippage import FixedBps
from bt.portfolio.portfolio import Portfolio
from bt.strategy.registry import build_params, get_strategy
from tests.support.buy_once import BuyOnce
from tests.support.examples import MACross
from tests.support.make_golden_fixture import AAA

T0 = datetime(2024, 1, 1, tzinfo=UTC)
INGESTED = datetime(2024, 2, 1, tzinfo=UTC)
INST = replace(AAA, maker_fee=0.0, taker_fee=0.0)
CLOSES = [10.0, 10.0, 10.0, 12.0, 12.0, 9.0, 9.0, 9.0]
TOL = 1e-9


def flat_frame(tf: Timeframe, closes: list[float]) -> pl.DataFrame:
    n = len(closes)
    return pl.DataFrame(
        {
            "ts": [T0 + i * TIMEFRAME_DELTA[tf] for i in range(n)],
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [10.0] * n,
            "quote_volume": [10.0 * c for c in closes],
            "trades": [1] * n,
        },
        schema=dict(KLINE_SCHEMA),
    )


def run_ma_cross(tmp_path: Path, tf: Timeframe) -> EngineResult:
    cat = Catalog(tmp_path)
    cat.write_klines("spot", tf, "AAAUSDT", flat_frame(tf, CLOSES), (), {}, INGESTED)
    delta = TIMEFRAME_DELTA[tf]
    feed = ParquetFeed(cat, [INST], tf, T0, T0 + len(CLOSES) * delta)
    log = EventLog()
    pf = Portfolio(1000.0, [INST])
    broker = BrokerSim([INST], VenueFees(), FixedBps(0), pf.view(), log)
    params = build_params(MACross, {"fast": 2, "slow": 3, "alloc": 0.5})
    strat = MACross(params, [INST])
    return run_engine(strat, feed, broker, pf, log, EngineConfig(buy_buffer=0.0))


@pytest.mark.parametrize("tf", ["1h", "5m"])
def test_ma_cross_golden(tmp_path: Path, tf: Timeframe) -> None:
    res = run_ma_cross(tmp_path, tf)
    delta = TIMEFRAME_DELTA[tf]
    assert [e.ts for e in res.equity] == [T0 + i * delta for i in range(8)]
    assert [e.equity for e in res.equity] == pytest.approx(
        [1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 875.002, 875.002, 875.002], abs=TOL
    )
    assert len(res.fills) == 2
    buy, sell = res.fills
    assert (buy.side, buy.ts) == (Side.BUY, T0 + 4 * delta)
    assert buy.qty == pytest.approx(41.666, abs=TOL)
    assert buy.price == pytest.approx(12.0, abs=TOL)
    assert (sell.side, sell.ts) == (Side.SELL, T0 + 6 * delta)
    assert sell.qty == pytest.approx(41.666, abs=TOL)
    assert sell.price == pytest.approx(9.0, abs=TOL)
    assert buy.qty * buy.price == pytest.approx(499.992, abs=TOL)
    assert sell.qty * sell.price == pytest.approx(374.994, abs=TOL)
    assert res.equity[-1].cash == pytest.approx(875.002, abs=TOL)


@pytest.mark.parametrize(("tf", "per_day"), [("1h", 24), ("5m", 288)])
def test_ma_cross_golden_years(tmp_path: Path, tf: Timeframe, per_day: int) -> None:
    res = run_ma_cross(tmp_path, tf)
    m = compute_metrics(res, tf, 1000.0, 1.0)
    assert m["years"] == pytest.approx(7 * (1 / per_day) / 365, rel=1e-12)


def test_bt_run_at_1m_writes_a_run_directory(tmp_path: Path) -> None:
    assert get_strategy("test_buy_once") is BuyOnce
    data = tmp_path / "data"
    cat = Catalog(data)
    closes = [100.0 + (i % 7) for i in range(1440)]
    cat.write_klines("spot", "1m", "AAAUSDT", flat_frame("1m", closes), (), {}, INGESTED)
    cat.write_instruments([INST], INGESTED)
    runs = tmp_path / "runs"
    assert TIMEFRAME_DELTA["1m"] == timedelta(minutes=1)
    res = CliRunner().invoke(
        app,
        [
            "run", "test_buy_once",
            "--set", "run.start=2024-01-01",
            "--set", "run.end=2024-01-01",
            "--set", 'run.timeframe="1m"',
            "--set", 'universe.symbols=["AAAUSDT"]',
            "--set", "params.buys={AAAUSDT=5.0}",
            "--set", "run.initial_equity=1000",
            "--set", "costs.tax.model=none",
            "--data-dir", str(data),
            "--runs-dir", str(runs),
        ],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    (run_dir,) = [p for p in runs.iterdir() if not p.name.startswith(".")]
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["n_bars"] == pytest.approx(1440.0, abs=TOL)
    assert metrics["years"] == pytest.approx(1439 / 1440 / 365, rel=1e-12)
