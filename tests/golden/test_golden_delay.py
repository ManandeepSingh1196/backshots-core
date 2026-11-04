"""Golden run with signal_delay_bars=1: every expected number is hand-computed."""

from pathlib import Path

import pytest

from bt.engine.backtest import run_backtest
from bt.runs.config import EngineSection
from bt.runs.reader import read_run
from tests.golden.test_golden_run import golden_config
from tests.support.make_golden_fixture import FIXTURE_DIR, day

TOL = 1e-9
FIXTURE_TS_D3 = day(3)


def test_delayed_buy_fills_at_open_of_decision_bar_plus_two(tmp_path: Path) -> None:
    cfg = golden_config().model_copy(update={"engine": EngineSection(signal_delay_bars=1)})
    data = read_run(run_backtest(cfg, data_dir=FIXTURE_DIR, runs_dir=tmp_path).run_dir)
    buy = data.trades.row(0, named=True)
    # Decision on d1 (buy 5 AAA), submitted d2, fills at the d3 open 108.0 plus 10 bps slippage:
    # price 108 * 1.001 = 108.108, notional 5 * 108.108 = 540.54
    assert buy["ts"] == FIXTURE_TS_D3
    assert buy["price"] == pytest.approx(108.108, abs=TOL)
    assert buy["notional"] == pytest.approx(540.54, abs=TOL)
    # fee 0.1% of 540.54 = 0.54054; slippage cost 5 * 0.108 = 0.54
    assert buy["fee"] == pytest.approx(0.54054, abs=TOL)
    assert buy["slippage_cost"] == pytest.approx(0.54, abs=TOL)
    # The close-at-end sell is unchanged: 5 at 114 * 0.999 = 113.886, notional 569.43, fee 0.56943.
    # Final equity 1000 - 540.54 - 0.54054 + 569.43 - 0.56943 = 1027.78003
    assert data.equity["equity_after_tax"][-1] == pytest.approx(1027.78003, abs=TOL)
    assert data.metrics["cost_fees_usdt"] == pytest.approx(1.10997, abs=TOL)
    assert data.metrics["cost_slippage_usdt"] == pytest.approx(1.11, abs=TOL)
    assert "Signal delay: 1 bar(s)" in (data.run_dir / "report.txt").read_text(encoding="utf-8")


def test_delayed_run_is_deterministic(tmp_path: Path) -> None:
    cfg = golden_config().model_copy(update={"engine": EngineSection(signal_delay_bars=2)})
    a = run_backtest(cfg, data_dir=FIXTURE_DIR, runs_dir=tmp_path / "a").run_dir
    b = run_backtest(cfg, data_dir=FIXTURE_DIR, runs_dir=tmp_path / "b").run_dir
    assert a.name == b.name
    for name in ("config.toml", "equity.parquet", "trades.parquet", "report.txt"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    assert "signal_delay_bars = 2" in (a / "config.toml").read_text(encoding="utf-8")
