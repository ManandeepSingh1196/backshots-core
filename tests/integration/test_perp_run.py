"""Perp runs end to end: `bt run` on golden_m6, the leverage guard, and equal_weight on a 200-bar
synthetic perp catalog (ticket T050)."""

import shutil
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from bt.cli.main import app
from bt.core.types import Instrument, InstrumentKind
from bt.data.catalog import Catalog
from bt.data.validate import FUNDING_SCHEMA, KLINE_SCHEMA
from bt.runs.reader import read_run
from bt.runs.writer import RUN_FILES
from bt.strategy.registry import get_strategy
from tests.support.make_perp_fixture import FIXTURE_DIR
from tests.support.target_weights import TestWeights
from tests.support.tax_settings import PER_DISPOSAL_SET

runner = CliRunner()
TOL = 1e-6
N_BARS = 200
START = datetime(2023, 1, 1, tzinfo=UTC)
SETS = [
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
]


def cli_args(data: Path, runs: Path) -> list[str]:
    args = ["run", "test_weights", "--data-dir", str(data), "--runs-dir", str(runs)]
    for s in SETS:
        args += ["--set", s]
    return args


def visible(runs: Path) -> list[Path]:
    return [p for p in runs.iterdir() if not p.name.startswith(".")] if runs.exists() else []


def test_weights_registered() -> None:
    assert get_strategy("test_weights") is TestWeights


def test_bt_run_writes_every_run_file(tmp_path: Path) -> None:
    res = runner.invoke(app, cli_args(FIXTURE_DIR, tmp_path / "runs"))
    assert res.exit_code == 0, res.output
    (d,) = visible(tmp_path / "runs")
    for name in RUN_FILES:
        assert (d / name).stat().st_size > 0, name
    data = read_run(d)
    assert data.equity["equity_after_tax"].to_list() == pytest.approx(
        [1000.0, 1048.4995, 1078.2895, 1017.7495, 1025.587015], abs=TOL
    )
    assert "Perps: isolated 2" in data.report


def test_bt_run_fails_when_max_leverage_is_one(tmp_path: Path) -> None:
    data = tmp_path / "data"
    shutil.copytree(FIXTURE_DIR, data)
    cat = Catalog(data)
    insts, fetched = cat.read_instruments()
    cat.write_instruments([replace(i, max_leverage=1.0) for i in insts], fetched)
    res = runner.invoke(app, cli_args(data, tmp_path / "runs"))
    assert res.exit_code != 0
    assert "max_leverage" in res.output
    assert visible(tmp_path / "runs") == []


def synthetic_perp_catalog(root: Path) -> Catalog:
    """Two perps, 200 seeded random-walk daily bars each, positive 8h funding."""
    cat = Catalog(root)
    ingested = datetime(2024, 1, 1, tzinfo=UTC)
    rng = np.random.default_rng(11)
    insts: list[Instrument] = []
    for sym, p0 in (("BTCUSDT", 20000.0), ("ETHUSDT", 1500.0)):
        steps = rng.normal(0.001, 0.02, N_BARS)
        close = p0 * np.exp(np.cumsum(steps))
        open_ = np.concatenate(([p0], close[:-1]))
        high = np.maximum(open_, close) * 1.005
        low = np.minimum(open_, close) * 0.995
        klines = pl.DataFrame(
            {
                "ts": [START + timedelta(days=i) for i in range(N_BARS)],
                "open": open_.tolist(),
                "high": high.tolist(),
                "low": low.tolist(),
                "close": close.tolist(),
                "volume": [100.0] * N_BARS,
                "quote_volume": (100.0 * close).tolist(),
                "trades": [1] * N_BARS,
            },
            schema=dict(KLINE_SCHEMA),
        )
        n_ev = 3 * (N_BARS + 1)
        funding = pl.DataFrame(
            {
                "ts": [START + timedelta(hours=8 * i) for i in range(n_ev)],
                "rate": rng.uniform(0.00005, 0.00015, n_ev).tolist(),
                "mark_price": [p0] * n_ev,
            },
            schema=dict(FUNDING_SCHEMA),
        )
        cat.write_klines("perp", "1d", sym, klines, (), {}, ingested)
        cat.write_funding(sym, funding, (), {}, ingested)
        insts.append(
            Instrument(
                symbol=f"{sym}-PERP",
                venue_symbol=sym,
                kind=InstrumentKind.PERP,
                base=sym[:3],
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
        )
    cat.write_instruments(insts, ingested)
    return cat


def test_equal_weight_runs_on_synthetic_perps(tmp_path: Path) -> None:
    data = tmp_path / "data"
    synthetic_perp_catalog(data)
    args = ["run", "equal_weight", "--data-dir", str(data), "--runs-dir", str(tmp_path / "runs")]
    sets = [
        "run.start=2023-01-01",
        "run.end=2023-07-19",
        "run.initial_equity=1000",
        'run.report_currency="INR"',
        "run.report_fx=85",
        'universe.symbols=["BTCUSDT", "ETHUSDT"]',
        "universe.kind=perp",
        "params.gross=1.0",
        "params.rebalance_every=5",
        "costs.slippage.bps=5",
        "costs.tax.model=none",
    ]
    for s in sets:
        args += ["--set", s]
    res = runner.invoke(app, args)
    assert res.exit_code == 0, res.output
    (d,) = visible(tmp_path / "runs")
    run = read_run(d)
    assert run.equity.height == N_BARS
    assert run.metrics["n_fills"] > 0
    assert run.metrics["killed"] == 0.0
    # accounting identity: flat at the end, so equity = initial + every wallet cash flow
    initial = 85000.0 / 85.0
    final = run.equity["equity_after_tax"][-1]
    assert final == pytest.approx(initial + float(run.trades["cash_flow"].sum()), abs=TOL)
    flows = run.trades.filter(pl.col("event") == "funding")["cash_flow"].sum()
    assert run.metrics["cost_funding_usdt"] == pytest.approx(-float(flows), abs=TOL)
    assert run.trades.filter(pl.col("event") == "funding").height > 0


def test_perp_per_disposal_run_taxes_the_close_and_splits_the_report(tmp_path: Path) -> None:
    base = cli_args(FIXTURE_DIR, tmp_path / "runs")
    i = base.index("costs.tax.model=none")
    taxed = [*base[: i - 1], "--set", PER_DISPOSAL_SET, *base[i + 1 :]]
    res = runner.invoke(app, taxed)
    assert res.exit_code == 0, res.output
    (d,) = visible(tmp_path / "runs")
    run = read_run(d)
    tax_rows = run.trades.filter(pl.col("event") == "tax")
    assert tax_rows.height >= 1
    assert "disposal" in tax_rows["tag"].to_list()
    assert run.metrics["cost_tax_usdt"] > 0.0
    after, pre = run.equity["equity_after_tax"][-1], run.equity["equity_pre_tax"][-1]
    assert after < pre
    assert "funding tax" in run.report
    assert "disposal tax" in run.report
    assert "tax: per_disposal" in run.report.splitlines()


def test_removed_perp_taxed_as_vda_key_is_refused(tmp_path: Path) -> None:
    base = cli_args(FIXTURE_DIR, tmp_path / "runs")
    i = base.index("costs.tax.model=none")
    sets = [PER_DISPOSAL_SET, "--set", "costs.tax.perp_taxed_as_vda=false"]
    refused = [*base[:i], *sets, *base[i + 1 :]]
    res = runner.invoke(app, refused)
    assert res.exit_code != 0
    assert "perp_taxed_as_vda was removed in 0.3.0" in res.output
    assert visible(tmp_path / "runs") == []
    default = base[: i - 1] + base[i + 1 :]
    ok = runner.invoke(app, default)
    assert ok.exit_code == 0, ok.output
    (d,) = visible(tmp_path / "runs")
    assert "tax: none" in read_run(d).report.splitlines()


def test_perp_plugin_without_on_liquidation_is_refused(tmp_path: Path) -> None:
    base = cli_args(FIXTURE_DIR, tmp_path / "runs")
    i = base.index("costs.tax.model=none")
    target = "tests.support.tax_plugin:flat_tax_no_liquidation"
    sets = [
        "costs.tax.model=plugin",
        "--set",
        f'costs.tax.target="{target}"',
        "--set",
        "costs.tax.params={rate=0.1}",
    ]
    res = runner.invoke(app, [*base[:i], *sets, *base[i + 1 :]])
    assert res.exit_code != 0
    assert target in res.output
    assert "on_liquidation" in res.output
    assert visible(tmp_path / "runs") == []
    good = target.replace("_no_liquidation", "")
    sets[2] = f'costs.tax.target="{good}"'
    ok = runner.invoke(app, [*base[:i], *sets, *base[i + 1 :]])
    assert ok.exit_code == 0, ok.output


def test_equal_weight_short_perps(tmp_path: Path) -> None:
    data = tmp_path / "data"
    synthetic_perp_catalog(data)
    args = ["run", "equal_weight", "--data-dir", str(data), "--runs-dir", str(tmp_path / "runs")]
    sets = [
        "run.start=2023-01-01",
        "run.end=2023-01-30",  # first 30 bars
        "run.initial_equity=1000",
        'run.report_currency="INR"',
        "run.report_fx=85",
        'universe.symbols=["BTCUSDT", "ETHUSDT"]',
        "universe.kind=perp",
        "params.gross=-0.5",
        "costs.slippage.bps=5",
        "costs.tax.model=none",
    ]
    for s in sets:
        args += ["--set", s]
    res = runner.invoke(app, args)
    assert res.exit_code == 0, res.output
    (d,) = visible(tmp_path / "runs")
    run = read_run(d)
    assert run.metrics["n_fills"] > 0
    fills = run.trades.filter(pl.col("event") == "fill")
    assert fills["side"][0] == "sell"  # opening fill of a short is a sell
    initial = 85000.0 / 85.0
    final = run.equity["equity_after_tax"][-1]
    assert final == pytest.approx(initial + float(run.trades["cash_flow"].sum()), abs=TOL)
