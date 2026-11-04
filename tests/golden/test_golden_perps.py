"""M6 golden perp runs through run_backtest on the golden_m6 fixture (ticket T050).

Every expected number is hand-computed in the ticket. None comes from engine output or from
`bt.core.margin`.
"""

import json
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from bt.engine.backtest import run_backtest
from bt.runs.config import load_config
from bt.runs.reader import RunData, read_run
from bt.runs.writer import DETERMINISTIC_FILES, RUN_FILES
from bt.strategy.registry import get_strategy
from tests.support.make_perp_fixture import (
    BARS,
    FIXTURE_DIR,
    INSTRUMENTS,
    day,
    event_ts,
    funding_frame,
    kline_frame,
    rates,
)
from tests.support.target_weights import TestWeights

TOL = 1e-6

TEMPLATE = """
[run]
strategy = "test_weights"
start = 2024-01-01
end = 2024-01-05
initial_equity = 1000
report_currency = "INR"
report_fx = 85

[universe]
symbols = ["{venue}"]
kind = "perp"

[params]
targets = {targets}

[costs.slippage]
model = "fixed_bps"
bps = 10

[costs.tax]
model = "none"

[engine]
gap_buffer = 0
perp_leverage = 2
max_drawdown_kill = "off"
"""


def config_text(sym: str, targets: str) -> str:
    return TEMPLATE.format(venue=f"{sym}USDT", targets=targets)


def go(tmp_path: Path, sym: str, targets: str, data_dir: Path = FIXTURE_DIR) -> tuple[Path, bool]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / f"{sym}.toml"
    cfg.write_text(config_text(sym, targets))
    res = run_backtest(load_config(cfg), data_dir=data_dir, runs_dir=tmp_path / "runs")
    return res.run_dir, res.liquidated


def kind(t: pl.DataFrame, event: str) -> pl.DataFrame:
    return t.filter(pl.col("event") == event)


def assert_flows(d: RunData, want_sum: float) -> None:
    """Sum of every trades.parquet cash_flow equals final equity minus 1000 once flat."""
    total = float(d.trades["cash_flow"].sum())
    assert total == pytest.approx(want_sum, abs=TOL)
    assert d.equity["equity_after_tax"][-1] - 1000.0 == pytest.approx(want_sum, abs=TOL)


@pytest.fixture(scope="module")
def g1(tmp_path_factory: pytest.TempPathFactory) -> tuple[RunData, bool]:
    p = tmp_path_factory.mktemp("g1")
    run_dir, liq = go(p, "AAA", "[{AAAUSDT-PERP = 1.0}]")
    return read_run(run_dir), liq


@pytest.fixture(scope="module")
def g2(tmp_path_factory: pytest.TempPathFactory) -> tuple[RunData, bool]:
    p = tmp_path_factory.mktemp("g2")
    run_dir, liq = go(p, "AAA", "[{AAAUSDT-PERP = -0.5}]")
    return read_run(run_dir), liq


@pytest.fixture(scope="module")
def g3(tmp_path_factory: pytest.TempPathFactory) -> tuple[RunData, bool, Path]:
    p = tmp_path_factory.mktemp("g3")
    run_dir, liq = go(p, "BBB", "[{BBBUSDT-PERP = 1.0}]")
    return read_run(run_dir), liq, run_dir


@pytest.fixture(scope="module")
def g4(tmp_path_factory: pytest.TempPathFactory) -> RunData:
    p = tmp_path_factory.mktemp("g4")
    return read_run(go(p, "CCC", "[{CCCUSDT-PERP = -1.0}]")[0])


@pytest.fixture(scope="module")
def g5(tmp_path_factory: pytest.TempPathFactory) -> RunData:
    p = tmp_path_factory.mktemp("g5")
    return read_run(go(p, "DDD", "[{DDDUSDT-PERP = 1.0}, {DDDUSDT-PERP = 1.0}, {}]")[0])


def test_strategy_registered() -> None:
    assert get_strategy("test_weights") is TestWeights


def test_fixture_matches_literals() -> None:
    from bt.data.catalog import Catalog

    cat = Catalog(FIXTURE_DIR)
    for sym, bars in BARS.items():
        assert cat.read_klines("perp", "1d", f"{sym}USDT").equals(kline_frame(bars))
        assert cat.read_funding(f"{sym}USDT").equals(funding_frame(sym))
    insts, _ = cat.read_instruments()
    assert insts == sorted(INSTRUMENTS, key=lambda i: i.symbol)
    assert len(rates("AAA")) == 17
    spike = [i for i, r in enumerate(rates("BBB")) if r != 0.0]
    assert [event_ts("BBB", i) for i in spike] == [datetime(2024, 1, 2, 8, tzinfo=day(1).tzinfo)]
    assert event_ts("AAA", 3) == datetime(2024, 1, 2, 0, 0, 0, 1000, tzinfo=day(1).tzinfo)


# G1: long, funding, hold to end.
def test_g1_equity(g1: tuple[RunData, bool]) -> None:
    d, _ = g1
    assert d.equity["equity_after_tax"].to_list() == pytest.approx(
        [1000.0, 1048.4995, 1078.2895, 1017.7495, 1025.587015], abs=TOL
    )
    # cash on the way: d2 999.4995, d3 999.2895, d4 998.7495, d5 998.7495
    assert d.equity["cash"].to_list()[:4] == pytest.approx(
        [1000.0, 999.4995, 999.2895, 998.7495], abs=TOL
    )


def test_g1_costs(g1: tuple[RunData, bool]) -> None:
    m = g1[0].metrics
    assert m["cost_funding_usdt"] == pytest.approx(1.368, abs=TOL)
    assert m["cost_fees_usdt"] == pytest.approx(1.014985, abs=TOL)
    assert m["cost_slippage_usdt"] == pytest.approx(2.03, abs=TOL)


def test_g1_trades(g1: tuple[RunData, bool]) -> None:
    d, liq = g1
    assert liq is False
    t = d.trades
    assert kind(t, "funding").height == 12
    assert kind(t, "fill").height == 2
    assert kind(t, "liquidation").height == 0
    fills = kind(t, "fill")
    assert fills["price"].to_list() == pytest.approx([100.1, 102.897], abs=TOL)
    assert fills["fee"].to_list() == pytest.approx([0.5005, 0.514485], abs=TOL)
    assert fills["cash_flow"].to_list() == pytest.approx([-0.5005, 27.455515], abs=TOL)
    assert kind(t, "funding")["cash_flow"].sum() == pytest.approx(-1.368, abs=TOL)
    assert_flows(d, 25.587015)


def test_g1_funding_rows(g1: tuple[RunData, bool]) -> None:
    f = kind(g1[0].trades, "funding")
    want = [-0.105, -0.21, 0.105, -0.216, -0.216, -0.108, 0.204, -0.102, -0.102]
    want += [-0.309, -0.103, -0.206]
    assert f["cash_flow"].to_list() == pytest.approx(want, abs=TOL)
    assert set(f["side"].to_list()) == {"buy"}
    # the d6 08:00 event (.0009) lies beyond the trailing window and never applies
    assert f["ts"].max() == datetime(2024, 1, 6, 0, 0, tzinfo=day(1).tzinfo)


# G2: short receives.
def test_g2_equity_and_costs(g2: tuple[RunData, bool]) -> None:
    d, liq = g2
    assert liq is False
    assert d.equity["equity_after_tax"].to_list() == pytest.approx(
        [1000.0, 974.25025, 959.35525, 989.62525, 984.1614925], abs=TOL
    )
    m = d.metrics
    assert m["cost_funding_usdt"] == pytest.approx(-0.684, abs=TOL)
    assert m["cost_fees_usdt"] == pytest.approx(0.5075075, abs=TOL)
    assert m["cost_slippage_usdt"] == pytest.approx(1.015, abs=TOL)


def test_g2_trades(g2: tuple[RunData, bool]) -> None:
    d, _ = g2
    fills = kind(d.trades, "fill")
    assert fills["side"].to_list() == ["sell", "buy"]
    assert fills["price"].to_list() == pytest.approx([99.9, 103.103], abs=TOL)
    assert fills["cash_flow"].to_list() == pytest.approx([-0.24975, -16.2727575], abs=TOL)
    assert kind(d.trades, "funding")["cash_flow"].sum() == pytest.approx(0.684, abs=TOL)
    assert set(kind(d.trades, "funding")["side"].to_list()) == {"sell"}
    assert_flows(d, -15.8385075)
    close = d.orders.filter(pl.col("tag") == "close_at_end")
    assert set(close["side"].to_list()) == {"buy"}
    assert set(close["reduce_only"].to_list()) == {True}


# G3: long liquidated, funding decisive.
def test_g3_equity_and_flags(g3: tuple[RunData, bool, Path]) -> None:
    d, liq, run_dir = g3
    assert d.equity["equity_after_tax"].to_list() == pytest.approx(
        [1000.0, 998.4995, 498.9995, 498.9995, 498.9995], abs=TOL
    )
    assert liq is True
    m = d.metrics
    assert m["liquidated"] == 1.0
    assert m["n_liquidations"] == 1.0
    assert m["liquidation_loss_usdt"] == pytest.approx(499.5, abs=TOL)
    assert m["cost_funding_usdt"] == pytest.approx(1.0, abs=TOL)
    assert any(line.startswith("WARNING:") and "liquidat" in line for line in d.report.splitlines())
    assert json.loads((run_dir / "meta.json").read_text())["liquidated"] is True


def test_g3_liquidation_row(g3: tuple[RunData, bool, Path]) -> None:
    d = g3[0]
    liq = kind(d.trades, "liquidation")
    assert liq.height == 1
    row = liq.row(0, named=True)
    assert row["price"] == pytest.approx(50.15, abs=TOL)
    assert row["cash_flow"] == pytest.approx(-499.5, abs=TOL)
    assert row["ts"] == day(3)
    assert kind(d.trades, "fill").height == 1  # no close-out fill
    assert_flows(d, -501.0005)


# G4: short liquidated.
def test_g4_equity(g4: RunData) -> None:
    assert g4.equity["equity_after_tax"].to_list() == pytest.approx(
        [1000.0, 998.5005, 500.0005, 500.0005, 500.0005], abs=TOL
    )
    liq = kind(g4.trades, "liquidation")
    assert liq.height == 1
    assert liq["price"][0] == pytest.approx(149.85, abs=TOL)
    assert liq["side"][0] == "buy"


# G5: gap through at the open.
def test_g5_gap_through_at_open(g5: RunData) -> None:
    assert g5.equity["equity_after_tax"].to_list() == pytest.approx(
        [1000.0, 998.4995, 518.4995, 498.9995, 498.9995], abs=TOL
    )
    liq = kind(g5.trades, "liquidation")
    assert liq.height == 1
    row = liq.row(0, named=True)
    assert row["ts"] == day(4)
    assert row["price"] == pytest.approx(50.05, abs=TOL)
    assert row["cash_flow"] == pytest.approx(-500.5, abs=TOL)
    assert g5.metrics["liquidation_loss_usdt"] == pytest.approx(500.5, abs=TOL)
    fills = kind(g5.trades, "fill")
    assert fills.height == 1
    assert fills["ts"].to_list() == [day(2)]  # nothing fills at d4
    canceled = g5.orders.filter(pl.col("status") == "canceled")
    assert canceled.height == 1
    row = canceled.row(0, named=True)
    assert row["reason"] == "liquidation"
    assert row["ts"] == day(4)
    assert row["reduce_only"] is True


# G3 with a re-entry after the liquidation: targets [1, 1, 1], d3 decides after the wipe-out.
#   d3 close equity 498.9995, mark 60, flat. add = 498.9995; budget = 498.9995
#   need = 498.9995 * (.5 + .0005) * 1.001 = 250.0 (rounded), so k = 1 and gross cap is slack.
#   qty = floor(498.9995 / 60 / .001) * .001 = floor(8316.66) * .001 = 8.316
#   d4 fill at 60 * 1.001 = 60.06, notional 499.45896, fee .24972948, cash 498.74977052
#   d4 equity (mark 61) = 498.74977052 + 8.316 * (61 - 60.06) = 506.56681052
#   d5 close-out at 61 * .999 = 60.939: pnl 8.316 * (60.939 - 60.06) = 7.309764,
#   fee 8.316 * 60.939 * .0005 = .253384362
#   final = 498.74977052 + 7.309764 - .253384362 = 505.80615016
@pytest.fixture(scope="module")
def g3_reentry(tmp_path_factory: pytest.TempPathFactory) -> RunData:
    p = tmp_path_factory.mktemp("g3b")
    return read_run(
        go(p, "BBB", "[{BBBUSDT-PERP = 1.0}, {BBBUSDT-PERP = 1.0}, {BBBUSDT-PERP = 1.0}]")[0]
    )


def test_g3_reentry_after_liquidation(g3_reentry: RunData) -> None:
    d = g3_reentry
    assert d.equity["equity_after_tax"].to_list() == pytest.approx(
        [1000.0, 998.4995, 498.9995, 506.56681052, 505.80615016], abs=TOL
    )
    fills = kind(d.trades, "fill")
    assert fills.height == 3  # first entry, re-entry, close-out
    assert kind(d.trades, "liquidation").height == 1
    re_entry = fills.row(1, named=True)
    assert re_entry["ts"] == day(4)
    assert re_entry["qty"] == pytest.approx(8.316, abs=TOL)
    assert re_entry["price"] == pytest.approx(60.06, abs=TOL)


# Other checks.
def test_fills_strictly_after_decision_bar(
    g1: tuple[RunData, bool],
    g2: tuple[RunData, bool],
    g3: tuple[RunData, bool, Path],
    g4: RunData,
    g5: RunData,
    g3_reentry: RunData,
) -> None:
    runs = [g1[0], g2[0], g3[0], g4, g5, g3_reentry]
    checked = 0
    for d in runs:
        submitted = d.orders.group_by("order_id").agg(pl.col("ts").min().alias("decided"))
        fills = kind(d.trades, "fill").join(submitted, on="order_id")
        assert fills.height == kind(d.trades, "fill").height
        opening = fills.filter(pl.col("tag") != "close_at_end")
        assert (opening["ts"] > opening["decided"]).all()
        checked += opening.height
        # the close-out is engine-made at the last bar's close, not a strategy decision
        closing = fills.filter(pl.col("tag") == "close_at_end")
        assert (closing["ts"] == day(5)).all()
    assert checked == 1 + 1 + 1 + 1 + 1 + 2


def test_all_run_files_written(g1: tuple[RunData, bool]) -> None:
    for name in RUN_FILES:
        assert (g1[0].run_dir / name).is_file(), name


@pytest.mark.parametrize(
    ("sym", "targets"),
    [("AAA", "[{AAAUSDT-PERP = 1.0}]"), ("BBB", "[{BBBUSDT-PERP = 1.0}]")],
)
def test_determinism_byte_identical(tmp_path: Path, sym: str, targets: str) -> None:
    a, _ = go(tmp_path / "one", sym, targets)
    b, _ = go(tmp_path / "two", sym, targets)
    assert a != b
    for name in DETERMINISTIC_FILES:
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
