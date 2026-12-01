"""T104 golden: one run holding spot and a perp (hedged), every number worked out by hand.

BTCUSDT spot and BTCUSDT-PERP with identical 1d bars from 2024-01-01 (d0), fees 0, slippage 0,
gap_buffer 0, perp_leverage 2, maint_margin_rate 0.05, initial 2000, perp_wallet 1000, per_disposal
(effective 0.312, spot withholding_rate 0.01,
perp_withholding_rate 0). Bars are flat unless stated: d0 100,
d1 100, d2 120, d3 140. At d0 the strategy sends [BUY 1 BTCUSDT, SELL 1 BTCUSDT-PERP]; both fill
at d1's open 100 (spot cash 900; perp posted 50 of the 1000 wallet). The short's liquidation
price is (100 + 50) / 1.05 = 142.857. One funding event at d3 00:00, rate 0.0001, applied at the
mark of the last close (120): the short receives 1 x 120 x 0.0001 = 0.012.

Hedge flat: equity at d1 = 900 + 100 + 1000 = 2000; d2 = (900 + 120) + (1000 - 20) = 2000;
d3 = (900 + 140) + (1000 - 40 + 0.012) = 2000.012.

Case A (d4 flat 80, last bar, close_at_end): perp gain (80 - 100) x -1 = 20, tax 6.24; spot loss
-20, tax 0, withholding 0.01 x 80 = 0.80 held; funding tax 0.312 x 0.012 = 0.003744. Pre-tax final
900 + 80 + 1000 + 20 + 0.012 = 2000.012; after-tax equity (+ withholding held) 2000.012 - 6.24 -
0.003744
= 1993.768256; after-tax equity alone 1992.968256.

Case B (d4 and d5 flat 130, BUY 1 perp decided at d4 fills at d5's open, close_at_end off): perp
loss -30, tax 0; spot gain 30 unrealised and untaxed; only the funding tax event exists. Final
equity (900 + 130) + (1000 - 30 + 0.012) - 0.003744 = 2000.008256; deferred tax 0.312 x 30 = 9.36;
liquidation-value after-tax equity 2000.008256 - 9.36 = 1990.648256.

Case C (d4 = o 140, h 150, l 140, c 145, last bar, close_at_end off): the open 140 does not reach
142.857; the range pass (high 150) liquidates the short at bankruptcy price 150, margin lost 50,
disposal gain -50, tax 0. Spot untouched, no transfer. Final equity (900 + 145) + (1000 + 0.012 -
50) - 0.003744 = 1995.008256; deferred tax on the unrealised spot gain 45: 0.312 x 45 = 14.04.
"""

import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from bt.data.catalog import Catalog
from bt.engine.backtest import run_backtest
from bt.runs.config import RunConfig, load_config
from bt.runs.reader import RunData, read_run
from bt.runs.writer import DETERMINISTIC_FILES
from bt.strategy import registry
from tests.support.make_mixed_fixture import (
    CASES,
    FIXTURE_ROOT,
    INSTRUMENTS,
    funding_frame,
    kline_frame,
)
from tests.support.script_mixed import ScriptMixed

TOL = 1e-9
HEDGE = ["B1 BTCUSDT", "S1 BTCUSDT-PERP"]

TEMPLATE = """
[run]
strategy = "test_script_mixed"
start = 2024-01-01
end = {end}
initial_equity = 2000
close_at_end = {close}
report_currency = "INR"
report_fx = 85

[universe]
spot = ["BTCUSDT"]
perp = ["BTCUSDT"]

[params]
script = {script}

[costs.slippage]
model = "fixed_bps"
bps = 0

[costs.tax]
{tax}

[engine]
gap_buffer = 0
perp_leverage = 2
perp_wallet = 1000
max_drawdown_kill = "off"
"""


@pytest.fixture(scope="module", autouse=True)
def _script_strategy() -> Iterator[None]:
    """Make test_script_mixed known for this module only (the registry must not leak it)."""
    reg = dict(registry._REGISTRY)  # pyright: ignore[reportPrivateUsage]
    reg["test_script_mixed"] = ScriptMixed
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(registry, "_REGISTRY", reg)
        yield


VDA = (
    'model = "per_disposal"\nrate = 0.30\nsurcharge = 0.04\nwithholding_rate = 0.01'
    "\nperp_withholding_rate = 0"
    '\ntax_year_start = "04-01"\ntax_year_tz = "Asia/Kolkata"'
)


def config(script: list[list[str]], end: date, close: bool, tmp: Path, tax: str) -> RunConfig:
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / "c.toml"
    path.write_text(
        TEMPLATE.format(
            end=end.isoformat(), close=str(close).lower(), script=json.dumps(script), tax=tax
        )
    )
    return load_config(path)


def run(
    case: str, script: list[list[str]], end: date, close: bool, tmp: Path, tax: str = VDA
) -> RunData:
    cfg = config(script, end, close, tmp, tax)
    res = run_backtest(cfg, data_dir=FIXTURE_ROOT / case, runs_dir=tmp / "runs")
    return read_run(res.run_dir)


@pytest.fixture(scope="module")
def case_a(tmp_path_factory: pytest.TempPathFactory, _script_strategy: None) -> RunData:
    return run("a", [HEDGE], date(2024, 1, 5), True, tmp_path_factory.mktemp("a"))


@pytest.fixture(scope="module")
def case_b(tmp_path_factory: pytest.TempPathFactory, _script_strategy: None) -> RunData:
    script = [HEDGE, [], [], [], ["B1 BTCUSDT-PERP"]]
    return run("b", script, date(2024, 1, 6), False, tmp_path_factory.mktemp("b"))


@pytest.fixture(scope="module")
def case_c(tmp_path_factory: pytest.TempPathFactory, _script_strategy: None) -> RunData:
    return run("c", [HEDGE], date(2024, 1, 5), False, tmp_path_factory.mktemp("c"))


def test_fixtures_match_literals() -> None:
    for case in CASES:
        cat = Catalog(FIXTURE_ROOT / case)
        assert cat.read_klines("spot", "1d", "BTCUSDT").equals(kline_frame(case))
        assert cat.read_klines("perp", "1d", "BTCUSDT").equals(kline_frame(case))
        assert cat.read_funding("BTCUSDT").equals(funding_frame())
        insts, _ = cat.read_instruments()
        assert sorted(insts, key=lambda i: i.symbol) == sorted(INSTRUMENTS, key=lambda i: i.symbol)


def test_hedge_is_flat(case_c: RunData) -> None:
    eq = case_c.equity["equity_pre_tax"].to_list()
    assert eq[0] == pytest.approx(2000.0, abs=TOL)  # d0: nothing held yet
    assert eq[1] == pytest.approx(2000.0, abs=TOL)  # 900 + 100 + 1000
    assert eq[2] == pytest.approx(2000.0, abs=TOL)  # (900 + 120) + (1000 - 20)
    assert eq[3] == pytest.approx(2000.012, abs=TOL)  # (900 + 140) + (1000 - 40 + 0.012)


def test_funding_received_at_the_last_close_mark(case_c: RunData) -> None:
    f = case_c.trades.filter(pl.col("event") == "funding")
    assert f["cash_flow"].to_list() == pytest.approx([0.012], abs=TOL)
    assert f["price"].to_list() == pytest.approx([120.0], abs=TOL)
    assert f["book"].to_list() == ["perp"]
    assert case_c.metrics["cost_funding_usdt"] == pytest.approx(-0.012, abs=TOL)


def test_both_fills_land_in_their_own_book(case_c: RunData) -> None:
    fills = case_c.trades.filter(pl.col("event") == "fill")
    rows = {r["symbol"]: r for r in fills.iter_rows(named=True)}
    assert rows["BTCUSDT"]["book"] == "spot"
    assert rows["BTCUSDT-PERP"]["book"] == "perp"
    assert rows["BTCUSDT"]["price"] == pytest.approx(100.0, abs=TOL)
    assert rows["BTCUSDT-PERP"]["price"] == pytest.approx(100.0, abs=TOL)
    assert rows["BTCUSDT"]["cash_flow"] == pytest.approx(-100.0, abs=TOL)  # spot pays notional
    assert rows["BTCUSDT-PERP"]["cash_flow"] == pytest.approx(0.0, abs=TOL)  # opening: no pnl
    orders = case_c.orders
    assert set(orders.filter(pl.col("symbol") == "BTCUSDT")["book"].to_list()) == {"spot"}
    assert set(orders.filter(pl.col("symbol") == "BTCUSDT-PERP")["book"].to_list()) == {"perp"}


def test_case_a_perp_gain_is_taxed_spot_loss_is_not(case_a: RunData) -> None:
    taxes = case_a.trades.filter(pl.col("event") == "tax")
    disposals = taxes.filter(pl.col("tag") == "disposal")
    by_symbol = {r["symbol"]: -r["cash_flow"] for r in disposals.iter_rows(named=True)}
    assert by_symbol["BTCUSDT-PERP"] == pytest.approx(6.24, abs=TOL)
    assert by_symbol["BTCUSDT"] == pytest.approx(0.0, abs=TOL)  # no offset of the perp gain
    funding = taxes.filter(pl.col("tag") == "funding")
    assert (-funding["cash_flow"]).to_list() == pytest.approx([0.003744], abs=TOL)
    withheld = taxes.filter(pl.col("tag") == "withheld")
    assert (-withheld["cash_flow"]).to_list() == pytest.approx([0.80], abs=TOL)
    assert case_a.metrics["cost_tax_usdt"] == pytest.approx(6.243744, abs=TOL)


def test_case_a_equities(case_a: RunData) -> None:
    assert case_a.equity["equity_pre_tax"][-1] == pytest.approx(2000.012, abs=TOL)
    assert case_a.equity["equity_after_tax"][-1] == pytest.approx(1993.768256, abs=TOL)
    # after-tax equity without the withholding receivable: 1993.768256 - 0.80
    plain = case_a.equity["equity_after_tax"][-1] - case_a.equity["withheld_held"][-1]
    assert plain == pytest.approx(1992.968256, abs=TOL)
    assert case_a.metrics["final_equity_usdt_after_tax"] == pytest.approx(1993.768256, abs=TOL)
    assert case_a.metrics["withheld_held_end_usdt"] == pytest.approx(0.80, abs=TOL)
    assert case_a.metrics["deferred_tax_usdt"] == pytest.approx(0.0, abs=TOL)


def test_case_a_book_balances_at_the_end(case_a: RunData) -> None:
    # spot 900 + 80 - 0.80 withholding; perp wallet 1000 + 20 + 0.012 - 6.24 - 0.003744; nothing
    # posted
    assert case_a.metrics["spot_cash_end_usdt"] == pytest.approx(979.2, abs=TOL)
    assert case_a.metrics["perp_wallet_end_usdt"] == pytest.approx(1013.768256, abs=TOL)
    assert case_a.metrics["perp_margin_end_usdt"] == pytest.approx(0.0, abs=TOL)
    assert "Books" in case_a.report
    assert "spot cash 979.2" in case_a.report


def test_case_b_loss_gain_unrealised_nothing_taxed(case_b: RunData) -> None:
    assert case_b.equity["equity_pre_tax"][-1] == pytest.approx(2000.012, abs=TOL)
    assert case_b.equity["equity_after_tax"][-1] == pytest.approx(2000.008256, abs=TOL)
    taxes = case_b.trades.filter(pl.col("event") == "tax")
    paid = {r["tag"]: -r["cash_flow"] for r in taxes.iter_rows(named=True)}
    assert paid["funding"] == pytest.approx(0.003744, abs=TOL)
    assert paid["disposal"] == pytest.approx(0.0, abs=TOL)  # the perp loss: gain -30, tax 0
    assert taxes.filter(pl.col("tag") == "withheld").height == 0  # the spot was never sold
    assert case_b.metrics["deferred_tax_usdt"] == pytest.approx(9.36, abs=TOL)
    liq = case_b.metrics["final_equity_usdt_after_tax_liquidation"]
    assert liq == pytest.approx(1990.648256, abs=TOL)
    pos = case_b.trades.filter((pl.col("event") == "fill") & (pl.col("symbol") == "BTCUSDT-PERP"))
    assert pos["price"].to_list() == pytest.approx([100.0, 130.0], abs=TOL)


def test_case_c_liquidation(case_c: RunData) -> None:
    liq = case_c.trades.filter(pl.col("event") == "liquidation")
    assert liq["price"].to_list() == pytest.approx([150.0], abs=TOL)  # bankruptcy price
    assert liq["cash_flow"].to_list() == pytest.approx([-50.0], abs=TOL)  # margin lost
    assert liq["book"].to_list() == ["perp"]
    messages = case_c.messages.filter(pl.col("message") == "liquidation")
    assert json.loads(messages["fields"][0])["trigger_price"] == pytest.approx(150.0, abs=TOL)
    assert case_c.equity["equity_pre_tax"][-1] == pytest.approx(1995.012, abs=TOL)
    assert case_c.equity["equity_after_tax"][-1] == pytest.approx(1995.008256, abs=TOL)
    assert case_c.metrics["deferred_tax_usdt"] == pytest.approx(14.04, abs=TOL)
    taxes = case_c.trades.filter((pl.col("event") == "tax") & (pl.col("tag") == "disposal"))
    assert (-taxes["cash_flow"]).to_list() == pytest.approx([0.0], abs=TOL)  # gain -50: no tax
    assert not case_c.messages.filter(pl.col("message") == "transfer").height  # no transfer
    assert case_c.metrics["spot_cash_end_usdt"] == pytest.approx(900.0, abs=TOL)


def test_transfer_moves_cash_between_books(tmp_path: Path) -> None:
    script = [HEDGE, ["T200 perp"]]
    data = run("c", script, date(2024, 1, 2), False, tmp_path)  # d1 is the last bar
    assert data.metrics["spot_cash_end_usdt"] == pytest.approx(700.0, abs=TOL)
    assert data.metrics["perp_wallet_end_usdt"] == pytest.approx(1200.0, abs=TOL)
    eq = data.equity["equity_pre_tax"].to_list()
    assert eq[1] == pytest.approx(2000.0, abs=TOL)  # a transfer leaves equity unchanged
    msg = data.messages.filter(pl.col("message") == "transfer")
    assert msg.height == 1
    fields = json.loads(msg["fields"][0])
    assert fields == {"amount": 200.0, "reason": "", "status": "done", "to": "perp"}
    assert "transfer" in data.report
    assert "200 USDT to perp (done)" in data.report


def test_transfer_larger_than_available_is_rejected_and_the_run_continues(tmp_path: Path) -> None:
    script = [HEDGE, ["T901 perp"], [], ["T100 spot"]]
    data = run("c", script, date(2024, 1, 5), False, tmp_path)
    msgs = data.messages.filter(pl.col("message") == "transfer")
    statuses = [json.loads(f)["status"] for f in msgs["fields"].to_list()]
    reasons = [json.loads(f)["reason"] for f in msgs["fields"].to_list()]
    assert statuses == ["rejected", "done"]
    assert reasons == ["insufficient_funds", ""]
    # the rejected one changed nothing; the later one moved 100 perp -> spot
    assert data.metrics["spot_cash_end_usdt"] == pytest.approx(1000.0, abs=TOL)
    assert "901 USDT to perp (rejected: insufficient_funds)" in data.report


def test_yearly_net_runs_on_a_mixed_book(tmp_path: Path) -> None:
    """Smoke: the model-level perp events (symbol "PERP") are routed to the perp book."""
    tax = (
        'model = "yearly_net"\nrate = 0.30\nsurcharge = 0.04\nwithholding_rate = 0.01'
        '\ncarry_forward_years = 4\ntax_year_start = "04-01"\ntax_year_tz = "Asia/Kolkata"'
    )
    data = run("a", [HEDGE], date(2024, 1, 5), True, tmp_path, tax)
    assert data.equity["equity_pre_tax"][-1] == pytest.approx(2000.012, abs=TOL)
    assert data.equity["equity_after_tax"][-1] <= 2000.012 + TOL
    assert set(data.trades.filter(pl.col("event") == "tax")["book"].to_list()) <= {"spot", "perp"}


def test_mixed_run_files_are_deterministic(tmp_path: Path) -> None:
    a = run("a", [HEDGE], date(2024, 1, 5), True, tmp_path / "x")
    b = run("a", [HEDGE], date(2024, 1, 5), True, tmp_path / "y")
    for name in DETERMINISTIC_FILES:
        assert (a.run_dir / name).read_bytes() == (b.run_dir / name).read_bytes(), name
