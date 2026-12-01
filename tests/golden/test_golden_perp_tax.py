"""T095 golden: per_disposal on one perp through run_backtest, every number worked out by hand.

AAAUSDT-PERP, fees 0, slippage 0, leverage 2, maintenance 0.05, 1000 USDT, daily bars from
2024-03-01 (day d = 2024-03-01 + d; a decision on day d fills at day d+1's open; the fixture
tables in tests/support/make_perp_tax_fixture.py are the literal inputs). per_disposal rate 0.30,
surcharge 0.04 (effective 0.312), funding taxable. Fills (price = next open) and their disposals:

    a   BUY 1 @100, SELL 1 @120                 gain (120-100)*1          = 20     tax 6.24
    b   SELL 2 @110, BUY 2 @100                 gain (100-110)*2*(-1)     = 20     tax 6.24
    c   BUY 1 @100, SELL 1 @90                  gain                      = -10    tax 0
    d   BUY 1 @90, SELL 1 @95                   gain (not reduced by c)   = 5      tax 1.56
    e   BUY 2 @100, SELL 1 @110                 gain                      = 10     tax 3.12
    f1  SELL 3 @105 closes the long 1 @100      gain                      = 5      tax 1.56
        (and opens a short 2 @105)
    f2  BUY 2 @100 closes the short 2 @105      gain (100-105)*2*(-1)     = 10     tax 3.12
    g   BUY 1 @100, funding -0.01 then +0.02 (mark 100), SELL 1 @100
                                                gain 0, funding tax 0.312*0.02 = 0.00624
    h   BUY 1 @100 posts 50; liq price (100-50)/0.95 = 52.6316; day 18 low 50 -> liquidated at
        the bankruptcy price 50: gain (50-100)*1 = -50, tax 0
    i   SELL 1 @60, BUY 1 @55                   gain (55-60)*1*(-1)       = 5      tax 1.56

Disposal tax 6.24+6.24+0+1.56+3.12+1.56+3.12+0+1.56 = 23.40; funding tax 0.00624; total 23.40624.
Pre-tax final equity 1000 + realised (20+20-10+5+10+5+10-50+5 = 15) + funding 0.01 = 1015.01;
after tax 1015.01 - 23.40624 = 991.60376.
With perp_withholding_rate 0.01: withholding on closed notional 120+200+90+95+110+105+200+100+50+55
= 1125 ->
11.25, all tax year 2023 (2023-24), released at the 2024-04-01 00:00 step.
"""

from collections.abc import Iterator
from pathlib import Path

import polars as pl
import pytest

from bt.data.catalog import Catalog
from bt.engine.backtest import run_backtest
from bt.runs.config import load_config
from bt.runs.reader import RunData, read_run
from bt.strategy import registry
from tests.support.make_perp_tax_fixture import (
    FIXTURE_DIR,
    INSTRUMENT,
    SCRIPT,
    funding_frame,
    kline_frame,
)
from tests.support.script_orders import ScriptOrders

TOL = 1e-6
SCRIPT_TOML = "[" + ", ".join(f'"{s}"' for s in SCRIPT) + "]"

TEMPLATE = """
[run]
strategy = "test_script_orders"
start = 2024-03-01
end = 2024-04-03
initial_equity = 1000
report_currency = "INR"
report_fx = 85

[universe]
symbols = ["AAAUSDT"]
kind = "perp"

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
max_drawdown_kill = "off"
"""

VDA = (
    'model = "per_disposal"\nrate = 0.30\nsurcharge = 0.04'
    "\nperp_withholding_rate = {tds}\n{extra}"
    '\ntax_year_start = "04-01"\ntax_year_tz = "Asia/Kolkata"'
)


def run(tmp_path: Path, tax: str) -> RunData:
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / "c.toml"
    cfg.write_text(TEMPLATE.format(script=SCRIPT_TOML, tax=tax))
    res = run_backtest(load_config(cfg), data_dir=FIXTURE_DIR, runs_dir=tmp_path / "runs")
    return read_run(res.run_dir)


@pytest.fixture(scope="module", autouse=True)
def _script_strategy() -> Iterator[None]:
    """Make test_script_orders known for this module only (the registry must not leak it)."""
    reg = dict(registry._REGISTRY)  # pyright: ignore[reportPrivateUsage]
    reg["test_script_orders"] = ScriptOrders
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(registry, "_REGISTRY", reg)
        yield


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory, _script_strategy: None) -> RunData:
    return run(tmp_path_factory.mktemp("plain"), VDA.format(tds=0.0, extra=""))


@pytest.fixture(scope="module")
def tds(tmp_path_factory: pytest.TempPathFactory, _script_strategy: None) -> RunData:
    return run(tmp_path_factory.mktemp("tds"), VDA.format(tds=0.01, extra=""))


def tax_rows(d: RunData, tag: str | None = None) -> pl.DataFrame:
    t = d.trades.filter(pl.col("event") == "tax")
    return t if tag is None else t.filter(pl.col("tag") == tag)


def test_fixture_matches_literals() -> None:
    cat = Catalog(FIXTURE_DIR)
    assert cat.read_klines("perp", "1d", "AAAUSDT").equals(kline_frame())
    assert cat.read_funding("AAAUSDT").equals(funding_frame())
    insts, _ = cat.read_instruments()
    assert insts == [INSTRUMENT]


def test_total_tax(plain: RunData) -> None:
    disposals = tax_rows(plain, "disposal")["cash_flow"].to_list()
    assert -sum(disposals) == pytest.approx(23.40, abs=1e-9)
    funding = tax_rows(plain, "funding")["cash_flow"].to_list()
    assert funding == pytest.approx([-0.00624], abs=1e-9)
    assert -sum(disposals) - sum(funding) == pytest.approx(23.40624, abs=1e-9)
    assert plain.metrics["cost_tax_usdt"] == pytest.approx(23.40624, abs=1e-9)
    assert plain.metrics["tax_period_2023_usdt"] == pytest.approx(23.40624, abs=1e-9)
    assert plain.metrics["funding_tax_period_2023_usdt"] == pytest.approx(0.00624, abs=1e-9)


def test_equities(plain: RunData) -> None:
    assert plain.equity["equity_pre_tax"][-1] == pytest.approx(1015.01, abs=TOL)
    assert plain.equity["equity_after_tax"][-1] == pytest.approx(991.60376, abs=TOL)
    assert plain.metrics["cost_funding_usdt"] == pytest.approx(-0.01, abs=TOL)


def test_tax_events(plain: RunData) -> None:
    disposals = tax_rows(plain, "disposal")
    assert disposals.height == 10
    gains = disposals["notional"].to_list()
    assert gains == pytest.approx([20, 20, -10, 5, 10, 5, 10, 0, -50, 5], abs=1e-9)
    taxes = [-x for x in disposals["cash_flow"].to_list()]
    want = [6.24, 6.24, 0, 1.56, 3.12, 1.56, 3.12, 0, 0, 1.56]
    assert taxes == pytest.approx(want, abs=1e-9)
    assert min(taxes) >= 0.0
    for i in (2, 7, 8):  # c, g close, h
        assert taxes[i] == 0.0
    (funding,) = tax_rows(plain, "funding").iter_rows(named=True)
    assert funding["notional"] == pytest.approx(0.02, abs=1e-12)
    assert -funding["cash_flow"] == pytest.approx(0.00624, abs=1e-12)
    assert tax_rows(plain).height == 11
    assert tax_rows(plain, "withheld").height == 0
    assert plain.trades.filter(pl.col("event") == "liquidation").height == 1


def test_withheld_and_released(tds: RunData) -> None:
    withheld = tax_rows(tds, "withheld")
    notionals = withheld["notional"].to_list()
    assert notionals == pytest.approx([120, 200, 90, 95, 110, 105, 200, 100, 50, 55], abs=1e-9)
    assert -withheld["cash_flow"][0] == pytest.approx(1.20, abs=1e-9)
    assert -sum(withheld["cash_flow"].to_list()) == pytest.approx(11.25, abs=1e-9)
    assert tds.metrics["withheld_period_2023_usdt"] == pytest.approx(11.25, abs=1e-9)
    released = tax_rows(tds, "withholding_released")
    assert released.height == 1  # one per symbol
    assert released["cash_flow"][0] == pytest.approx(11.25, abs=1e-9)
    assert released["ts"][0].isoformat() == "2024-04-01T00:00:00+00:00"
    eq = tds.equity
    before = eq.filter(pl.col("ts") == pl.datetime(2024, 3, 31, time_zone="UTC"))
    assert before["withheld_held"][0] == pytest.approx(11.25, abs=1e-9)
    # The recorded equity_after_tax counts held withholding as a receivable; the wallet equity
    # (what the engine holds, withholding already paid out) is 991.60376 - 11.25.
    assert before["equity_after_tax"][0] == pytest.approx(991.60376, abs=TOL)
    wallet = before["equity_after_tax"][0] - before["withheld_held"][0]
    assert wallet == pytest.approx(991.60376 - 11.25, abs=TOL)
    assert before["tax_paid"][0] == pytest.approx(23.40624, abs=TOL)
    after = eq.filter(pl.col("ts") == pl.datetime(2024, 4, 1, time_zone="UTC"))
    assert after["withheld_held"][0] == pytest.approx(0.0, abs=1e-12)
    assert eq["withheld_held"][-1] == pytest.approx(0.0, abs=1e-12)
    assert eq["equity_after_tax"][-1] == pytest.approx(991.60376, abs=TOL)


def test_report_separates_disposal_funding_and_tds(tds: RunData) -> None:
    assert "disposal tax" in tds.report
    assert "funding tax" in tds.report
    assert "withheld 956.25 INR  withholding released (for this year)" in tds.report
