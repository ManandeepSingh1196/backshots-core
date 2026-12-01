"""T100 golden: a symbol that lists late and one that delists while held, worked out by hand.

Spot, fees 0, slippage 0, gap_buffer 0, 1000 USDT, 1d bars d0..d5 (dN = 2024-03-01 + N), every
bar flat (open = high = low = close). The literal tables below are the fixture
(tests/fixtures/golden_listing); a test asserts the committed Parquet files read back equal.

    AAAUSDT  10 on d0..d5                  (in the universe; never traded)
    BBBUSDT  20 on d2..d5                  (lists at d2)
    CCCUSDT  50 on d0..d3                  (delists: no bar from d4 on)
    BTCUSDT  100 102 101 105 103 108       (full coverage; the benchmark, not in the universe)

Script: d0 BUY 10 CCC (fills d1 @50 = 500, cash 500); d2 BUY 5 BBB (fills d3 @20 = 100, cash
400); d4 BUY 1 CCC (rejected: symbol_delisted).
Equity d0..d3 = 1000 (d3: 400 + 5*20 + 10*50). CCC is delisted at d4, before any fill.
  "zero":  write-off drops the held value 10 * 50 = 500 -> d4 equity 400 + 100 = 500.
           d5: close_at_end sells BBB 5 @20 = 100, cash 500; final equity 500.
  "last":  CCC sold 10 @50 at d4 (no fee, no slippage): cash 900, equity 1000; final 1000.
           With per_disposal (rate 0.30, surcharge 0.04, withholding 1%): CCC gain 0 -> tax 0,
           withholding 1% * 500 = 5;
           BBB's close-out sale 5 @20 gain 0 -> tax 0, withholding 1% * 100 = 1. Held 6 at the end:
           cash 1000 - 6 = 994 -> equity 994, after-tax equity 994 + 6 = 1000.
"""

import math
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import ClassVar, Final

import polars as pl
import pytest
from pydantic import BaseModel, ConfigDict

from bt.core.errors import StrategyError
from bt.core.types import Instrument, InstrumentKind, Order, Side
from bt.data.catalog import Catalog
from bt.data.validate import KLINE_SCHEMA
from bt.engine.backtest import run_backtest
from bt.research.grid import ParamGrid, stability_check
from bt.research.simulate import benchmark_curve
from bt.research.sweep import run_sweep
from bt.runs.config import load_config
from bt.runs.reader import RunData, read_run
from bt.strategy import registry
from bt.strategy.base import Intent, NoAction, Orders, Strategy
from bt.strategy.context import Context
from bt.strategy.helpers import has_bar_now

FIXTURE_DIR: Final = Path(__file__).resolve().parents[1] / "fixtures" / "golden_listing"
INGESTED_AT: Final = datetime(2024, 4, 10, tzinfo=UTC)
D0: Final = datetime(2024, 3, 1, tzinfo=UTC)
TOL = 1e-9

# (first day, last day, closes) per symbol; one close per day, flat bars.
CLOSES: Final[dict[str, tuple[int, tuple[float, ...]]]] = {
    "AAAUSDT": (0, (10.0,) * 6),
    "BBBUSDT": (2, (20.0,) * 4),
    "CCCUSDT": (0, (50.0,) * 4),
    "BTCUSDT": (0, (100.0, 102.0, 101.0, 105.0, 103.0, 108.0)),
}


def instrument(venue: str) -> Instrument:
    return Instrument(
        symbol=venue,
        venue_symbol=venue,
        kind=InstrumentKind.SPOT,
        base=venue[:3],
        quote="USDT",
        min_qty=0.001,
        qty_step=0.001,
        min_notional=5.0,
        price_tick=0.01,
        maker_fee=0.0,
        taker_fee=0.0,
    )


def kline_frame(venue: str) -> pl.DataFrame:
    first, closes = CLOSES[venue]
    n = len(closes)
    return pl.DataFrame(
        {
            "ts": [D0 + timedelta(days=first + i) for i in range(n)],
            "open": list(closes),
            "high": list(closes),
            "low": list(closes),
            "close": list(closes),
            "volume": [10.0] * n,
            "quote_volume": [10.0 * c for c in closes],
            "trades": [1] * n,
        },
        schema=dict(KLINE_SCHEMA),
    )


def write_fixture(root: Path) -> Catalog:
    cat = Catalog(root)
    for venue in CLOSES:
        cat.write_klines("spot", "1d", venue, kline_frame(venue), ("golden",), {}, INGESTED_AT)
    cat.write_instruments([instrument(v) for v in CLOSES], INGESTED_AT)
    return cat


class ListingParams(BaseModel):
    """script[i] is the list of "SYMBOL:B<qty>" orders of the i-th on_bar call."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    script: list[list[str]] = []
    dummy: int = 0  # a no-op axis for the sweep


class ListingScript(Strategy):
    """Market-orders the scripted entries and records has_bar_now(BBB) per call."""

    Params = ListingParams
    seen_bbb: ClassVar[list[bool]] = []  # class-level log, reset by the test that reads it

    def __init__(self, params: BaseModel, instruments: Sequence[Instrument]) -> None:
        super().__init__(params, instruments)
        if not isinstance(self.params, ListingParams):
            raise StrategyError("ListingScript: wrong params type")
        self._script = self.params.script
        self._i = 0

    def warmup_bars(self) -> int:
        return 0

    def on_bar(self, ctx: Context) -> Intent:
        i = self._i
        self._i += 1
        if "BBBUSDT" in ctx.symbols():
            type(self).seen_bbb.append(has_bar_now(ctx, "BBBUSDT"))
        entries = self._script[i] if i < len(self._script) else []
        if not entries:
            return NoAction()
        orders: list[Order] = []
        for k, e in enumerate(entries):
            sym, rest = e.split(":")
            side = {"B": Side.BUY, "S": Side.SELL}[rest[0]]
            orders.append(Order(f"s{i}-{k}", sym, side, float(rest[1:])))
        return Orders(orders)


SCRIPT = '[[], [], ["BBBUSDT:B5"], [], ["CCCUSDT:B1"], []]'
SCRIPT_FIRST = '["CCCUSDT:B10"]'
FULL_SCRIPT = SCRIPT.replace("[[]", "[" + SCRIPT_FIRST, 1)

TEMPLATE = """
[run]
strategy = "test_listing_script"
start = 2024-03-01
end = 2024-03-06
initial_equity = 1000
report_currency = "INR"
report_fx = 85

[universe]
symbols = {symbols}
kind = "spot"

[params]
script = {script}
dummy = {dummy}

[costs.slippage]
model = "fixed_bps"
bps = 0

[costs.tax]
{tax}

[engine]
gap_buffer = 0
max_drawdown_kill = "off"
{engine}
"""

VDA = (
    'model = "per_disposal"\nrate = 0.30\nsurcharge = 0.04\nwithholding_rate = 0.01'
    '\ntax_year_start = "04-01"\ntax_year_tz = "Asia/Kolkata"'
)
THREE = '["AAAUSDT", "BBBUSDT", "CCCUSDT"]'


def write_config(
    path: Path,
    *,
    symbols: str = THREE,
    script: str = FULL_SCRIPT,
    tax: str = 'model = "none"',
    engine: str = "",
    dummy: int = 0,
) -> Path:
    path.write_text(
        TEMPLATE.format(symbols=symbols, script=script, tax=tax, engine=engine, dummy=dummy)
    )
    return path


ZERO_SEEN: list[bool] = []


@pytest.fixture(scope="module", autouse=True)
def _script_strategy() -> Iterator[None]:
    reg = dict(registry._REGISTRY)  # pyright: ignore[reportPrivateUsage]
    reg["test_listing_script"] = ListingScript
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(registry, "_REGISTRY", reg)
        yield


def run(tmp_path: Path, name: str, **kw: object) -> RunData:
    d = tmp_path / name
    d.mkdir(parents=True)
    cfg = write_config(d / "c.toml", **kw)  # pyright: ignore[reportArgumentType]
    res = run_backtest(load_config(cfg), data_dir=FIXTURE_DIR, runs_dir=d / "runs")
    return read_run(res.run_dir)


@pytest.fixture(scope="module")
def zero(tmp_path_factory: pytest.TempPathFactory, _script_strategy: None) -> RunData:
    ListingScript.seen_bbb = []
    data = run(tmp_path_factory.mktemp("zero"), "zero")
    ZERO_SEEN[:] = ListingScript.seen_bbb  # later runs append to the class-level log
    return data


@pytest.fixture(scope="module")
def last(tmp_path_factory: pytest.TempPathFactory, _script_strategy: None) -> RunData:
    return run(tmp_path_factory.mktemp("last"), "last", engine='delisted_mark = "last"')


@pytest.fixture(scope="module")
def last_vda(tmp_path_factory: pytest.TempPathFactory, _script_strategy: None) -> RunData:
    return run(tmp_path_factory.mktemp("vda"), "vda", engine='delisted_mark = "last"', tax=VDA)


def test_fixture_matches_literals() -> None:
    cat = Catalog(FIXTURE_DIR)
    for venue in CLOSES:
        assert cat.read_klines("spot", "1d", venue).equals(kline_frame(venue)), venue
    insts, _ = cat.read_instruments()
    assert sorted(insts, key=lambda i: i.symbol) == sorted(
        (instrument(v) for v in CLOSES), key=lambda i: i.symbol
    )


def test_zero_mark_equity_path(zero: RunData) -> None:
    eq = zero.equity["equity_pre_tax"].to_list()
    assert eq == pytest.approx([1000.0, 1000.0, 1000.0, 1000.0, 500.0, 500.0], abs=TOL)
    # before = 400 + 5*20 + 10*50 = 1000, after = 400 + 5*20 = 500: the drop is the held value
    assert eq[3] - eq[4] == pytest.approx(10 * 50.0, abs=TOL)
    assert zero.equity["cash"].to_list() == pytest.approx(
        [1000.0, 500.0, 500.0, 400.0, 400.0, 500.0], abs=TOL
    )
    assert zero.equity["equity_after_tax"][-1] == pytest.approx(500.0, abs=TOL)


def test_zero_mark_report_lists_the_delisting(zero: RunData) -> None:
    text = " ".join(zero.report.split())
    assert "CCCUSDT delisted while held: 10 @ 50, value lost 500" in text
    assert "Delistings" in zero.report.splitlines()
    assert "treated as delisted" in text  # the stale-catalog warning


def test_zero_mark_messages_and_trades(zero: RunData) -> None:
    msgs = zero.messages.filter(pl.col("message") == "delisted")
    assert msgs.height == 1
    assert msgs["ts"][0] == D0 + timedelta(days=4)
    assert '"symbol":"CCCUSDT"' in msgs["fields"][0].replace(" ", "")
    assert zero.trades.filter(pl.col("symbol") == "CCCUSDT").height == 1  # only the buy
    late = zero.orders.filter(pl.col("order_id") == "s4-0")
    assert late["status"].to_list() == ["rejected"]
    assert late["reason"].to_list() == ["symbol_delisted"]


def test_has_bar_now_for_the_late_listing_symbol(zero: RunData) -> None:
    # on_bar runs d0..d5; BBB has its first bar at d2
    assert ZERO_SEEN == [False, False, True, True, True, True]


def test_last_mark_sells_at_last_close(last: RunData) -> None:
    eq = last.equity["equity_pre_tax"].to_list()
    assert eq == pytest.approx([1000.0] * 6, abs=TOL)
    sells = last.trades.filter((pl.col("event") == "fill") & (pl.col("tag") == "delisted"))
    assert sells["symbol"].to_list() == ["CCCUSDT"]
    assert sells["price"].to_list() == pytest.approx([50.0], abs=TOL)
    assert sells["fee"].to_list() == [0.0]
    assert last.equity["cash"].to_list()[4] == pytest.approx(900.0, abs=TOL)


def test_last_mark_with_per_disposal(last_vda: RunData) -> None:
    taxes = last_vda.trades.filter(pl.col("event") == "tax")
    assert sum(
        r for r in taxes.filter(pl.col("tag") == "disposal")["cash_flow"].to_list()
    ) == pytest.approx(0.0, abs=1e-12)
    tds = taxes.filter(pl.col("tag") == "withheld")["cash_flow"].to_list()
    assert tds == pytest.approx([-5.0, -1.0], abs=TOL)  # 1% of 500 (CCC at d4), 1% of 100 (BBB d5)
    tds_col = last_vda.equity["withheld_held"].to_list()
    assert tds_col[3] == pytest.approx(0.0, abs=1e-12)
    assert tds_col[4] == pytest.approx(5.0, abs=TOL)
    assert tds_col[5] == pytest.approx(6.0, abs=TOL)
    equity_after = last_vda.equity["equity_after_tax"].to_list()
    assert equity_after[-1] == pytest.approx(1000.0, abs=TOL)  # equity 994 + withheld_held 6
    assert last_vda.equity["cash"].to_list()[-1] == pytest.approx(994.0, abs=TOL)
    assert last_vda.metrics["cost_tax_usdt"] == pytest.approx(0.0, abs=TOL)


def test_zero_mark_with_per_disposal_has_no_tax_event(tmp_path: Path) -> None:
    d = run(tmp_path, "zv", tax=VDA)
    tax_rows = d.trades.filter(pl.col("event") == "tax")
    assert "CCCUSDT" not in tax_rows["symbol"].to_list()  # the write-off is not a disposal
    assert d.equity["withheld_held"][4] == pytest.approx(0.0, abs=1e-12)  # and withholds nothing
    assert d.equity["withheld_held"][5] == pytest.approx(1.0, abs=TOL)  # only BBB's close-out sale
    assert d.metrics["cost_tax_usdt"] == pytest.approx(0.0, abs=TOL)


def nan_equal(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or a == pytest.approx(b, abs=TOL)


BENCH_ONLY = (
    "benchmark_total_return",
    "benchmark_cagr",
    "benchmark_sharpe",
    "benchmark_max_drawdown",
)


def test_benchmark_is_unaffected_by_the_listing(zero: RunData, tmp_path: Path) -> None:
    alone = run(tmp_path, "alone", symbols='["AAAUSDT"]', script="[]")
    for k in BENCH_ONLY:
        assert nan_equal(zero.metrics[k], alone.metrics[k]), k
    assert math.isfinite(zero.metrics["benchmark_total_return"])
    # BTC buy-and-hold by hand (rule in analytics/benchmark.py): planned from the d0 close,
    # floor(0.995 * 1000 / 100) = 9.95, clamped to what cash buys at the d1 open 102:
    # floor(1000 / 102) = 9.803. Cost 9.803 * 102 = 999.906, cash 0.094; closed at the d5 close
    # 108: 0.094 + 9.803 * 108 = 1058.818, a total return of 0.058818.
    assert zero.metrics["benchmark_total_return"] == pytest.approx(0.058818, abs=1e-9)


def test_sweep_completes_its_stability_check_with_the_same_benchmark(tmp_path: Path) -> None:
    grid = ParamGrid((("dummy", (1, 2, 3)),))
    out: dict[str, list[dict[str, float]]] = {}
    for name, symbols, script in (
        ("listing", THREE, FULL_SCRIPT),
        ("alone", '["AAAUSDT"]', "[]"),
    ):
        cfg = load_config(write_config(tmp_path / f"{name}.toml", symbols=symbols, script=script))
        res = run_sweep(
            cfg,
            grid,
            data_dir=FIXTURE_DIR,
            research_dir=tmp_path / f"{name}-research",
            access="validation",
        )
        out[name] = [dict(r.metrics) for r in res.results]
        scores = [float(r.metrics["sharpe_after_tax"]) for r in res.results]
        stab = stability_check(grid, scores, 1, 0.3)  # completes; the verdict is not the point
        assert stab.chosen_index == 1
        assert [i for i, _ in stab.neighbor_scores] == [0, 2]
    for lm, am in zip(out["listing"], out["alone"], strict=True):
        for k in BENCH_ONLY:
            assert nan_equal(lm[k], am[k]), k
        assert math.isfinite(lm["benchmark_total_return"])
    cfg = load_config(write_config(tmp_path / "bc.toml"))
    alone_cfg = load_config(write_config(tmp_path / "bc2.toml", symbols='["AAAUSDT"]', script="[]"))
    assert benchmark_curve(cfg, data_dir=FIXTURE_DIR, access="validation") == benchmark_curve(
        alone_cfg, data_dir=FIXTURE_DIR, access="validation"
    )


def test_default_delisted_mark_leaves_the_serialised_config_unchanged(tmp_path: Path) -> None:
    d = run(tmp_path, "cfg")
    assert "delisted_mark" not in d.config.model_dump_json()  # default is omitted (hash-stable)
    e = run(tmp_path, "cfg2", engine='delisted_mark = "last"')
    assert e.config.engine.delisted_mark == "last"
    assert '"delisted_mark":"last"' in e.config.model_dump_json().replace(" ", "")


if __name__ == "__main__":
    write_fixture(FIXTURE_DIR)
