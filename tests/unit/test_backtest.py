"""run_backtest: gates, warmup, engine-config mapping, wiring, determinism, pickling."""

import json
import math
import pickle
import shutil
import socket
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import polars as pl
import pytest

import bt.engine.backtest as bt_backtest
from bt.core.errors import (
    BtError,
    ConfigError,
    DataError,
    DataSplitError,
    EngineError,
    PortfolioError,
    StrategyError,
)
from bt.core.events import EventLog
from bt.core.tax import LotBook, TaxModel
from bt.core.types import Instrument, InstrumentKind
from bt.costs.tax import NoTax, PerDisposalTax
from bt.data.catalog import Catalog
from bt.data.feed import DataFeed
from bt.data.validate import FUNDING_SCHEMA, KLINE_SCHEMA
from bt.engine.backtest import RunResult, run_backtest
from bt.engine.loop import EngineConfig, EngineResult
from bt.execution.broker import BacktestBroker
from bt.execution.broker_sim import BrokerSim
from bt.portfolio.lots import FifoLotBook
from bt.portfolio.portfolio import Portfolio
from bt.runs.config import DataSection, PerDisposalTaxConfig, PluginTaxConfig, RunConfig
from bt.runs.writer import DETERMINISTIC_FILES
from bt.strategy.base import Strategy
from bt.strategy.registry import get_strategy
from tests.support.buy_once import BuyOnce, BuyOnceParams
from tests.support.make_golden_fixture import FIXTURE_DIR
from tests.support.tax_settings import PER_DISPOSAL_DICT, per_disposal

TOL = 1e-9


def test_strategy_registered() -> None:
    assert get_strategy("test_buy_once") is BuyOnce


def cfg(
    *,
    symbols: Sequence[str] = ("AAAUSDT",),
    start: str = "2024-01-01",
    strategy: str = "test_buy_once",
    kind: str = "spot",
    params: dict[str, object] | None = None,
    costs: dict[str, object] | None = None,
    engine: dict[str, object] | None = None,
    run: dict[str, object] | None = None,
) -> RunConfig:
    return RunConfig.model_validate(
        {
            "run": {
                "strategy": strategy,
                "start": start,
                "end": "2024-01-05",
                "initial_equity": 1000,
                "report_currency": "INR",
                "report_fx": 85,
                **(run or {}),
            },
            "universe": {"symbols": list(symbols), "kind": kind},
            "params": {"buys": {"AAAUSDT": 5.0}} if params is None else params,
            "costs": {
                "slippage": {"model": "fixed_bps", "bps": 10},
                "tax": {"model": "none"},
                **(costs or {}),
            },
            "engine": engine or {},
        }
    )


def visible(runs: Path) -> list[Path]:
    return [p for p in runs.iterdir() if not p.name.startswith(".")] if runs.exists() else []


def test_warmup_feeds_history_before_start(tmp_path: Path) -> None:
    c = cfg(start="2024-01-03", params={"buys": {"AAAUSDT": 5.0}, "warmup": 2})
    res = run_backtest(c, data_dir=FIXTURE_DIR, runs_dir=tmp_path)
    from bt.runs.reader import read_run

    data = read_run(res.run_dir)
    assert data.equity.height == 3
    assert data.equity["ts"].to_list() == [datetime(2024, 1, d, tzinfo=UTC) for d in (3, 4, 5)]
    assert data.equity["equity_after_tax"].to_list() == pytest.approx(
        [1000.0, 1003.889445, 1012.750015], abs=TOL
    )
    assert data.trades["price"][0] == pytest.approx(111.111, abs=TOL)
    assert data.trades["ts"][0] == datetime(2024, 1, 4, tzinfo=UTC)


@pytest.mark.parametrize(
    ("c", "exc", "match"),
    [
        (cfg(symbols=("AAAUSDT", "CCCUSDT")), DataError, "CCCUSDT"),
        (cfg(strategy="no_such_strategy"), StrategyError, "no_such_strategy"),
        (cfg(params={"nope": 1}), StrategyError, "nope"),
    ],
)
def test_gates_write_nothing(
    tmp_path: Path, c: RunConfig, exc: type[Exception], match: str
) -> None:
    with pytest.raises(exc, match=match):
        run_backtest(c, data_dir=FIXTURE_DIR, runs_dir=tmp_path)
    assert visible(tmp_path) == []


def test_missing_symbols_listed_sorted(tmp_path: Path) -> None:
    c = cfg(symbols=("ZZZUSDT", "CCCUSDT", "AAAUSDT"))
    with pytest.raises(DataError, match=r"\['CCCUSDT', 'ZZZUSDT'\]"):
        run_backtest(c, data_dir=FIXTURE_DIR, runs_dir=tmp_path)


class _Spy:
    def __init__(self) -> None:
        self.engine_cfg: EngineConfig | None = None
        self.strategy: Strategy | None = None
        self.feed: DataFeed | None = None
        self.broker: BacktestBroker | None = None
        self.pf: Portfolio | None = None
        self.broker_insts: tuple[Instrument, ...] = ()
        self.ttl: int | None = None


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> _Spy:
    s = _Spy()
    real_engine = bt_backtest.run_engine
    real_broker = bt_backtest.BrokerSim

    def fake_engine(
        strategy: Strategy,
        feed: DataFeed,
        broker: BacktestBroker,
        portfolio: Portfolio,
        log: EventLog,
        config: EngineConfig,
    ) -> EngineResult:
        s.strategy, s.feed, s.broker, s.pf, s.engine_cfg = strategy, feed, broker, portfolio, config
        return real_engine(strategy, feed, broker, portfolio, log, config)

    def fake_broker(
        instruments: Sequence[Instrument], *args: object, ttl_bars: int, **kwargs: object
    ) -> BrokerSim:
        s.broker_insts = tuple(instruments)
        s.ttl = ttl_bars
        return real_broker(instruments, *args, ttl_bars=ttl_bars, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(bt_backtest, "run_engine", fake_engine)
    monkeypatch.setattr(bt_backtest, "BrokerSim", fake_broker)
    return s


@pytest.mark.parametrize(
    ("engine", "run", "kill", "close"),
    [
        ({"max_drawdown_kill": "off"}, {}, None, True),
        ({"max_drawdown_kill": 0.25}, {}, 0.25, True),
        ({}, {"close_at_end": False}, None, False),
    ],
)
def test_engine_config_mapping(
    tmp_path: Path,
    spy: _Spy,
    engine: dict[str, object],
    run: dict[str, object],
    kill: float | None,
    close: bool,
) -> None:
    run_backtest(cfg(engine=engine, run=run), data_dir=FIXTURE_DIR, runs_dir=tmp_path)
    assert spy.engine_cfg is not None
    assert spy.engine_cfg.max_drawdown_kill == kill
    assert spy.engine_cfg.close_at_end is close


def test_engine_config_other_fields(tmp_path: Path, spy: _Spy) -> None:
    c = cfg(engine={"rebalance_band": 0.05, "global_max_leverage": 3.0})
    run_backtest(c, data_dir=FIXTURE_DIR, runs_dir=tmp_path)
    assert spy.engine_cfg is not None
    assert spy.engine_cfg.rebalance_band == pytest.approx(0.05, abs=TOL)
    assert spy.engine_cfg.global_max_leverage == pytest.approx(3.0, abs=TOL)


def test_ttl_reaches_broker(tmp_path: Path, spy: _Spy) -> None:
    run_backtest(cfg(engine={"order_ttl_bars": 5}), data_dir=FIXTURE_DIR, runs_dir=tmp_path)
    assert spy.ttl == 5


def test_one_instrument_tuple(tmp_path: Path, spy: _Spy) -> None:
    c = cfg(symbols=("BBBUSDT", "AAAUSDT"))
    run_backtest(c, data_dir=FIXTURE_DIR, runs_dir=tmp_path)
    assert spy.strategy is not None
    assert spy.feed is not None
    assert spy.pf is not None
    assert spy.strategy.instruments == tuple(spy.feed.instruments())
    assert spy.broker_insts == spy.strategy.instruments
    assert [i.symbol for i in spy.strategy.instruments] == ["AAAUSDT", "BBBUSDT"]
    for inst in spy.broker_insts:
        assert spy.pf.position(inst.symbol).qty == pytest.approx(0.0, abs=TOL)
    with pytest.raises(PortfolioError):
        spy.pf.position("ZZZUSDT")


def test_same_minute_runs_are_distinct_and_deterministic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bt_backtest, "_utcnow", lambda: datetime(2024, 3, 1, 12, 30, 5, tzinfo=UTC))
    a = run_backtest(cfg(), data_dir=FIXTURE_DIR, runs_dir=tmp_path)
    b = run_backtest(cfg(), data_dir=FIXTURE_DIR, runs_dir=tmp_path)
    assert a.run_dir != b.run_dir
    assert b.run_dir.name == a.run_dir.name + "-2"
    assert a.run_dir.name.startswith("2024-03-01T1230_test_buy_once_")
    for name in DETERMINISTIC_FILES:
        assert (a.run_dir / name).read_bytes() == (b.run_dir / name).read_bytes(), name


def test_result_pickles(tmp_path: Path) -> None:
    res = run_backtest(cfg(), data_dir=FIXTURE_DIR, runs_dir=tmp_path)
    back: RunResult = pickle.loads(pickle.dumps(res))
    assert back.run_dir == res.run_dir
    assert back.liquidated == res.liquidated
    assert set(back.metrics) == set(res.metrics)
    for k, v in res.metrics.items():
        w = back.metrics[k]
        assert (math.isnan(v) and math.isnan(w)) or v == w, k


def test_no_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", boom)
    run_backtest(cfg(), data_dir=FIXTURE_DIR, runs_dir=tmp_path)


# ---- T033: BTC buy-and-hold benchmark ----

BTC_OPEN = [100.0, 100.2, 108.0, 111.0, 113.0]
BTC_CLOSE = [100.0, 108.0, 110.0, 112.0, 114.0]


def _btc_catalog(
    root: Path, *, close: Sequence[float] = BTC_CLOSE, days: Sequence[int] = (1, 2, 3, 4, 5)
) -> None:
    import polars as pl

    from bt.core.types import InstrumentKind
    from bt.data.catalog import Catalog
    from bt.data.validate import KLINE_SCHEMA
    from tests.support.make_golden_fixture import AAA, AAA_BARS, INGESTED_AT, day, frame

    def btc_inst() -> Instrument:
        return Instrument(
            symbol="BTCUSDT",
            venue_symbol="BTCUSDT",
            kind=InstrumentKind.SPOT,
            base="BTC",
            quote="USDT",
            min_qty=0.001,
            qty_step=0.001,
            min_notional=5.0,
            price_tick=0.01,
            maker_fee=0.001,
            taker_fee=0.001,
        )

    cat = Catalog(root)
    cat.write_klines("spot", "1d", "AAAUSDT", frame(AAA_BARS), ("t",), {}, INGESTED_AT)
    if days:
        n = len(days)
        btc = pl.DataFrame(
            {
                "ts": [day(d) for d in days],
                "open": [BTC_OPEN[d - 1] for d in days],
                "high": [max(BTC_OPEN[d - 1], close[d - 1]) + 1 for d in days],
                "low": [min(BTC_OPEN[d - 1], close[d - 1]) - 1 for d in days],
                "close": [close[d - 1] for d in days],
                "volume": [10.0] * n,
                "quote_volume": [10.0 * close[d - 1] for d in days],
                "trades": [1] * n,
            },
            schema=dict(KLINE_SCHEMA),
        )
        cat.write_klines("spot", "1d", "BTCUSDT", btc, ("t",), {}, INGESTED_AT)
    cat.write_instruments([AAA, btc_inst()], INGESTED_AT)


def test_benchmark_metrics_and_report(tmp_path: Path) -> None:
    from bt.runs.reader import read_run

    _btc_catalog(tmp_path / "d")
    res = run_backtest(cfg(), data_dir=tmp_path / "d", runs_dir=tmp_path / "r")
    assert res.metrics["benchmark_total_return"] == pytest.approx(0.132913841172, abs=TOL)
    data = read_run(res.run_dir)
    assert data.metrics["benchmark_total_return"] == pytest.approx(0.132913841172, abs=TOL)
    row = next(ln for ln in data.report.splitlines() if ln.startswith("Total return"))
    assert "13.29%" in row


def test_benchmark_hash_covers_btc(tmp_path: Path) -> None:
    from bt.runs.reader import read_run

    _btc_catalog(tmp_path / "a")
    _btc_catalog(tmp_path / "b", close=[100.0, 108.0, 110.0, 112.0, 115.0])
    ha = read_run(run_backtest(cfg(), data_dir=tmp_path / "a", runs_dir=tmp_path / "r").run_dir)
    hb = read_run(run_backtest(cfg(), data_dir=tmp_path / "b", runs_dir=tmp_path / "r").run_dir)
    assert ha.meta.hash8 != hb.meta.hash8


def test_benchmark_in_universe_fingerprinted_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _btc_catalog(tmp_path / "d")
    seen: list[tuple[str, ...]] = []
    real = bt_backtest.data_fingerprint

    def spy_fp(catalog: object, insts: Sequence[Instrument], *a: object) -> object:
        seen.append(tuple(i.symbol for i in insts))
        return real(catalog, insts, *a)  # type: ignore[arg-type]

    monkeypatch.setattr(bt_backtest, "data_fingerprint", spy_fp)
    run_backtest(cfg(), data_dir=tmp_path / "d", runs_dir=tmp_path / "r")
    run_backtest(
        cfg(symbols=("AAAUSDT", "BTCUSDT"), params={"buys": {"AAAUSDT": 5.0}}),
        data_dir=tmp_path / "d",
        runs_dir=tmp_path / "r",
    )
    assert seen == [("AAAUSDT", "BTCUSDT"), ("AAAUSDT", "BTCUSDT")]


def test_benchmark_no_rows_in_window_is_nan(tmp_path: Path) -> None:
    _btc_catalog(tmp_path / "d", days=(1, 2))  # BTC ends before the window starts
    res = run_backtest(cfg(start="2024-01-03"), data_dir=tmp_path / "d", runs_dir=tmp_path / "r")
    assert all(math.isnan(v) for k, v in res.metrics.items() if k.startswith("benchmark_"))


def test_benchmark_missing_klines_is_nan(tmp_path: Path) -> None:
    _btc_catalog(tmp_path / "d", days=())
    res = run_backtest(cfg(), data_dir=tmp_path / "d", runs_dir=tmp_path / "r")
    assert all(math.isnan(v) for k, v in res.metrics.items() if k.startswith("benchmark_"))


def test_benchmark_deterministic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bt_backtest, "_utcnow", lambda: datetime(2024, 3, 1, 12, 30, 5, tzinfo=UTC))
    _btc_catalog(tmp_path / "d")
    a = run_backtest(cfg(), data_dir=tmp_path / "d", runs_dir=tmp_path / "r")
    b = run_backtest(cfg(), data_dir=tmp_path / "d", runs_dir=tmp_path / "r")
    assert (a.run_dir / "metrics.json").read_bytes() == (b.run_dir / "metrics.json").read_bytes()


# ---- perps and the holdout guard (T049) ----

T_INGEST = datetime(2024, 2, 1, tzinfo=UTC)
AAA_CLOSES = (100.0, 108.0, 110.0, 112.0, 114.0)
AAA_OPENS = (100.0, 102.0, 108.0, 111.0, 113.0)


def _perp_inst(max_leverage: float = 20.0, mmr: float = 0.025) -> Instrument:
    return Instrument(
        "AAAUSDT-PERP",
        "AAAUSDT",
        InstrumentKind.PERP,
        "AAA",
        "USDT",
        0.0,
        0.001,
        0.0,
        0.01,
        0.0004,
        0.0002,
        max_leverage,
        mmr,
    )


def _perp_catalog(root: Path, inst: Instrument | None = None) -> Path:
    cat = Catalog(root)
    n = len(AAA_CLOSES)
    bars = pl.DataFrame(
        {
            "ts": [datetime(2024, 1, 1 + i, tzinfo=UTC) for i in range(n)],
            "open": list(AAA_OPENS),
            "high": [max(o, c) + 3.0 for o, c in zip(AAA_OPENS, AAA_CLOSES, strict=True)],
            "low": [min(o, c) - 3.0 for o, c in zip(AAA_OPENS, AAA_CLOSES, strict=True)],
            "close": list(AAA_CLOSES),
            "volume": [10.0] * n,
            "quote_volume": [1000.0] * n,
            "trades": [1] * n,
        },
        schema=dict(KLINE_SCHEMA),
    )
    cat.write_klines("perp", "1d", "AAAUSDT", bars, (), {}, T_INGEST)
    times = [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=8 * i) for i in range(15)]
    fund = pl.DataFrame(
        {"ts": times, "rate": [0.0001] * 15, "mark_price": [100.0] * 15},
        schema=dict(FUNDING_SCHEMA),
    )
    cat.write_funding("AAAUSDT", fund, (), {}, T_INGEST)
    cat.write_instruments([inst or _perp_inst()], T_INGEST)
    return root


def perp_cfg(engine: dict[str, object] | None = None) -> RunConfig:
    return cfg(kind="perp", engine=engine, params={"buys": {"AAAUSDT-PERP": 5.0}})


def test_perp_run_funding_hand_computed(tmp_path: Path) -> None:
    from bt.runs.reader import read_run

    root = _perp_catalog(tmp_path / "data")
    res = run_backtest(perp_cfg(), data_dir=root, runs_dir=tmp_path / "runs")
    data = read_run(res.run_dir)
    # BUY 5 fills at the day-2 open. Events from day 2 08:00 to day 5 16:00 are paid on the
    # last mark: 3 @ 108 (day-2 close), 3 @ 110, 3 @ 112, then the 2 trailing events @ 114.
    rows = data.trades.filter(data.trades["event"] == "funding")
    assert rows.height == 11
    expected = 5.0 * 0.0001 * (3 * 108 + 3 * 110 + 3 * 112 + 2 * 114)
    assert rows["cash_flow"].sum() == pytest.approx(-expected, abs=1e-9)
    assert data.metrics["cost_funding_usdt"] == pytest.approx(expected, abs=1e-9)
    assert data.metrics["missing_funding"] == pytest.approx(0.0, abs=1e-12)
    assert res.liquidated is False
    assert "Perps: isolated 2x, maint 2.5%, liquidation at bar extremes of trade prices" in (
        data.report
    )


@pytest.mark.parametrize(
    ("inst", "match"),
    [
        (_perp_inst(max_leverage=1.0), "bt data instruments"),
        (_perp_inst(mmr=0.5), "maint"),
        (_perp_inst(mmr=0.0), "bt data instruments"),
    ],
)
def test_perp_margin_gates(tmp_path: Path, inst: Instrument, match: str) -> None:
    root = _perp_catalog(tmp_path / "data", inst)
    with pytest.raises(ConfigError, match=match) as ei:
        run_backtest(perp_cfg(), data_dir=root, runs_dir=tmp_path / "runs")
    assert "AAAUSDT-PERP" in str(ei.value)
    assert visible(tmp_path / "runs") == []


def test_perp_leverage_above_two_checked_against_max_leverage(tmp_path: Path) -> None:
    low = _perp_catalog(tmp_path / "low", _perp_inst(max_leverage=3.0))
    with pytest.raises(ConfigError, match="exceeds max_leverage") as ei:
        run_backtest(perp_cfg({"perp_leverage": 5.0}), data_dir=low, runs_dir=tmp_path / "r1")
    assert "AAAUSDT-PERP" in str(ei.value)
    assert visible(tmp_path / "r1") == []
    ok = _perp_catalog(tmp_path / "ok", _perp_inst(max_leverage=20.0))
    run_backtest(perp_cfg({"perp_leverage": 5.0}), data_dir=ok, runs_dir=tmp_path / "r2")


def test_perp_leverage_reaches_portfolio_only_on_perps(tmp_path: Path, spy: _Spy) -> None:
    root = _perp_catalog(tmp_path / "data")
    run_backtest(perp_cfg({"perp_leverage": 1.5}), data_dir=root, runs_dir=tmp_path / "r1")
    assert spy.pf is not None
    assert spy.pf.margin_leverage == pytest.approx(1.5, abs=1e-12)
    c = cfg(engine={"perp_leverage": 1.5})
    run_backtest(c, data_dir=FIXTURE_DIR, runs_dir=tmp_path / "r2")
    assert spy.pf is not None
    assert spy.pf.margin_leverage == pytest.approx(1.0, abs=1e-12)


def test_holdout_end_raises_before_any_io(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    c = cfg(run={"end": "2026-01-01"})
    with pytest.raises(DataSplitError):
        run_backtest(c, data_dir=tmp_path / "missing", runs_dir=runs)
    assert not runs.exists()


@pytest.mark.parametrize(("end", "allow"), [("2025-12-31", False), ("2026-01-01", True)])
def test_holdout_guard_passes(tmp_path: Path, end: str, allow: bool) -> None:
    c = cfg(run={"end": end})
    with pytest.raises(BtError) as ei:
        run_backtest(
            c, data_dir=tmp_path / "missing", runs_dir=tmp_path / "runs", allow_holdout=allow
        )
    assert not isinstance(ei.value, DataSplitError)


@pytest.mark.parametrize("flag", [False, True])
def test_cli_passes_holdout_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: bool
) -> None:
    from typer.testing import CliRunner

    import bt.cli.run as cli_run
    from bt.cli.main import app

    seen: list[bool] = []

    def fake(config: RunConfig, **kwargs: object) -> RunResult:
        seen.append(bool(kwargs["allow_holdout"]))
        raise ConfigError("stop here")

    monkeypatch.setattr(cli_run, "run_backtest", fake)
    args = [
        "run",
        "test_buy_once",
        "--set",
        "run.start=2025-01-01",
        "--set",
        "run.end=2026-01-02" if flag else "run.end=2025-06-01",
        "--set",
        "universe.symbols=['AAAUSDT']",
        "--runs-dir",
        str(tmp_path / "runs"),
        "--data-dir",
        str(tmp_path / "data"),
    ]
    CliRunner().invoke(app, [*args, "--holdout"] if flag else args)
    assert seen == [flag]


VDA: dict[str, object] = {"tax": PER_DISPOSAL_DICT}


def _record_engine_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []
    real = bt_backtest.run_engine

    def wrapper(
        strategy: Strategy,
        feed: DataFeed,
        broker: BacktestBroker,
        portfolio: Portfolio,
        log: EventLog,
        config: EngineConfig,
        *,
        tax: TaxModel | None = None,
        lots: LotBook | None = None,
    ) -> EngineResult:
        calls.append({"tax": tax, "lots": lots})
        return real(strategy, feed, broker, portfolio, log, config, tax=tax, lots=lots)

    monkeypatch.setattr(bt_backtest, "run_engine", wrapper)
    return calls


def test_per_disposal_runs_a_tax_off_pass_then_a_taxed_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _record_engine_calls(monkeypatch)
    run_backtest(cfg(costs=VDA), data_dir=FIXTURE_DIR, runs_dir=tmp_path)
    assert len(calls) == 2
    assert calls[0] == {"tax": None, "lots": None}
    assert isinstance(calls[1]["tax"], PerDisposalTax)
    assert calls[1]["lots"] is not None


def test_tax_none_runs_one_untaxed_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _record_engine_calls(monkeypatch)
    run_backtest(cfg(), data_dir=FIXTURE_DIR, runs_dir=tmp_path)
    assert calls == [{"tax": None, "lots": None}]


def test_per_disposal_config_reaches_the_model(tmp_path: Path) -> None:
    c = cfg(
        costs={
            "tax": {
                "model": "per_disposal",
                "rate": 0.2,
                "surcharge": 0.1,
                "withholding_rate": 0.02,
            }
        }
    )
    model = bt_backtest._tax_model(c)  # pyright: ignore[reportPrivateUsage]
    assert isinstance(model, PerDisposalTax)
    assert model.effective_rate == pytest.approx(0.22, abs=TOL)
    assert model is not bt_backtest._tax_model(c)  # pyright: ignore[reportPrivateUsage]
    assert isinstance(bt_backtest._tax_model(cfg()), NoTax)  # pyright: ignore[reportPrivateUsage]


def test_perp_plugin_without_on_liquidation_refused_before_any_data_read(tmp_path: Path) -> None:
    target = "tests.support.tax_plugin:flat_tax_no_liquidation"
    c = perp_cfg()
    plugin = PluginTaxConfig(target=target, params={"rate": 0.1})
    c = c.model_copy(update={"costs": c.costs.model_copy(update={"tax": plugin})})
    runs = tmp_path / "runs"
    with pytest.raises(ConfigError, match=target):
        run_backtest(c, data_dir=tmp_path / "missing", runs_dir=runs)
    assert not runs.exists()
    vda = c.model_copy(
        update={"costs": c.costs.model_copy(update={"tax": PerDisposalTaxConfig(rate=0.3)})}
    )
    tax_model = bt_backtest._tax_model  # pyright: ignore[reportPrivateUsage]
    assert isinstance(tax_model(vda), PerDisposalTax)


def test_broker_and_engine_must_share_tax_parts() -> None:
    check = bt_backtest._check_same_tax  # pyright: ignore[reportPrivateUsage]
    parts = bt_backtest._TaxParts(per_disposal(), FifoLotBook())  # pyright: ignore[reportPrivateUsage]
    other_lots = bt_backtest._TaxParts(parts.model, FifoLotBook())  # pyright: ignore[reportPrivateUsage]
    other_model = bt_backtest._TaxParts(per_disposal(), parts.lots)  # pyright: ignore[reportPrivateUsage]
    check(None, None)
    check(parts, parts)
    for broker, engine in ((parts, None), (None, parts), (parts, other_lots), (parts, other_model)):
        with pytest.raises(EngineError, match="share one tax model"):
            check(broker, engine)


def test_engine_pass_refuses_mismatched_tax_before_running() -> None:
    c = cfg(costs=VDA)
    inst = Catalog(FIXTURE_DIR).read_instruments()[0][0]
    strategy = get_strategy("test_buy_once")(BuyOnceParams(), (inst,))
    a = bt_backtest._TaxParts(per_disposal(), FifoLotBook())  # pyright: ignore[reportPrivateUsage]
    b = bt_backtest._TaxParts(per_disposal(), FifoLotBook())  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(EngineError, match="share one tax model"):
        bt_backtest._engine_pass(  # pyright: ignore[reportPrivateUsage]
            c, (inst,), strategy, cast(DataFeed, None), EngineConfig(), 1000.0, a, b
        )


def _dual_source_catalog(dst: Path, src: Path, *, drop_binance_files: bool = True) -> None:
    """Copy `src` (binance/) to `dst` and add a `mydata/` twin plus its manifest entries."""
    shutil.copytree(src, dst)
    shutil.copytree(dst / "binance", dst / "mydata")
    manifest = json.loads((dst / "manifest.json").read_text())
    for key, entry in list(manifest["files"].items()):
        new = "mydata/" + key.split("/", 1)[1]
        manifest["files"][new] = {**entry, "path": new}
    (dst / "manifest.json").write_text(json.dumps(manifest))
    if drop_binance_files:
        shutil.rmtree(dst / "binance")  # manifest still lists it; reading it would fail


def test_hash8_unchanged_without_data_source(tmp_path: Path) -> None:
    from bt.runs.reader import read_run

    res = run_backtest(cfg(), data_dir=FIXTURE_DIR, runs_dir=tmp_path)
    meta = read_run(res.run_dir).meta
    assert meta.hash8 == "3b5288f0"  # re-pinned in T090: engine.max_drawdown_kill defaults to off
    assert meta.config_sha256 == "e671e7762443f5c7df930318e55e4671279e82b88275d9672671d546948f1434"
    assert "data" not in (res.run_dir / "config.toml").read_text()


def test_several_sources_need_data_source(tmp_path: Path) -> None:
    _dual_source_catalog(tmp_path / "d", FIXTURE_DIR)
    with pytest.raises(ConfigError, match="binance") as exc:
        run_backtest(cfg(), data_dir=tmp_path / "d", runs_dir=tmp_path / "r")
    assert "mydata" in str(exc.value)
    assert visible(tmp_path / "r") == []


def test_data_source_reads_only_that_source(tmp_path: Path) -> None:
    from bt.runs.reader import read_run

    _dual_source_catalog(tmp_path / "d", FIXTURE_DIR)
    c = cfg().model_copy(update={"data": DataSection(source="mydata")})
    res = run_backtest(c, data_dir=tmp_path / "d", runs_dir=tmp_path / "r")
    data = read_run(res.run_dir)
    assert 'source = "mydata"' in (res.run_dir / "config.toml").read_text()
    # same bytes in both sources, so the same metrics as the single-source golden run
    base = run_backtest(cfg(), data_dir=FIXTURE_DIR, runs_dir=tmp_path / "b")
    assert data.metrics["final_equity_usdt_pre_tax"] == pytest.approx(
        base.metrics["final_equity_usdt_pre_tax"], abs=TOL
    )
    assert (
        data.meta.hash8 != read_run(base.run_dir).meta.hash8
    )  # data.source is part of the config hash
    assert data.meta.data_sha256 != read_run(base.run_dir).meta.data_sha256  # paths differ


def test_unknown_data_source_is_a_data_error(tmp_path: Path) -> None:
    c = cfg().model_copy(update={"data": DataSection(source="nope")})
    with pytest.raises(DataError, match="nope"):
        run_backtest(c, data_dir=FIXTURE_DIR, runs_dir=tmp_path)


def test_bad_data_source_is_a_config_error() -> None:
    with pytest.raises(ConfigError):
        DataSection(source="Bad!")


def test_sweep_workers_read_only_the_named_source(tmp_path: Path) -> None:
    from bt.research.grid import ParamGrid
    from bt.research.sweep import run_sweep
    from bt.runs.config import load_config
    from tests.support.examples import EXAMPLES_SOURCE
    from tests.support.make_crosscheck_fixture import CROSSCHECK_DIR

    _dual_source_catalog(tmp_path / "d", CROSSCHECK_DIR)
    base = load_config(
        None,
        [
            "run.strategy=ma_cross",
            f'run.strategies=["{EXAMPLES_SOURCE}"]',
            "run.start=2023-01-01",
            "run.end=2023-12-31",
            'universe.symbols=["BTCUSDT", "ETHUSDT"]',
            "universe.kind=spot",
            "data.source=mydata",
        ],
    )
    grid = ParamGrid(axes=(("fast", (5, 8)), ("slow", (20, 30))))
    r = run_sweep(base, grid, data_dir=tmp_path / "d", research_dir=tmp_path / "r", workers=2)
    assert len(r.results) == 4
    unset = base.model_copy(update={"data": DataSection()})
    with pytest.raises(ConfigError, match=r"data\.source"):
        run_sweep(unset, grid, data_dir=tmp_path / "d", research_dir=tmp_path / "r2", workers=2)


def test_report_states_derived_quote_volume(tmp_path: Path) -> None:
    from bt.runs.reader import read_run

    shutil.copytree(FIXTURE_DIR, tmp_path / "d")
    manifest = json.loads((tmp_path / "d" / "manifest.json").read_text())
    manifest["files"]["binance/spot/klines/1d/AAAUSDT.parquet"]["notes"] = {
        "quote_volume": "derived"
    }
    (tmp_path / "d" / "manifest.json").write_text(json.dumps(manifest))
    res = run_backtest(cfg(), data_dir=tmp_path / "d", runs_dir=tmp_path / "r")
    text = (res.run_dir / "report.txt").read_text()
    assert "Data: quote volume derived (not exchange-reported) for: AAAUSDT" in text
    assert read_run(res.run_dir).meta.data_notes == (
        "quote volume derived (not exchange-reported) for: AAAUSDT",
    )
    plain = run_backtest(cfg(), data_dir=FIXTURE_DIR, runs_dir=tmp_path / "p")
    assert "derived" not in (plain.run_dir / "report.txt").read_text()
