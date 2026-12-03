"""Perp signals in a spot run, end to end through run_backtest (ticket T102)."""

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import ClassVar

import numpy as np
import polars as pl
import pytest
from pydantic import BaseModel

from bt.core.errors import ConfigError, DataError, StrategyError
from bt.core.types import Instrument, InstrumentKind, Order, Side
from bt.data.catalog import Catalog, ManifestEntry
from bt.data.validate import (
    FUNDING_SCHEMA,
    KLINE_SCHEMA,
    METRICS_SCHEMA,
    TIMEFRAME_DELTA,
    Timeframe,
)
from bt.engine.backtest import run_backtest
from bt.runs.config import RunConfig
from bt.runs.reader import read_run
from bt.strategy import registry
from bt.strategy.base import Intent, NoAction, Orders, Strategy, TargetWeights
from bt.strategy.context import Context
from bt.strategy.registry import register

INGESTED = datetime(2024, 3, 1, tzinfo=UTC)
FIRST = datetime(2023, 12, 20, tzinfo=UTC)
DAYS = 30
SIGNAL = "BTCUSDT-PERP"


class ProbeParams(BaseModel):
    mode: str = "ignore"  # ignore | probe | order_signal | weight_signal
    oi: bool = False


class Probe(Strategy):
    """Reads the signal every bar (mode probe) or trades it (order_signal, weight_signal)."""

    Params = ProbeParams
    seen: ClassVar[list[tuple[datetime, int, np.datetime64, np.datetime64, int]]] = []

    def __init__(self, params: BaseModel, instruments: Sequence[Instrument]) -> None:
        super().__init__(params, instruments)
        assert isinstance(params, ProbeParams)
        self._p = params
        self._i = 0

    def on_bar(self, ctx: Context) -> Intent:
        self._i += 1
        p = self._p
        if p.mode == "order_signal":
            return Orders([Order("o1", SIGNAL, Side.BUY, 0.01)])
        if p.mode == "weight_signal":
            return TargetWeights({SIGNAL: 0.1})
        if p.mode == "probe":
            n = 1 + self._i % 17
            h = ctx.history(SIGNAL, n)
            f = ctx.funding_history(SIGNAL, n)
            fts = max((e.ts for e in f), default=ctx.now)
            ets = np.datetime64(0, "us")
            if p.oi:
                ets = ctx.open_interest(SIGNAL, n).ts[-1]
            Probe.seen.append(
                (ctx.now, len(h.ts), h.ts[-1], np.datetime64(fts.replace(tzinfo=None), "us"), 0)
            )
            Probe.seen.append((ctx.now, 0, ets, np.datetime64(0, "us"), 1))
            assert ctx.symbols() == ("BTCUSDT",)
            assert ctx.is_signal(SIGNAL)
        return NoAction()


def _klines(tf: Timeframe, base: float) -> pl.DataFrame:
    delta = TIMEFRAME_DELTA[tf]
    n = DAYS * 24 * 3600 // int(delta.total_seconds())
    closes = [base + 0.5 * i for i in range(n)]
    return pl.DataFrame(
        {
            "ts": [FIRST + delta * i for i in range(n)],
            "open": closes,
            "high": [c + 1 for c in closes],
            "low": [c - 1 for c in closes],
            "close": closes,
            "volume": [10.0] * n,
            "quote_volume": [1000.0] * n,
            "trades": [5] * n,
        },
        schema=dict(KLINE_SCHEMA),
    )


def _inst(symbol: str, kind: InstrumentKind) -> Instrument:
    perp = kind is InstrumentKind.PERP
    return Instrument(
        symbol, "BTCUSDT", kind, "BTC", "USDT", 0.001, 0.001, 5.0, 0.01, 0.001, 0.001,
        5.0 if perp else 1.0,
    )  # fmt: skip


def make_data(root: Path, tf: Timeframe, metrics: bool) -> Path:
    cat = Catalog(root)
    cat.write_klines("spot", tf, "BTCUSDT", _klines(tf, 100.0), (), {}, INGESTED)
    cat.write_klines("perp", tf, "BTCUSDT", _klines(tf, 200.0), (), {}, INGESTED)
    n = 3 * DAYS
    funding = pl.DataFrame(
        {
            "ts": [FIRST + timedelta(hours=8 * i) for i in range(n)],
            "rate": [0.0001] * n,
            "mark_price": [None] * n,
        },
        schema=dict(FUNDING_SCHEMA),
    )
    cat.write_funding("BTCUSDT", funding, (), {}, INGESTED)
    if metrics:
        m = DAYS * 288
        stamps = [FIRST + timedelta(minutes=5 * i) for i in range(m)]
        df = pl.DataFrame(
            {
                "ts": stamps,
                "open_interest": [1000.0 + i for i in range(m)],
                "open_interest_value": [2000.0 + i for i in range(m)],
            },
            schema=dict(METRICS_SCHEMA),
        )
        cat.write_metrics(
            "BTCUSDT", df, ManifestEntry("", (), {}, 0, stamps[0], stamps[-1], INGESTED, "")
        )
    cat.write_instruments(
        [_inst("BTCUSDT", InstrumentKind.SPOT), _inst(SIGNAL, InstrumentKind.PERP)], INGESTED
    )
    return root


def config(
    strategy: str, tf: Timeframe, signals: tuple[str, ...], params: dict[str, object] | None = None
) -> RunConfig:
    universe: dict[str, object] = {"symbols": ["BTCUSDT"], "kind": "spot"}
    if signals:
        universe["signals"] = list(signals)
    return RunConfig.model_validate(
        {
            "run": {
                "strategy": strategy,
                "start": "2024-01-01",
                "end": "2024-01-10",
                "timeframe": tf,
                "initial_equity": 1000,
            },
            "universe": universe,
            "params": params or {},
            "costs": {"tax": {"model": "none"}},
            "engine": {"max_drawdown_kill": "off"},
        }
    )


@pytest.fixture(autouse=True)
def _probe_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))  # pyright: ignore[reportPrivateUsage]
    register("t102_probe")(Probe)
    Probe.seen.clear()


@pytest.mark.parametrize("tf", ["1d", "1h"])
def test_signal_reads_never_pass_now(tmp_path: Path, tf: Timeframe) -> None:
    data = make_data(tmp_path / "data", tf, metrics=True)
    cfg = config("t102_probe", tf, (SIGNAL,), {"mode": "probe", "oi": True})
    run_backtest(cfg, data_dir=data, runs_dir=tmp_path / "runs")
    assert len(Probe.seen) >= 2 * 9
    for now, n_rows, last_ts, fund_ts, kind in Probe.seen:
        bound = np.datetime64(now.replace(tzinfo=None), "us")
        if kind == 0:
            assert n_rows >= 1
            assert last_ts <= bound
            assert fund_ts <= bound
        else:
            assert last_ts <= bound


def test_order_on_signal_stops_the_run(tmp_path: Path) -> None:
    data = make_data(tmp_path / "data", "1d", metrics=False)
    cfg = config("t102_probe", "1d", (SIGNAL,), {"mode": "order_signal"})
    with pytest.raises(StrategyError, match="signal symbol and cannot be traded"):
        run_backtest(cfg, data_dir=data, runs_dir=tmp_path / "runs")


def test_weight_on_signal_stops_the_run(tmp_path: Path) -> None:
    data = make_data(tmp_path / "data", "1d", metrics=False)
    cfg = config("t102_probe", "1d", (SIGNAL,), {"mode": "weight_signal"})
    with pytest.raises(StrategyError, match="signal symbol and cannot be traded"):
        run_backtest(cfg, data_dir=data, runs_dir=tmp_path / "runs")


@pytest.mark.parametrize("tf", ["1d", "1h"])
def test_buy_hold_identical_with_and_without_signals(tmp_path: Path, tf: Timeframe) -> None:
    data = make_data(tmp_path / "data", tf, metrics=True)
    plain = run_backtest(config("buy_hold", tf, ()), data_dir=data, runs_dir=tmp_path / "a")
    sig = run_backtest(config("buy_hold", tf, (SIGNAL,)), data_dir=data, runs_dir=tmp_path / "b")
    a, b = read_run(plain.run_dir), read_run(sig.run_dir)
    assert a.equity.equals(b.equity)
    assert a.trades.equals(b.trades)
    assert a.orders.equals(b.orders)
    assert a.messages.equals(b.messages)
    assert a.metrics.keys() == b.metrics.keys()
    for k, v in a.metrics.items():
        assert b.metrics[k] == pytest.approx(v, abs=1e-12, nan_ok=True), k
    assert a.equity.height > 0
    assert a.meta.hash8 != b.meta.hash8  # the config differs, so does the hash


def test_signals_on_perp_run_is_config_error() -> None:
    with pytest.raises(ConfigError):
        RunConfig.model_validate(
            {
                "run": {"strategy": "buy_hold", "start": "2024-01-01", "end": "2024-01-10"},
                "universe": {"symbols": ["BTCUSDT"], "kind": "perp", "signals": [SIGNAL]},
            }
        )


def test_unknown_signal_symbol_is_data_error(tmp_path: Path) -> None:
    data = make_data(tmp_path / "data", "1d", metrics=False)
    cfg = config("buy_hold", "1d", ("ETHUSDT-PERP",))
    with pytest.raises(DataError, match="ETHUSDT-PERP"):
        run_backtest(cfg, data_dir=data, runs_dir=tmp_path / "runs")


def test_base_currency_checks_signal_quotes(tmp_path: Path) -> None:
    data = make_data(tmp_path / "data", "1d", metrics=False)
    catalog = Catalog(data)
    instruments, fetched_at = catalog.read_instruments()
    catalog.write_instruments(
        tuple(replace(i, quote="EUR") if i.symbol == SIGNAL else i for i in instruments),
        fetched_at,
    )
    cfg = config("buy_hold", "1d", (SIGNAL,))
    cfg = cfg.model_copy(update={"run": cfg.run.model_copy(update={"base_currency": "USDT"})})
    with pytest.raises(ConfigError, match=r"run\.base_currency 'USDT'.*BTCUSDT-PERP.*'EUR'"):
        run_backtest(cfg, data_dir=data, runs_dir=tmp_path / "runs")


def test_missing_metrics_adds_one_note_when_read(tmp_path: Path) -> None:
    data = make_data(tmp_path / "data", "1d", metrics=False)
    cfg = config("t102_probe", "1d", (SIGNAL,), {"mode": "probe", "oi": True})
    res = run_backtest(cfg, data_dir=data, runs_dir=tmp_path / "runs")
    notes = [n for n in read_run(res.run_dir).meta.data_notes if "open interest" in n]
    assert len(notes) == 1
    assert SIGNAL in notes[0]


def test_no_note_when_open_interest_unused(tmp_path: Path) -> None:
    data = make_data(tmp_path / "data", "1d", metrics=False)
    cfg = config("t102_probe", "1d", (SIGNAL,), {"mode": "probe", "oi": False})
    res = run_backtest(cfg, data_dir=data, runs_dir=tmp_path / "runs")
    assert not [n for n in read_run(res.run_dir).meta.data_notes if "open interest" in n]


def test_empty_signals_keeps_config_hash(tmp_path: Path) -> None:
    data = make_data(tmp_path / "data", "1d", metrics=False)
    one = run_backtest(config("buy_hold", "1d", ()), data_dir=data, runs_dir=tmp_path / "a")
    assert "signals" not in (one.run_dir / "config.toml").read_text()


def test_simulate_carries_the_open_interest_note(tmp_path: Path) -> None:
    from bt.research.simulate import simulate

    data = make_data(tmp_path / "data", "1d", metrics=False)
    cfg = config("t102_probe", "1d", (SIGNAL,), {"mode": "probe", "oi": True})
    res = simulate(cfg, data_dir=data, access="validation")
    assert len(res.notes) == 1
    assert SIGNAL in res.notes[0]
    quiet = simulate(config("buy_hold", "1d", (SIGNAL,)), data_dir=data, access="validation")
    assert quiet.notes == ()
