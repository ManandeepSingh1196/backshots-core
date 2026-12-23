"""A run on a New York calendar end to end (ticket T110) and one past midnight (T121)."""

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from bt.analytics.metrics import daily_points
from bt.core.calendar import ALWAYS_OPEN
from bt.core.errors import DataError
from bt.core.types import Instrument, InstrumentKind
from bt.data.catalog import Catalog
from bt.data.validate import KLINE_SCHEMA
from bt.engine.backtest import run_backtest
from bt.runs.config import RunConfig, calendar_of, load_config
from bt.runs.reader import read_run
from tests.support.examples import EXAMPLES_SOURCE

INGESTED_AT = dt.datetime(2025, 8, 1, tzinfo=dt.UTC)
HOLIDAY = dt.date(2025, 7, 4)
# Mon 2025-06-30 .. Fri 2025-07-11: ten weekdays, one holiday, nine trading days. EDT is UTC-4,
# so the 10:00-16:00 New York session is 14:00-20:00 UTC: six whole 1h bars a day.
DAYS = [dt.date(2025, 6, 30) + dt.timedelta(days=i) for i in range(12)]
TRADING = [d for d in DAYS if d.weekday() < 5 and d != HOLIDAY]
SYMBOLS = {"AAAUSDT": 100.0, "BBBUSDT": 50.0, "CCCUSDT": 10.0}


def _bars(days: list[dt.date], seed: int, p0: float) -> pl.DataFrame:
    ts = [
        dt.datetime(d.year, d.month, d.day, 14 + h, tzinfo=dt.UTC) for d in days for h in range(6)
    ]
    rng = np.random.default_rng(seed)
    close = np.round(p0 * np.exp(np.cumsum(rng.normal(0.0, 0.004, len(ts)))), 6)
    open_ = np.concatenate([[close[0]], close[:-1]])
    vol = np.round(rng.uniform(100.0, 1000.0, len(ts)), 3)
    return pl.DataFrame(
        {
            "ts": ts,
            "open": open_,
            "high": np.round(np.maximum(open_, close) * 1.001, 6),
            "low": np.round(np.minimum(open_, close) * 0.999, 6),
            "close": close,
            "volume": vol,
            "quote_volume": np.round(vol * close, 3),
            "trades": [100] * len(ts),
        },
        schema=dict(KLINE_SCHEMA),
    )


def _inst(sym: str) -> Instrument:
    return Instrument(
        sym, sym, InstrumentKind.SPOT, sym.removesuffix("USDT"), "USDT",
        0.001, 0.001, 5.0, 0.01, 0.001, 0.001,
    )  # fmt: skip


def _catalog(root: Path, days: list[dt.date]) -> None:
    cat = Catalog(root)
    for i, (sym, p0) in enumerate(SYMBOLS.items()):
        cat.write_klines(
            "spot", "1h", sym, _bars(days, 70 + i, p0), ("synthetic",), {}, INGESTED_AT
        )
    cat.write_instruments(tuple(_inst(s) for s in SYMBOLS), INGESTED_AT)


def _cfg(calendar: bool, session: str = "10:00-16:00") -> RunConfig:
    sets = [
        "run.strategy=ma_cross",
        f'run.strategies=["{EXAMPLES_SOURCE}"]',
        "run.start=2025-06-30",
        "run.end=2025-07-11",
        "run.timeframe=1h",
        f"universe.symbols={list(SYMBOLS)!r}".replace("'", '"'),
        "universe.kind=spot",
        "costs.slippage.model=fixed_bps",
        "costs.tax.model=none",
        "params.fast=3",
        "params.slow=8",
    ]
    if calendar:
        sets += [
            "market.calendar.tz=America/New_York",
            f'market.calendar.sessions=["{session}"]',
            f'market.calendar.holidays=["{HOLIDAY}"]',
        ]
    return load_config(None, sets)


def test_calendar_run_end_to_end(tmp_path: Path) -> None:
    _catalog(tmp_path / "data", TRADING)
    res = run_backtest(_cfg(True), data_dir=tmp_path / "data", runs_dir=tmp_path / "runs")
    assert res.metrics["missing_bars"] == pytest.approx(
        0.0, abs=1e-9
    )  # weekend and holiday are not gaps
    assert res.metrics["n_bars"] == pytest.approx(9 * 6, abs=1e-9)
    run = read_run(res.run_dir)
    ts = run.equity["ts"].to_list()
    cal = calendar_of(_cfg(True))
    # row 0 plus the last row of each of the nine trading days
    assert len(daily_points(ts, "1h", cal)) == 10
    assert "[market.calendar]" in (res.run_dir / "config.toml").read_text()


def test_bar_on_the_holiday_is_a_data_error(tmp_path: Path) -> None:
    _catalog(tmp_path / "data", sorted([*TRADING, HOLIDAY]))
    with pytest.raises(DataError, match=r"AAAUSDT.*2025-07-04T14:00:00"):
        run_backtest(_cfg(True), data_dir=tmp_path / "data", runs_dir=tmp_path / "runs")


def test_bar_outside_the_session_is_a_data_error(tmp_path: Path) -> None:
    _catalog(tmp_path / "data", TRADING)
    shifted = _cfg(True, "10:00-15:00")  # the 15:00-16:00 bar now runs past the close
    with pytest.raises(DataError, match="outside the calendar"):
        run_backtest(shifted, data_dir=tmp_path / "data", runs_dir=tmp_path / "runs")


def test_no_calendar_is_always_open(tmp_path: Path) -> None:
    _catalog(tmp_path / "data", sorted([*TRADING, HOLIDAY]))
    assert calendar_of(_cfg(False)) is ALWAYS_OPEN
    res = run_backtest(_cfg(False), data_dir=tmp_path / "data", runs_dir=tmp_path / "runs")
    assert "market" not in (res.run_dir / "config.toml").read_text()


def test_report_has_no_window_warning(tmp_path: Path) -> None:
    _catalog(tmp_path / "data", TRADING)
    res = run_backtest(_cfg(True), data_dir=tmp_path / "data", runs_dir=tmp_path / "runs")
    block = read_run(res.run_dir).report.split("Warnings\n")[1]
    # the dirty-tree line depends on the checkout, not the run
    other = [ln for ln in block.splitlines() if "working tree was dirty" not in ln]
    assert other in ([], ["No warnings."])


def test_last_bar_of_a_session_may_run_past_the_close(tmp_path: Path) -> None:
    _catalog(tmp_path / "data", TRADING)  # six bars a day, 10:00 .. 15:00 local
    res = run_backtest(
        _cfg(True, "10:00-15:30"), data_dir=tmp_path / "data", runs_dir=tmp_path / "runs"
    )  # the 15:00 bar is the 30-minute stub of the session
    assert res.metrics["n_bars"] == pytest.approx(9 * 6, abs=1e-9)
    assert "not the configured window" not in read_run(res.run_dir).report


def _daily_catalog(root: Path, days: list[dt.date]) -> None:
    cat = Catalog(root)
    for i, (sym, p0) in enumerate(SYMBOLS.items()):
        df = _bars(days, 90 + i, p0).filter(pl.col("ts").dt.hour() == 14)
        df = df.with_columns(pl.col("ts").dt.truncate("1d"))
        cat.write_klines("spot", "1d", sym, df, ("synthetic",), {}, INGESTED_AT)
    cat.write_instruments(tuple(_inst(s) for s in SYMBOLS), INGESTED_AT)


def _daily_cfg(end: str) -> RunConfig:
    return load_config(
        None,
        [
            "run.strategy=buy_hold",
            "run.start=2025-06-30",
            f"run.end={end}",
            "run.timeframe=1d",
            f"universe.symbols={list(SYMBOLS)!r}".replace("'", '"'),
            "universe.kind=spot",
            "costs.tax.model=none",
            "market.calendar.tz=America/New_York",
            'market.calendar.sessions=["09:30-16:00"]',
            f'market.calendar.holidays=["{HOLIDAY}"]',
        ],
    )


def test_daily_bars_on_trading_days_only(tmp_path: Path) -> None:
    _daily_catalog(tmp_path / "data", TRADING)
    res = run_backtest(
        _daily_cfg("2025-07-11"), data_dir=tmp_path / "data", runs_dir=tmp_path / "runs"
    )
    assert res.metrics["missing_bars"] == pytest.approx(0.0, abs=1e-9)
    assert "not the configured window" not in read_run(res.run_dir).report


def test_daily_bar_on_a_sunday_is_a_data_error(tmp_path: Path) -> None:
    _daily_catalog(tmp_path / "data", sorted([*TRADING, dt.date(2025, 7, 6)]))
    with pytest.raises(DataError, match="outside the calendar"):
        run_backtest(
            _daily_cfg("2025-07-11"), data_dir=tmp_path / "data", runs_dir=tmp_path / "runs"
        )


def test_years_is_the_wall_clock_span_with_a_calendar(tmp_path: Path) -> None:
    _catalog(tmp_path / "data", TRADING)
    res = run_backtest(_cfg(True), data_dir=tmp_path / "data", runs_dir=tmp_path / "runs")
    ts = read_run(res.run_dir).equity["ts"].to_list()
    # first bar Mon 2025-06-30 14:00 UTC, last Fri 2025-07-11 19:00 UTC: 11 days 5 hours
    assert ts[-1] - ts[0] == dt.timedelta(days=11, hours=5)
    assert res.metrics["years"] == pytest.approx((11 + 5 / 24) / 365.2425, rel=1e-12)


# --- sessions that cross midnight (T121) ---

# UTC 20:00-02:00, mon-fri. The window Tue 1 .. Sat 5 July 2025 starts in Monday's tail and ends
# in Friday's: 2 bars, then 6 for each of Tuesday to Friday.
_EVENINGS = [dt.datetime(2025, 6, 30, 20, tzinfo=dt.UTC) + dt.timedelta(days=i) for i in range(5)]
NIGHT_TS = [
    t
    for o in _EVENINGS
    for t in (o + dt.timedelta(hours=h) for h in range(6))
    if t >= dt.datetime(2025, 7, 1, tzinfo=dt.UTC)
]


def _night_catalog(root: Path, stamps: list[dt.datetime]) -> None:
    cat = Catalog(root)
    days = [dt.date(2025, 7, 1) + dt.timedelta(days=i) for i in range(len(stamps) // 6 + 1)]
    for i, (sym, p0) in enumerate(SYMBOLS.items()):
        df = (
            _bars(days, 110 + i, p0)
            .head(len(stamps))
            .with_columns(pl.Series("ts", stamps, KLINE_SCHEMA["ts"]))
        )
        cat.write_klines("spot", "1h", sym, df, ("synthetic",), {}, INGESTED_AT)
    cat.write_instruments(tuple(_inst(s) for s in SYMBOLS), INGESTED_AT)


def _night_cfg() -> RunConfig:
    return load_config(
        None,
        [
            "run.strategy=ma_cross",
            f'run.strategies=["{EXAMPLES_SOURCE}"]',
            "run.start=2025-07-01",
            "run.end=2025-07-05",
            "run.timeframe=1h",
            f"universe.symbols={list(SYMBOLS)!r}".replace("'", '"'),
            "universe.kind=spot",
            "costs.slippage.model=fixed_bps",
            "costs.tax.model=none",
            "params.fast=3",
            "params.slow=8",
            "market.calendar.tz=UTC",
            'market.calendar.sessions=["20:00-02:00"]',
        ],
    )


def test_crossing_sessions_run_end_to_end(tmp_path: Path) -> None:
    _night_catalog(tmp_path / "data", NIGHT_TS)
    res = run_backtest(_night_cfg(), data_dir=tmp_path / "data", runs_dir=tmp_path / "runs")
    assert res.metrics["n_bars"] == pytest.approx(26, abs=1e-9)
    assert res.metrics["missing_bars"] == pytest.approx(0.0, abs=1e-9)
    run = read_run(res.run_dir)
    ts = run.equity["ts"].to_list()
    # row 0, then the 01:00 bar of Monday's tail and of each later session
    assert daily_points(ts, "1h", calendar_of(_night_cfg())) == [0, 1, 7, 13, 19, 25]
    assert "not the configured window" not in run.report


def test_crossing_calendar_rejects_a_bar_after_the_tail(tmp_path: Path) -> None:
    extra = dt.datetime(2025, 7, 2, 2, tzinfo=dt.UTC)
    _night_catalog(tmp_path / "data", sorted([*NIGHT_TS, extra]))
    with pytest.raises(DataError, match=r"2025-07-02T02:00:00.*outside the calendar"):
        run_backtest(_night_cfg(), data_dir=tmp_path / "data", runs_dir=tmp_path / "runs")
