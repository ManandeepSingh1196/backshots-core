"""Tests for bt.data.validate: schemas, errors, gaps and flags."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import polars as pl
import pytest

from bt.core.errors import DataError
from bt.data.validate import (
    FUNDING_INTERVAL,
    FUNDING_SCHEMA,
    KLINE_SCHEMA,
    METRICS_SCHEMA,
    TIMEFRAME_DELTA,
    BarFlag,
    Gap,
    check_symbol,
    parse_timeframe,
    validate_funding,
    validate_klines,
    validate_metrics,
)

T0 = datetime(2024, 1, 1, tzinfo=UTC)


def D(n: int) -> datetime:  # noqa: N802
    return T0 + timedelta(days=n)


def H(n: float) -> datetime:  # noqa: N802
    return T0 + timedelta(hours=n)


def klines(rows: list[dict[str, Any]], *, ts_dtype: pl.DataType | None = None) -> pl.DataFrame:
    base: dict[str, Any] = {
        "open": 100.0,
        "high": 110.0,
        "low": 90.0,
        "close": 105.0,
        "volume": 1.0,
        "quote_volume": 100.0,
        "trades": 10,
    }
    full = [{**base, **r} for r in rows]
    schema = dict(KLINE_SCHEMA)
    if ts_dtype is not None:
        schema["ts"] = ts_dtype
    return pl.DataFrame(full, schema=schema)


def daily(days: list[int], **over: float) -> pl.DataFrame:
    return klines([{"ts": D(d), **over} for d in days])


def funding(rows: list[dict[str, Any]]) -> pl.DataFrame:
    full = [{"rate": 0.0001, "mark_price": 40000.0, **r} for r in rows]
    return pl.DataFrame(full, schema=dict(FUNDING_SCHEMA))


def fund_ts(hours: list[float]) -> pl.DataFrame:
    return funding([{"ts": H(h)} for h in hours])


def test_constants() -> None:
    assert TIMEFRAME_DELTA["1d"] == timedelta(days=1)
    assert TIMEFRAME_DELTA["4h"] == timedelta(hours=4)
    assert timedelta(hours=8) == FUNDING_INTERVAL


def test_clean_klines() -> None:
    r = validate_klines(daily(list(range(10))), "1d", "perp/klines/1d/BTCUSDT")
    assert r.ok
    assert r.dataset == "perp/klines/1d/BTCUSDT"
    assert r.rows == 10
    assert r.first_ts == D(0)
    assert r.last_ts == D(9)
    assert r.errors == ()
    assert r.gaps == ()
    assert r.flags == ()


def test_daily_gap() -> None:
    r = validate_klines(daily([0, 1, 4]), "1d", "x")
    assert r.ok
    assert r.gaps == (Gap(after_ts=D(1), before_ts=D(4), missing=2),)


def test_4h_gap_and_grid() -> None:
    df = klines([{"ts": H(h)} for h in (0, 4, 12)])
    r = validate_klines(df, "4h", "x")
    assert r.ok
    assert r.gaps == (Gap(after_ts=H(4), before_ts=H(12), missing=1),)
    off = klines([{"ts": H(h)} for h in (0, 1)])
    r2 = validate_klines(off, "4h", "x")
    assert not r2.ok
    assert any("grid" in e for e in r2.errors)
    assert r2.gaps == ()  # 00:00 and 01:00 are less than 4h apart, so no gap


def test_duplicate_and_unsorted() -> None:
    r = validate_klines(daily([0, 1, 2, 2, 3]), "1d", "x")
    assert not r.ok
    assert r.errors == ("duplicate ts: 2 rows, first 2024-01-03T00:00:00+00:00",)
    assert r.gaps == ()
    r2 = validate_klines(daily([1, 0]), "1d", "x")
    assert not r2.ok
    assert len(r2.errors) == 1
    assert "unsorted" in r2.errors[0]


def test_schema_errors() -> None:
    ms = klines([{"ts": D(0)}], ts_dtype=pl.Datetime("ms", "UTC"))
    r = validate_klines(ms, "1d", "x")
    assert len(r.errors) == 1
    assert "schema" in r.errors[0]
    no_trades = daily([0, 1]).drop("trades")
    assert "schema" in validate_klines(no_trades, "1d", "x").errors[0]
    naive = klines([{"ts": D(0).replace(tzinfo=None)}], ts_dtype=pl.Datetime("us"))
    assert "schema" in validate_klines(naive, "1d", "x").errors[0]
    reordered = daily([0]).select(
        ["open", "ts", "high", "low", "close", "volume", "quote_volume", "trades"]
    )
    assert "schema" in validate_klines(reordered, "1d", "x").errors[0]


def test_empty() -> None:
    r = validate_klines(daily([]), "1d", "x")
    assert r.errors == ("empty",)
    assert r.rows == 0
    assert r.first_ts is None
    assert r.last_ts is None


def test_price_errors() -> None:
    first = "2024-01-01T00:00:00+00:00"
    cases: list[tuple[dict[str, float], str]] = [
        ({"high": 104.0}, "high below open/close"),
        ({"low": 106.0}, "low above open/close"),
        ({"close": 0.0}, "non-positive close"),
        ({"volume": -1.0}, "negative volume"),
        ({"quote_volume": -1.0}, "negative quote_volume"),
        ({"trades": -1}, "negative trades"),
        ({"high": 80.0, "low": 95.0, "open": 90.0, "close": 90.0}, "high below low"),
    ]
    for over, msg in cases:
        errors = validate_klines(daily([0, 1], **over), "1d", "x").errors
        assert f"{msg}: 2 rows, first {first}" in errors, (over, errors)


def test_non_finite_klines() -> None:
    first = "2024-01-02T00:00:00+00:00"
    for col in ("open", "high", "low", "close", "volume", "quote_volume"):
        for bad in (float("nan"), float("inf")):
            df = klines([{"ts": D(0)}, {"ts": D(1), col: bad}])
            r = validate_klines(df, "1d", "x")
            assert not r.ok, (col, bad)
            assert f"non-finite {col}: 1 rows, first {first}" in r.errors, (col, bad, r.errors)


def test_non_finite_no_flags() -> None:
    nan_close = klines([{"ts": D(0)}, {"ts": D(1), "close": float("nan")}])
    assert all(f.reason != "jump" for f in validate_klines(nan_close, "1d", "x").flags)
    inf_close = klines([{"ts": D(0)}, {"ts": D(1), "close": float("inf")}])
    assert all(f.reason != "jump" for f in validate_klines(inf_close, "1d", "x").flags)
    inf_high = klines([{"ts": D(0), "high": float("inf")}])
    assert all(f.reason != "wide_range" for f in validate_klines(inf_high, "1d", "x").flags)


def test_non_finite_funding() -> None:
    for col in ("rate", "mark_price"):
        for bad in (float("nan"), float("inf")):
            df = funding([{"ts": H(0)}, {"ts": H(8), col: bad}])
            r = validate_funding(df, "x")
            assert not r.ok, (col, bad)
            assert any(e.startswith(f"non-finite {col}: 1 rows, first ") for e in r.errors)
    inf_rate = validate_funding(funding([{"ts": H(0), "rate": float("inf")}]), "x")
    assert inf_rate.flags == ()
    nan_rate = validate_funding(funding([{"ts": H(0), "rate": float("nan")}]), "x")
    assert nan_rate.flags == ()


def test_null_close_named() -> None:
    df = klines([{"ts": D(0)}, {"ts": D(1), "close": None}])
    r = validate_klines(df, "1d", "x")
    assert not r.ok
    assert any("close" in e and "1" in e for e in r.errors)


def _closes(closes: list[float]) -> pl.DataFrame:
    return klines(
        [{"ts": D(i), "open": c, "high": c, "low": c, "close": c} for i, c in enumerate(closes)]
    )


def test_jump_boundaries() -> None:
    assert validate_klines(_closes([100.0, 150.0]), "1d", "x").flags == ()
    assert validate_klines(_closes([100.0, 151.0]), "1d", "x").flags == (BarFlag(D(1), "jump"),)
    assert validate_klines(_closes([100.0, 50.0]), "1d", "x").flags == ()
    assert validate_klines(_closes([100.0, 49.0]), "1d", "x").flags == (BarFlag(D(1), "jump"),)


def test_wide_range_boundaries() -> None:
    ok = validate_klines(daily([0], low=50.0, high=100.0, open=60.0, close=70.0), "1d", "x")
    assert ok.flags == ()
    wide = validate_klines(daily([0], low=50.0, high=101.0, open=60.0, close=70.0), "1d", "x")
    assert wide.ok
    assert wide.flags == (BarFlag(D(0), "wide_range"),)


def test_zero_volume_flag_sorted() -> None:
    df = klines(
        [
            {"ts": D(0), "volume": 0.0, "low": 10.0, "high": 110.0, "open": 50.0, "close": 60.0},
            {"ts": D(1), "volume": 0.0, "low": 10.0, "open": 50.0, "close": 60.0},
        ]
    )
    r = validate_klines(df, "1d", "x")
    assert r.ok
    assert r.flags == (
        BarFlag(D(0), "wide_range"),
        BarFlag(D(0), "zero_volume"),
        BarFlag(D(1), "wide_range"),
        BarFlag(D(1), "zero_volume"),
    )


def test_funding_clean_and_gaps() -> None:
    r = validate_funding(fund_ts([8.0 * i for i in range(9)]), "perp/funding/BTCUSDT")
    assert r.ok
    assert r.rows == 9
    assert r.first_ts == H(0)
    assert r.last_ts == H(64)
    assert r.gaps == ()
    assert r.flags == ()
    hours = [8.0 * i for i in range(9)]
    del hours[4]
    g = validate_funding(fund_ts(hours), "x")
    assert g.ok
    assert g.gaps == (Gap(after_ts=H(24), before_ts=H(40), missing=1),)


def test_funding_tolerance_and_4h() -> None:
    jitter = funding([{"ts": T0 + timedelta(hours=8 * i, seconds=30 * i)} for i in range(5)])
    assert validate_funding(jitter, "x").gaps == ()
    mixed = fund_ts([0.0, 8.0, 12.0, 16.0, 20.0, 28.0])
    assert validate_funding(mixed, "x").gaps == ()


def test_funding_rate_flags_and_errors() -> None:
    def one(**kw: float | None) -> pl.DataFrame:
        return funding([{"ts": H(0), **kw}])

    assert validate_funding(one(rate=0.01), "x").flags == ()
    assert validate_funding(one(rate=0.0101), "x").flags == (BarFlag(H(0), "extreme_rate"),)
    assert validate_funding(one(rate=-0.0101), "x").flags == (BarFlag(H(0), "extreme_rate"),)
    assert not validate_funding(one(rate=None), "x").ok
    assert not validate_funding(one(mark_price=0.0), "x").ok
    assert validate_funding(one(mark_price=None), "x").ok


def test_funding_schema_empty_order() -> None:
    assert "schema" in validate_funding(fund_ts([0.0]).drop("rate"), "x").errors[0]
    assert validate_funding(funding([]), "x").errors == ("empty",)
    r = validate_funding(fund_ts([8.0, 0.0]), "x")
    assert "unsorted" in r.errors[0]
    d = validate_funding(fund_ts([0.0, 0.0]), "x")
    assert "duplicate" in d.errors[0]


def test_inputs_not_mutated() -> None:
    k = daily([0, 1, 4])
    f = fund_ts([0.0, 8.0])
    k0, f0 = k.clone(), f.clone()
    validate_klines(k, "1d", "x")
    validate_funding(f, "x")
    assert k.equals(k0)
    assert f.equals(f0)


def test_funding_gap_missing_at_least_one() -> None:
    near = funding([{"ts": H(0)}, {"ts": H(8) + timedelta(minutes=2)}])
    assert validate_funding(near, "x").gaps == (
        Gap(after_ts=H(0), before_ts=H(8) + timedelta(minutes=2), missing=1),
    )
    day = validate_funding(fund_ts([0.0, 24.0]), "x")
    assert day.gaps == (Gap(after_ts=H(0), before_ts=H(24), missing=2),)


def test_check_symbol_valid() -> None:
    assert check_symbol("BTCUSDT") == "BTCUSDT"
    assert check_symbol("1000SHIBUSDT") == "1000SHIBUSDT"


@pytest.mark.parametrize("bad", ["btcusdt", "../x", "B", "", "A" * 21, "BTC\n", "BTC USDT"])
def test_check_symbol_rejects(bad: str) -> None:
    with pytest.raises(DataError) as exc:
        check_symbol(bad)
    assert repr(bad) in str(exc.value) or bad in str(exc.value)


def test_funding_events_too_close() -> None:
    base = datetime(2024, 2, 29, 16, tzinfo=UTC)
    r = validate_funding(funding([{"ts": base}, {"ts": base + timedelta(milliseconds=3)}]), "x")
    assert not r.ok
    assert "too close: 1 pairs" in r.errors[0]
    assert "2024-02-29T16:00:00.003000+00:00" in r.errors[0]


def test_funding_min_spacing_boundaries() -> None:
    def pair(delta: timedelta) -> pl.DataFrame:
        return funding([{"ts": T0}, {"ts": T0 + delta}])

    assert not validate_funding(pair(timedelta(minutes=29, seconds=59)), "x").ok
    assert validate_funding(pair(timedelta(minutes=30)), "x").ok
    assert validate_funding(pair(timedelta(hours=1)), "x").ok
    assert validate_funding(fund_ts([8.0 * i for i in range(9)]), "x").ok


def spaced(spacings: list[float]) -> pl.DataFrame:
    """Funding frame whose consecutive spacings are `spacings` hours."""
    hours = [0.0]
    for sp in spacings:
        hours.append(hours[-1] + sp)
    return fund_ts(hours)


@pytest.mark.parametrize(
    ("spacings", "idx", "missing"),
    [
        ([2, 2, 4, 2, 2], 2, 1),
        ([4, 4, 8, 4, 4], 2, 1),
        ([1, 1, 4, 1], 2, 3),
        ([2, 3, 2], 1, 1),
        ([8, 16, 8], 1, 1),
        ([8, 24], 1, 2),
        ([1, 1, 1, 2], 3, 1),
        ([2, 1, 1, 1], 0, 1),
        ([4, 8], 1, 1),
    ],
)
def test_funding_inferred_gap(spacings: list[float], idx: int, missing: int) -> None:
    df = spaced(spacings)
    r = validate_funding(df, "x")
    ts = df["ts"].to_list()
    assert r.gaps == (Gap(ts[idx], ts[idx + 1], missing),)
    assert len(r.gaps) == 1
    assert r.ok


@pytest.mark.parametrize("spacings", [[8, 8, 4, 4], [4, 4, 8, 8], [4, 5, 4], [8], [2, 2, 2, 2]])
def test_funding_inferred_no_gap(spacings: list[float]) -> None:
    assert validate_funding(spaced(spacings), "x").gaps == ()


def test_funding_half_hour_spacing_no_gap() -> None:
    r = validate_funding(spaced([0.5, 1, 0.5]), "x")
    assert r.gaps == ()


def test_funding_ms_jitter_no_gap() -> None:
    ts = [T0 + timedelta(hours=8 * i) + timedelta(milliseconds=(-1) ** i * 10) for i in range(5)]
    assert validate_funding(funding([{"ts": t} for t in ts]), "x").gaps == ()
    short = T0 + timedelta(hours=8) - timedelta(seconds=0.01)
    r = validate_funding(funding([{"ts": t} for t in (T0, short, T0 + timedelta(hours=16))]), "x")
    assert r.gaps == ()


def test_null_trades_allowed_but_null_quote_volume_is_not() -> None:
    from bt.data.validate import KLINE_SCHEMA, validate_klines

    base = pl.DataFrame(
        {
            "ts": [datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 1, 2, tzinfo=UTC)],
            "open": [100.0, 100.0],
            "high": [110.0, 110.0],
            "low": [90.0, 90.0],
            "close": [105.0, 105.0],
            "volume": [1.0, 1.0],
            "quote_volume": [100.0, 100.0],
            "trades": [None, None],
        },
        schema=dict(KLINE_SCHEMA),
    )
    assert validate_klines(base, "1d", "x").errors == ()
    bad = base.with_columns(quote_volume=pl.Series([None, 100.0], dtype=pl.Float64))
    assert any("nulls in quote_volume" in e for e in validate_klines(bad, "1d", "x").errors)


def test_parse_timeframe() -> None:
    for tf in ("1d", "4h", "1h", "30m", "15m", "5m", "1m"):
        assert parse_timeframe(tf) == tf
    with pytest.raises(DataError, match="1d"):
        parse_timeframe("2h")


def test_timeframe_deltas() -> None:
    assert TIMEFRAME_DELTA["1h"] == timedelta(hours=1)
    assert TIMEFRAME_DELTA["30m"] == timedelta(minutes=30)
    assert TIMEFRAME_DELTA["15m"] == timedelta(minutes=15)
    assert TIMEFRAME_DELTA["5m"] == timedelta(minutes=5)
    assert TIMEFRAME_DELTA["1m"] == timedelta(minutes=1)


# --------------------------------------------------------------------------- metrics


def metrics(rows: list[tuple[datetime, float, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ts": pl.Series([r[0] for r in rows], dtype=pl.Datetime("us", "UTC")),
            "open_interest": [r[1] for r in rows],
            "open_interest_value": [r[2] for r in rows],
        }
    )


def M(minutes: int) -> datetime:  # noqa: N802
    return T0 + timedelta(minutes=minutes)


def test_metrics_clean_and_gap_reported_not_filled() -> None:
    df = metrics([(M(0), 1.0, 2.0), (M(5), 1.0, 2.0), (M(10), 0.0, 0.0), (M(30), 1.0, 2.0)])
    r = validate_metrics(df, "perp/metrics/X")
    assert r.ok
    assert dict(df.schema) == dict(METRICS_SCHEMA)
    assert r.gaps == (Gap(M(10), M(30), 3),)
    assert r.rows == 4


def test_metrics_errors() -> None:
    assert not validate_metrics(metrics([(M(0), -1.0, 2.0)]), "d").ok
    assert not validate_metrics(metrics([(M(0), 1.0, -2.0)]), "d").ok
    assert not validate_metrics(metrics([(M(0), float("nan"), 2.0)]), "d").ok
    assert not validate_metrics(metrics([(M(5), 1.0, 2.0), (M(5), 1.0, 2.0)]), "d").ok
    assert not validate_metrics(metrics([(M(5), 1.0, 2.0), (M(0), 1.0, 2.0)]), "d").ok
    assert not validate_metrics(metrics([]), "d").ok
    assert not validate_metrics(pl.DataFrame({"ts": [1]}), "d").ok
