"""Tests for bt.analytics.metrics. All expected numbers are hand-computed."""

import math
import pickle
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pytest

from bt.analytics.metrics import (
    BENCHMARK_KEYS,
    PERIODS_PER_YEAR,
    CurveStats,
    RampFractions,
    _trade_stats,  # pyright: ignore[reportPrivateUsage]
    compute_metrics,
    curve_stats,
    daily_points,
    drawdown_series,
    tax_by_fiscal_year,
    yearly_returns,
)
from bt.core.calendar import SessionCalendar
from bt.core.errors import InvariantError
from bt.core.events import EquitySnapshot, LiquidationRecord, OrderRecord, SkippedOrder
from bt.core.tax import TaxEvent
from bt.core.types import Fill, Order, OrderStatus, Side
from bt.data.validate import TIMEFRAME_DELTA, Timeframe
from bt.engine.loop import EngineResult
from tests.support.stats import same_stats

D1 = datetime(2024, 1, 1, tzinfo=UTC)


def days(n: int, step: timedelta = timedelta(days=1)) -> list[datetime]:
    return [D1 + i * step for i in range(n)]


def test_periods_per_year() -> None:
    assert dict(PERIODS_PER_YEAR) == {
        "1d": 365,
        "4h": 2190,
        "1h": 8760,
        "30m": 17520,
        "15m": 35040,
        "5m": 105120,
        "1m": 525600,
    }


@pytest.mark.parametrize("tf", list(PERIODS_PER_YEAR))
def test_annualisation_per_timeframe(tf: Timeframe) -> None:
    n = PERIODS_PER_YEAR[tf] + 1
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    ts = [t0 + i * TIMEFRAME_DELTA[tf] for i in range(n)]
    equity = [100.0 + 100.0 * i / (n - 1) for i in range(n)]
    assert curve_stats(ts, equity, tf).cagr == pytest.approx(1.0, rel=1e-9)
    m = compute_metrics(_result(equity, ts), tf, 100.0, 1.0)
    assert m["years"] == pytest.approx(1.0, rel=1e-9)
    assert m["cagr_after_tax"] == pytest.approx(1.0, rel=1e-9)


def test_curve_a() -> None:
    e = [100.0, 110.0, 99.0, 108.9, 119.79]
    s = curve_stats(days(5), e, "1d")
    assert s.total_return == pytest.approx(0.1979, rel=1e-12)
    assert s.vol_annual == pytest.approx(0.1 * math.sqrt(365), rel=1e-9)
    assert s.sharpe == pytest.approx(0.5 * math.sqrt(365), rel=1e-9)
    assert s.sortino == pytest.approx(1.0 * math.sqrt(365), rel=1e-9)
    assert s.max_drawdown == pytest.approx(0.1, rel=1e-12)
    assert s.max_drawdown_days == 3.0
    cagr = 1.1979 ** (365 / 4) - 1
    assert s.cagr == pytest.approx(cagr, rel=1e-9)
    assert s.calmar == pytest.approx(cagr / 0.1, rel=1e-9)
    assert drawdown_series(e) == pytest.approx([0, 0, -0.1, -0.01, 0], abs=1e-12)


def test_unrecovered() -> None:
    s = curve_stats(days(4), [100, 120, 90, 96], "1d")
    assert s.max_drawdown == pytest.approx(0.25, rel=1e-12)
    assert s.max_drawdown_days == 2.0


def test_two_spells() -> None:
    s = curve_stats(days(7), [100, 90, 100, 100, 80, 85, 90], "1d")
    assert s.max_drawdown_days == 3.0
    assert s.max_drawdown == pytest.approx(0.2, rel=1e-12)


def test_cagr_exact_one_year() -> None:
    e = [100.0 + 100.0 * i / 365 for i in range(366)]
    s = curve_stats(days(366), e, "1d")
    assert s.cagr == pytest.approx(1.0, rel=1e-9)
    e4 = [100.0 + 100.0 * i / 2190 for i in range(2191)]
    s4 = curve_stats(days(2191, timedelta(hours=4)), e4, "4h")
    assert s4.cagr == pytest.approx(1.0, rel=1e-9)


def test_cagr_years_value() -> None:
    m = compute_metrics(_result(), "1d", 1000.0, 85.0)
    assert m["years"] == pytest.approx(3 / 365, rel=1e-12)
    ts = days(2191, timedelta(hours=4))
    r = _result(equity=[100.0 + 100.0 * i / 2190 for i in range(2191)], ts=ts)
    assert compute_metrics(r, "4h", 100.0, 85.0)["years"] == pytest.approx(1.0, rel=1e-12)


def test_4h_sharpe() -> None:
    e = [100.0, 110.0, 99.0, 108.9, 119.79]
    s = curve_stats(days(5, timedelta(hours=4)), e, "4h")
    # all 5 rows fall on one UTC day, so there is a single daily return: Sharpe is undefined
    assert math.isnan(s.sharpe)


def test_daily_points() -> None:
    assert daily_points(days(18, timedelta(hours=4)), "4h") == [0, 5, 11, 17]
    assert daily_points(days(5), "1d") == [0, 1, 2, 3, 4]


def test_daily_points_close_day_not_open_day() -> None:
    # a bar belongs to the UTC day it closes in: 20:00 closes at 23:59:59.999999, same day
    ts = days(8, timedelta(hours=4))
    assert daily_points(ts, "4h") == [0, 5, 7]


def test_4h_sharpe_on_daily_returns() -> None:
    e = [105.0] * 18
    e[0], e[5], e[11], e[17] = 100.0, 110.0, 99.0, 108.9
    s = curve_stats(days(18, timedelta(hours=4)), e, "4h")
    assert s.sharpe == pytest.approx(math.sqrt(365 / 12), rel=1e-9)
    assert s.vol_annual == pytest.approx(math.sqrt(365 / 75), rel=1e-9)


def test_flat_curve() -> None:
    s = curve_stats(days(3), [100, 100, 100], "1d")
    assert math.isnan(s.sharpe)
    assert s.vol_annual == 0.0
    assert math.isnan(s.sortino)
    assert s.max_drawdown == 0.0
    assert math.isnan(s.calmar)
    assert s.cagr == pytest.approx(0.0, abs=1e-12)


def test_single_row() -> None:
    s = curve_stats(days(1), [100], "1d")
    assert s.total_return == 0.0
    assert math.isnan(s.cagr)
    assert math.isnan(s.sharpe)
    assert math.isnan(s.sortino)
    assert s.max_drawdown_days == 0.0


@pytest.mark.parametrize("g", [1.1, 1.01, 1.003, 1.07])
def test_constant_growth_has_zero_spread(g: float) -> None:
    # Constant-growth returns differ only by float noise; treated as zero spread.
    s = curve_stats(days(30), [100.0 * g**i for i in range(30)], "1d")
    assert math.isnan(s.sharpe)
    assert s.vol_annual == 0.0
    assert math.isnan(s.sortino)


def test_invalid_inputs() -> None:
    with pytest.raises(InvariantError):
        curve_stats(days(2), [0, 1], "1d")
    with pytest.raises(InvariantError):
        curve_stats(days(2), [100, math.nan], "1d")
    with pytest.raises(InvariantError):
        curve_stats([D1, D1], [100, 100], "1d")
    with pytest.raises(InvariantError):
        curve_stats(days(3), [100, 100], "1d")
    with pytest.raises(InvariantError):
        curve_stats([datetime(2024, 1, 1), datetime(2024, 1, 2)], [100, 101], "1d")  # noqa: DTZ001


def test_non_positive_later_equity() -> None:
    s = curve_stats(days(3), [100, 50, 0], "1d")
    assert s.cagr == -1.0
    r = [-0.5, -1.0]
    mean = -0.75
    sd = math.sqrt(((r[0] - mean) ** 2 + (r[1] - mean) ** 2) / 1)
    assert s.sharpe == pytest.approx(mean / sd * math.sqrt(365), rel=1e-9)


def test_yearly_returns() -> None:
    ts = [
        datetime(2023, 12, 30, tzinfo=UTC),
        datetime(2023, 12, 31, tzinfo=UTC),
        datetime(2024, 1, 1, tzinfo=UTC),
        datetime(2024, 6, 1, tzinfo=UTC),
    ]
    out = yearly_returns(ts, [100, 110, 121, 99])
    assert [y for y, _ in out] == [2023, 2024]
    assert out[0][1] == pytest.approx(0.1, rel=1e-12)
    assert out[1][1] == pytest.approx(-0.1, rel=1e-12)


# ---- compute_metrics ----


def _fill(oid: str, i: int, side: Side, price: float) -> Fill:
    return Fill(oid, "AAA", D1 + timedelta(days=i), side, 1.0, price, 0.0, 0.0, False)


def _result(
    equity: list[float] | None = None,
    ts: list[datetime] | None = None,
    killed_at: datetime | None = None,
    tax: list[float] | None = None,
) -> EngineResult:
    if equity is None:
        equity = [1000.0, 1010.0, 990.0, 1002.0]
        gross = [0.0, 505.0, 495.0, 0.0]
    else:
        gross = [0.0] * len(equity)
    n = len(equity)
    taxes = tax or [0.0] * n
    snaps = tuple(
        EquitySnapshot(
            ts=(ts[i] if ts else D1 + timedelta(days=i)),
            equity=equity[i],
            cash=equity[i] - gross[i],
            gross_exposure=gross[i],
            net_exposure=gross[i],
            realized_pnl=0.0,
            fees_paid=1.5 if i == n - 1 else 0.0,
            slippage_paid=0.5 if i == n - 1 else 0.0,
            tax_paid=taxes[i],
        )
        for i in range(n)
    )
    fills = (
        _fill("b1", 1, Side.BUY, 100.0),
        _fill("b2", 1, Side.BUY, 110.0),
        _fill("s1", 2, Side.SELL, 120.0),
        _fill("s2", 3, Side.SELL, 100.0),
    )
    orders = (
        OrderRecord(D1, Order("o1", "AAA", Side.BUY, 1.0), OrderStatus.NEW),
        OrderRecord(D1, Order("o1", "AAA", Side.BUY, 1.0), OrderStatus.FILLED),
        OrderRecord(D1, Order("o2", "AAA", Side.BUY, 1.0), OrderStatus.REJECTED, "below_min_qty"),
        OrderRecord(D1, Order("o3", "AAA", Side.BUY, 1.0), OrderStatus.CANCELED, "user"),
    )
    skipped = (SkippedOrder(D1, "AAA", Side.BUY, 0.0, 100.0, "zero_qty"),)
    return EngineResult(snaps, fills, orders, skipped, (), (), killed_at, False)


def _eq(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


def test_compute_metrics_hand_built() -> None:
    m = compute_metrics(_result(), "1d", 1000.0, 85.0)
    exp = {
        "cost_fees_usdt": 1.5,
        "cost_fees_report": 127.5,
        "cost_fees_frac": 0.0015,
        "cost_slippage_report": 42.5,
        "cost_total_usdt": 2.0,
        "cost_total_report": 170.0,
        "cost_funding_usdt": 0.0,
        "cost_funding_report": 0.0,
        "cost_funding_frac": 0.0,
        "cost_tax_usdt": 0.0,
        "cost_tax_report": 0.0,
        "cost_tax_frac": 0.0,
        "n_fills": 4.0,
        "n_buys": 2.0,
        "n_sells": 2.0,
        "win_rate": 0.5,
        "avg_trade_pnl_usdt": 5.0,
        "traded_notional_usdt": 430.0,
        "exposure_time": 0.5,
        "avg_gross_leverage": 0.25,
        "final_equity_report_after_tax": 85170.0,
        "n_orders": 3.0,
        "n_rejected": 1.0,
        "n_canceled": 1.0,
        "n_skipped": 1.0,
        "killed": 0.0,
        "liquidated": 0.0,
        "n_bars": 4.0,
        "initial_equity_usdt": 1000.0,
        "initial_equity_report": 85000.0,
        "report_fx": 85.0,
        "missing_bars": 0.0,
    }
    for k, v in exp.items():
        assert m[k] == pytest.approx(v, rel=1e-12, abs=1e-12), k
    # avg_gross_leverage: (0 + 505/1010 + 495/990 + 0)/4
    assert m["years"] == pytest.approx(3 / 365, rel=1e-12)
    assert m["turnover_annual"] == pytest.approx(430 / 1000.5 / (3 / 365), rel=1e-12)
    for k, v in m.items():
        if k.endswith("_pre_tax"):
            assert _eq(v, m[k.replace("_pre_tax", "_after_tax")]), k


def test_pre_after_differ_with_tax() -> None:
    r = _result(equity=[1000.0, 1010.0, 990.0, 1002.0], tax=[0.0, 0.0, 5.0, 5.0])
    m = compute_metrics(r, "1d", 1000.0, 85.0)
    assert m["total_return_pre_tax"] - m["total_return_after_tax"] == pytest.approx(
        5 / 1000, abs=1e-12
    )
    assert m["final_equity_usdt_pre_tax"] == pytest.approx(1007.0, rel=1e-12)
    assert m["final_equity_usdt_after_tax"] == pytest.approx(1002.0, rel=1e-12)
    assert m["cost_tax_usdt"] == 5.0


_CURVE_FIELDS = [
    "total_return",
    "cagr",
    "vol_annual",
    "sharpe",
    "sortino",
    "max_drawdown",
    "max_drawdown_days",
    "calmar",
    "final_equity_usdt",
    "final_equity_report",
]
_EXPECTED_KEYS = (
    {f"{f}_{s}" for f in _CURVE_FIELDS for s in ("pre_tax", "after_tax")}
    | {
        f"{f}_{s}"
        for f in ("fiat_out_report", "return_after_ramp")
        for s in ("pre_tax", "after_tax")
    }
    | {
        "withheld_held_end_usdt",
        "tax_payable_end_usdt",
        "tax_payable_end_report",
        "deferred_tax_usdt",
        "deferred_tax_report",
        "final_equity_usdt_after_tax_liquidation",
        "final_equity_report_after_tax_liquidation",
        "withheld_held_end_report",
        "tax_effective_rate",
        "n_disposals",
        "n_loss_disposals",
        "ramp_on_frac",
        "ramp_off_frac",
        "fiat_in_report",
        "cost_ramp_report",
    }
    | {
        "initial_equity_usdt",
        "initial_equity_report",
        "report_fx",
        "n_bars",
        "years",
        "missing_bars",
    }
    | {
        f"cost_{c}_{u}"
        for c in ("fees", "slippage", "funding", "tax", "total")
        for u in ("usdt", "report", "frac")
    }
    | {"traded_notional_usdt", "turnover_annual", "exposure_time", "avg_gross_leverage"}
    | {"n_fills", "n_buys", "n_sells", "win_rate", "avg_trade_pnl_usdt"}
    | {"n_orders", "n_rejected", "n_canceled", "n_skipped"}
    | {"killed", "liquidated"}
    | {"n_liquidations", "liquidation_loss_usdt", "liquidation_loss_report", "missing_funding"}
    | {
        "benchmark_total_return",
        "benchmark_cagr",
        "benchmark_sharpe",
        "benchmark_max_drawdown",
        "benchmark_correlation",
    }
)


def test_key_set_and_types() -> None:
    m = compute_metrics(_result(), "1d", 1000.0, 85.0)
    assert set(m) == _EXPECTED_KEYS
    assert set(BENCHMARK_KEYS) == {k for k in _EXPECTED_KEYS if k.startswith("benchmark_")}
    assert all(math.isnan(m[k]) for k in BENCHMARK_KEYS)
    assert all(type(v) is float for v in m.values())


def test_killed() -> None:
    m = compute_metrics(_result(killed_at=D1 + timedelta(days=2)), "1d", 1000.0, 85.0)
    assert m["killed"] == 1.0


def test_purity_and_pickle() -> None:
    r = _result()
    a = compute_metrics(r, "1d", 1000.0, 85.0)
    b = compute_metrics(r, "1d", 1000.0, 85.0)
    assert a.keys() == b.keys()
    assert all(_eq(a[k], b[k]) for k in a)
    s = curve_stats(days(5), [100, 110, 99, 108.9, 119.79], "1d")
    t = pickle.loads(pickle.dumps(s))
    assert isinstance(t, CurveStats)
    assert t == s


def test_timeframe_type_is_literal() -> None:
    tf: Timeframe = "4h"
    assert tf in PERIODS_PER_YEAR


# ---- perps (T049): sign-aware replay, funding and liquidation metrics ----


def _pfill(oid: str, day: int, side: Side, qty: float, price: float, sym: str = "AAA-PERP") -> Fill:
    return Fill(oid, sym, D1 + timedelta(days=day), side, qty, price, 0.0, 0.0, False)


def _liq(
    day: int, qty: float, lost: float, phase: str = "range", sym: str = "AAA-PERP"
) -> LiquidationRecord:
    return LiquidationRecord(
        D1 + timedelta(days=day),
        sym,
        qty,
        100.0,
        50.0,
        49.0,
        100.0 - lost / abs(qty) * (1 if qty > 0 else -1),
        lost,
        "open" if phase == "open" else "range",
    )


def _perp_result(
    fills: tuple[Fill, ...],
    liqs: tuple[LiquidationRecord, ...] = (),
    funding_paid: float = 0.0,
) -> EngineResult:
    snaps = tuple(
        EquitySnapshot(
            ts=D1 + timedelta(days=i),
            equity=1000.0,
            cash=1000.0,
            gross_exposure=0.0,
            net_exposure=0.0,
            realized_pnl=0.0,
            fees_paid=0.0,
            slippage_paid=0.0,
            funding_paid=funding_paid if i == 3 else 0.0,
        )
        for i in range(4)
    )
    return EngineResult(
        snaps, fills, (), (), (), (), None, bool(liqs), liquidations=liqs, perp=True
    )


def test_trade_stats_short_round_trip() -> None:
    r = _perp_result((_pfill("a", 0, Side.SELL, 5.0, 99.9), _pfill("b", 1, Side.BUY, 5.0, 103.103)))
    n_buys, n_sells, pnls = _trade_stats(r)
    assert (n_buys, n_sells) == (1, 1)
    assert pnls == pytest.approx([-16.015], abs=1e-9)


def test_trade_stats_flip() -> None:
    r = _perp_result(
        (
            _pfill("a", 0, Side.BUY, 1.0, 100.0),
            _pfill("b", 1, Side.SELL, 3.0, 110.0),
            _pfill("c", 2, Side.BUY, 2.0, 105.0),
        )
    )
    _, _, pnls = _trade_stats(r)
    # flip: +10 on the long, then the short 2 @ 110 is covered @ 105: +10
    assert pnls == pytest.approx([10.0, 10.0], abs=1e-9)


def test_reentry_after_liquidation_resets_average() -> None:
    r = _perp_result(
        (
            _pfill("a", 0, Side.BUY, 10.0, 100.0),
            _pfill("b", 2, Side.BUY, 5.0, 60.0),
            _pfill("c", 3, Side.SELL, 5.0, 70.0),
        ),
        (_liq(1, 10.0, 500.0),),
    )
    _, _, pnls = _trade_stats(r)
    assert pnls == pytest.approx([-500.0, 50.0], abs=1e-9)
    m = compute_metrics(r, "1d", 1000.0, 85.0)
    assert m["win_rate"] == pytest.approx(0.5, abs=1e-12)


def test_liquidation_without_sell() -> None:
    r = _perp_result((_pfill("a", 0, Side.BUY, 10.0, 100.0),), (_liq(1, 10.0, 499.5),))
    n_buys, n_sells, pnls = _trade_stats(r)
    assert (n_buys, n_sells, len(pnls)) == (1, 0, 1)
    m = compute_metrics(r, "1d", 1000.0, 85.0)
    assert m["win_rate"] == pytest.approx(0.0, abs=1e-12)
    assert m["n_liquidations"] == 1.0
    assert m["liquidation_loss_usdt"] == pytest.approx(499.5, abs=1e-9)
    assert m["liquidation_loss_report"] == pytest.approx(42457.5, abs=1e-6)
    assert m["cost_total_usdt"] == pytest.approx(0.0, abs=1e-12)  # a loss, not a cost
    assert m["missing_funding"] == 0.0


def test_funding_cost_net_and_negative() -> None:
    m = compute_metrics(_perp_result((), funding_paid=1.368), "1d", 1000.0, 85.0)
    assert m["cost_funding_usdt"] == pytest.approx(1.368, abs=1e-12)
    assert m["cost_funding_frac"] == pytest.approx(0.001368, abs=1e-12)
    assert m["cost_total_usdt"] == pytest.approx(1.368, abs=1e-12)
    m2 = compute_metrics(_perp_result((), funding_paid=-0.684), "1d", 1000.0, 85.0)
    assert m2["cost_funding_usdt"] == pytest.approx(-0.684, abs=1e-12)
    assert m2["cost_total_usdt"] == pytest.approx(-0.684, abs=1e-12)


def test_liquidation_orders_in_replay_by_phase() -> None:
    # open-phase liquidation precedes a same-ts fill; a range-phase one follows it
    fills = (_pfill("a", 0, Side.BUY, 10.0, 100.0), _pfill("b", 1, Side.BUY, 5.0, 60.0))
    r = _perp_result(fills, (_liq(1, 10.0, 500.0, "open"),))
    assert _trade_stats(r)[2] == pytest.approx([-500.0], abs=1e-9)
    r2 = _perp_result(fills, (_liq(1, 10.0, 500.0, "range"),))
    # range liquidation after the day-1 BUY: the replay is flat afterwards either way
    assert _trade_stats(r2)[2] == pytest.approx([-500.0], abs=1e-9)


# ---- T072: tax, withholding and ramp ----


def _tax_result(tds: float = 0.0, eq: float = 1049.01) -> EngineResult:
    snaps = tuple(
        EquitySnapshot(D1 + timedelta(days=i), eq, eq, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.92, tds)
        for i in range(3)
    )
    ev = (
        TaxEvent(D1, "AAA", "disposal", 35.0, 10.92, 2024),
        TaxEvent(D1, "AAA", "withheld", 210.0, 2.10, 2024),
        TaxEvent(D1, "BBB", "disposal", 0.0, 0.0, 2024),
        TaxEvent(D1, "BBB", "withheld", 60.0, 0.60, 2024),
        TaxEvent(D1 + timedelta(days=400), "AAA", "withholding_released", 2.70, -2.70, 2024),
    )
    return EngineResult(snaps, (), (), (), (), (), None, False, taxes=ev)


def test_ramp_hand_numbers() -> None:
    r = _result([1000.0, 1411.7647058823, 1411.7647058823])
    m = compute_metrics(r, "1d", 1176.4705882353, 85.0, ramp=RampFractions(0.01, 0.01))
    assert m["initial_equity_report"] == pytest.approx(100000.0, abs=1e-6)
    assert m["fiat_in_report"] == pytest.approx(101010.10101, abs=1e-4)
    assert m["fiat_out_report_after_tax"] == pytest.approx(118800.0, abs=1e-4)
    assert m["cost_ramp_report"] == pytest.approx(2210.10101, abs=1e-4)
    assert m["return_after_ramp_after_tax"] == pytest.approx(0.17612, abs=1e-5)
    assert m["ramp_on_frac"] == 0.01
    z = compute_metrics(r, "1d", 1176.4705882353, 85.0)
    assert z["fiat_in_report"] == pytest.approx(100000.0, abs=1e-6)
    assert z["fiat_out_report_after_tax"] == pytest.approx(120000.0, abs=1e-4)
    assert z["cost_ramp_report"] == pytest.approx(0.0, abs=1e-6)


def test_after_tax_curve_adds_tds_and_shadow_is_pre_tax() -> None:
    r = _tax_result(tds=1.30)
    shadow_snaps = tuple(
        replace(s, equity=1059.67, tax_paid=0.0, withheld_held=0.0) for s in r.equity
    )
    m = compute_metrics(r, "1d", 1000.0, 85.0, pre_tax=replace(r, equity=shadow_snaps))
    assert m["final_equity_usdt_after_tax"] == pytest.approx(1050.31, abs=1e-9)
    assert m["final_equity_usdt_pre_tax"] == pytest.approx(1059.67, abs=1e-9)
    old = compute_metrics(r, "1d", 1000.0, 85.0)
    assert old["final_equity_usdt_pre_tax"] == pytest.approx(1049.01 + 10.92, abs=1e-9)


def test_tax_by_fiscal_year() -> None:
    rows = tax_by_fiscal_year(_tax_result().taxes)
    assert len(rows) == 1
    assert rows[0][0] == 2024
    assert rows[0][1:] == pytest.approx((10.92, 2.70, 2.70), abs=1e-9)
    loose = TaxEvent(D1, "A", "disposal", 1.0, 0.3)
    rows = tax_by_fiscal_year([loose, *_tax_result().taxes])
    assert [r[0] for r in rows] == [2024, None]
    assert rows[1][1:] == pytest.approx((0.3, 0.0, 0.0), abs=1e-12)


def test_tax_keys() -> None:
    m = compute_metrics(_tax_result(tds=1.30), "1d", 1000.0, 85.0)
    assert m["cost_tax_usdt"] == pytest.approx(10.92, abs=1e-12)
    assert m["cost_tax_report"] == pytest.approx(928.20, abs=1e-9)
    assert m["withheld_held_end_usdt"] == pytest.approx(1.30, abs=1e-12)
    assert m["withheld_held_end_report"] == pytest.approx(110.5, abs=1e-9)
    assert m["n_disposals"] == 2.0
    assert m["n_loss_disposals"] == 1.0
    assert m["tax_effective_rate"] == pytest.approx(0.312, abs=1e-12)
    assert math.isnan(compute_metrics(_result(), "1d", 1000.0, 85.0)["tax_effective_rate"])


def test_mismatched_shadow_timestamps() -> None:
    r = _tax_result()
    shadow = replace(r, equity=r.equity[:2])
    with pytest.raises(InvariantError):
        compute_metrics(r, "1d", 1000.0, 85.0, pre_tax=shadow)
    shifted = tuple(replace(s, ts=s.ts + timedelta(hours=1)) for s in r.equity)
    with pytest.raises(InvariantError):
        compute_metrics(r, "1d", 1000.0, 85.0, pre_tax=replace(r, equity=shifted))


def test_tax_free_result_pre_tax_equals_after_tax() -> None:
    m = compute_metrics(_result(), "1d", 1000.0, 85.0)
    assert m["final_equity_usdt_pre_tax"] == m["final_equity_usdt_after_tax"]
    assert m["cost_tax_usdt"] == 0.0
    assert m["n_disposals"] == 0.0


def test_report_values_are_quote_values_times_fx() -> None:
    usd = compute_metrics(_result(), "1d", 1000.0, 1.0)
    inr = compute_metrics(_result(), "1d", 1000.0, 85.0)
    assert usd["final_equity_report_after_tax"] == pytest.approx(
        usd["final_equity_usdt_after_tax"], abs=1e-9
    )
    assert inr["cost_total_report"] == pytest.approx(85.0 * inr["cost_total_usdt"], abs=1e-9)
    assert inr["initial_equity_report"] == pytest.approx(85_000.0, abs=1e-9)


def test_zoneinfo_utc_stamps_match_plain_utc() -> None:
    from zoneinfo import ZoneInfo

    base = datetime(2024, 1, 1, tzinfo=UTC)
    plain = [base + timedelta(days=i) for i in range(5)]
    zoned = [t.astimezone(ZoneInfo("UTC")) for t in plain]
    eq = [100.0, 101.0, 99.0, 102.0, 103.0]
    assert same_stats(curve_stats(zoned, eq, "1d"), curve_stats(plain, eq, "1d"))
    assert daily_points(zoned, "1d") == daily_points(plain, "1d")


def test_non_utc_stamps_are_still_rejected() -> None:
    from zoneinfo import ZoneInfo

    ts = [datetime(2024, 1, 1 + i, tzinfo=ZoneInfo("Asia/Kolkata")) for i in range(3)]
    with pytest.raises(InvariantError):
        curve_stats(ts, [100.0, 101.0, 102.0], "1d")


def test_deferred_tax_keys_and_liquidation_value() -> None:
    # MTM after-tax final 1100, deferred 31.2: liquidation value 1068.8 (report: x 85).
    base = _tax_result(eq=1100.0)
    r = replace(base, deferred_tax=31.2)
    m = compute_metrics(r, "1d", 1000.0, 85.0)
    assert m["deferred_tax_usdt"] == pytest.approx(31.2, abs=1e-12)
    assert m["final_equity_usdt_after_tax"] == pytest.approx(1100.0, abs=1e-9)
    assert m["final_equity_usdt_after_tax_liquidation"] == pytest.approx(1068.8, abs=1e-9)
    assert m["final_equity_report_after_tax_liquidation"] == pytest.approx(1068.8 * 85, abs=1e-6)
    plain = compute_metrics(base, "1d", 1000.0, 85.0)  # close_at_end or no tax: deferred 0
    assert plain["deferred_tax_usdt"] == 0.0
    assert plain["final_equity_usdt_after_tax_liquidation"] == plain["final_equity_usdt_after_tax"]
    assert (
        plain["final_equity_report_after_tax_liquidation"] == plain["final_equity_report_after_tax"]
    )


def test_tax_payable_lowers_the_after_tax_and_pre_tax_curves() -> None:
    snaps = tuple(
        EquitySnapshot(
            D1 + timedelta(days=i), 1000.0, 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 300.0, 0.0, 120.0
        )
        for i in range(3)
    )
    r = EngineResult(snaps, (), (), (), (), (), None, False)
    m = compute_metrics(r, "1d", 1000.0, 85.0)
    assert m["final_equity_usdt_after_tax"] == pytest.approx(880.0, abs=1e-9)
    assert m["final_equity_usdt_pre_tax"] == pytest.approx(1000.0 + 300.0 - 120.0, abs=1e-9)
    assert m["tax_payable_end_usdt"] == pytest.approx(120.0, abs=1e-12)


# --- T111: annualisation from the calendar ---

_NY_WEEK = {wd: ((time(9, 30), time(16, 0)),) for wd in range(5)}
_NY = ZoneInfo("America/New_York")
# One weekday holiday: P = 5 * 365.2425 / 7 - 1 trading days a year.
_P_NY = 5 * 365.2425 / 7 - 1
_NY_CAL = SessionCalendar(_NY, _NY_WEEK, frozenset({date(2024, 7, 4)}), {})


def test_session_calendar_sharpe_vol_sortino_use_trading_days() -> None:
    # Mon 2024-01-01 .. Fri 2024-01-05 daily bars; returns +10%, -5%, +10%, -10%.
    equity = [100.0, 110.0, 104.5, 114.95, 103.455]
    r = [0.10, 104.5 / 110.0 - 1, 114.95 / 104.5 - 1, 103.455 / 114.95 - 1]
    mean = sum(r) / 4
    sd = math.sqrt(sum((x - mean) ** 2 for x in r) / 3)
    down = math.sqrt(sum(min(x, 0.0) ** 2 for x in r) / 4)
    st = curve_stats(days(5), equity, "1d", _NY_CAL)
    assert st.sharpe == pytest.approx(mean / sd * math.sqrt(_P_NY), rel=1e-12)
    assert st.vol_annual == pytest.approx(sd * math.sqrt(_P_NY), rel=1e-12)
    assert st.sortino == pytest.approx(mean / down * math.sqrt(_P_NY), rel=1e-12)
    always = curve_stats(days(5), equity, "1d")
    assert always.sharpe == pytest.approx(mean / sd * math.sqrt(365.0), rel=1e-12)


def test_session_calendar_cagr_spans_wall_clock() -> None:
    # Two stamps 365.2425 days apart (the mean year); equity doubles -> CAGR 1.0.
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    ts = [t0, t0 + timedelta(days=365.2425)]
    cal = SessionCalendar(_NY, _NY_WEEK, frozenset(), {})
    st = curve_stats(ts, [100.0, 200.0], "1d", cal)
    assert st.cagr == pytest.approx(1.0, abs=1e-12)


def test_zero_trading_day_calendar_gives_nan() -> None:
    cal = SessionCalendar(_NY, {}, frozenset(), {})
    st = curve_stats(days(5), [100.0, 110.0, 104.5, 114.95, 103.455], "1d", cal)
    assert all(math.isnan(v) for v in (st.sharpe, st.vol_annual, st.sortino))
