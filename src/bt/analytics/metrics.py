"""Backtest metrics: curve statistics, costs, activity and pre/after-tax keys.

Everything here is pure: no clock, no I/O, no global state.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from typing import Final
from zoneinfo import ZoneInfo

from bt.core.calendar import ALWAYS_OPEN, AlwaysOpen, Calendar, bar_day
from bt.core.clock import ensure_utc
from bt.core.errors import EngineError, InvariantError, TimezoneError
from bt.core.margin import split_close
from bt.core.rounding import QTY_REL_TOL
from bt.core.tax import TaxEvent
from bt.core.types import OrderStatus, Side
from bt.data.validate import TIMEFRAME_DELTA, Timeframe
from bt.engine.loop import EngineResult

PERIODS_PER_YEAR: Final[Mapping[Timeframe, int]] = {
    "1d": 365,
    "4h": 2190,
    "1h": 8760,
    "30m": 17520,
    "15m": 35040,
    "5m": 105120,
    "1m": 525600,
}
EXPOSURE_ABS_TOL: Final = 1e-6
BENCHMARK_KEYS: Final[tuple[str, ...]] = (
    "benchmark_total_return",
    "benchmark_cagr",
    "benchmark_sharpe",
    "benchmark_max_drawdown",
    "benchmark_correlation",
)

# Spread at or below this fraction of |mean return| is float noise, i.e. a constant return.
_ZERO_SPREAD_REL_TOL: Final = 1e-12
_NAN: Final = float("nan")
_DAY: Final = timedelta(days=1)
_MICROSECOND: Final = timedelta(microseconds=1)
_DAYS_PER_YEAR: Final = 365.0
_MEAN_YEAR: Final = timedelta(days=365.2425)  # Gregorian mean year, as in core.calendar
_TIMEFRAME_DAYS: Final[Mapping[Timeframe, float]] = {
    tf: delta / timedelta(days=1) for tf, delta in TIMEFRAME_DELTA.items()
}


def _years(stamps: Sequence[datetime], timeframe: Timeframe, calendar: Calendar) -> float:
    """AlwaysOpen: bar count x bar length / 365 days. Session calendar: wall-clock span."""
    if isinstance(calendar, AlwaysOpen):
        return (len(stamps) - 1) * _TIMEFRAME_DAYS[timeframe] / _DAYS_PER_YEAR
    return (stamps[-1] - stamps[0]) / _MEAN_YEAR


@dataclass(frozen=True, slots=True)
class CurveStats:
    """Summary statistics of one equity curve.

    Invariants: max_drawdown >= 0 and max_drawdown_days >= 0; every field is a Python float;
    undefined values are NaN.
    """

    total_return: float
    cagr: float
    vol_annual: float
    sharpe: float
    sortino: float
    max_drawdown: float
    max_drawdown_days: float
    calmar: float


def drawdown_series(equity: Sequence[float]) -> list[float]:
    """Return e / running_max - 1 for each row (always <= 0)."""
    out: list[float] = []
    peak = -math.inf
    for e in equity:
        peak = max(peak, e)
        out.append(float(e / peak - 1.0) if peak > 0 else 0.0)
    return out


_ZONEINFO_UTC: Final = ZoneInfo("UTC")


def _utc_stamps(ts: Sequence[datetime], name: str) -> list[datetime]:
    """ensure_utc over a sequence, without the per-item call when every item is plainly UTC.

    Fast path: every item is a datetime whose tzinfo is datetime.UTC or zoneinfo UTC (what
    polars returns); the items are returned as they are, which compare, hash and subtract
    exactly like their ensure_utc forms. Anything else goes through ensure_utc one by one."""
    if all(type(t) is datetime and (t.tzinfo is UTC or t.tzinfo is _ZONEINFO_UTC) for t in ts):
        return list(ts)
    return [ensure_utc(t, name) for t in ts]


def _validate(
    ts: Sequence[datetime], equity: Sequence[float]
) -> tuple[list[datetime], list[float]]:
    if len(ts) != len(equity):
        raise InvariantError(f"ts and equity lengths differ: {len(ts)} vs {len(equity)}")
    if len(equity) == 0:
        raise InvariantError("equity curve must have at least one row")
    try:
        stamps = _utc_stamps(ts, "metrics ts")
    except TimezoneError as exc:
        raise InvariantError(str(exc)) from exc
    if any(b <= a for a, b in pairwise(stamps)):
        raise InvariantError("ts must be strictly increasing")
    values = [float(e) for e in equity]
    if not all(math.isfinite(e) for e in values):
        raise InvariantError("equity must be finite")
    if values[0] <= 0:
        raise InvariantError("equity[0] must be > 0")
    return stamps, values


def daily_points(
    ts: Sequence[datetime], timeframe: Timeframe, calendar: Calendar = ALWAYS_OPEN
) -> list[int]:
    """Row indices of the daily sample: the first row plus the last row of each trading day.

    Without a calendar a bar's day is the UTC date of its close (ts + delta - 1 microsecond), so on
    1d bars every index is kept. With a session calendar it is bar_day: rows outside the sessions
    or on non-trading days (a 24/7 benchmark's) are skipped, and a session's last bar stays in its
    session's day even when it closes after local midnight. The first row is row 0, or with a
    session calendar the first in-session row, so a 24/7 benchmark's first sampled return does
    not include the hours before the first session."""
    stamps = _utc_stamps(ts, "daily_points ts")
    last: dict[date, int] = {}
    first: int | None = None
    if isinstance(calendar, AlwaysOpen):
        delta = TIMEFRAME_DELTA[timeframe]
        for i, t in enumerate(stamps):
            last[(t + delta - _MICROSECOND).date()] = i
    else:
        cache: dict[date, list[tuple[datetime, datetime]]] = {}
        for i, t in enumerate(stamps):
            d = bar_day(calendar, t, timeframe, cache)
            if d is not None:
                last[d] = i
                first = i if first is None else first
    return sorted({first or 0, *last.values()}) if len(ts) else []


def _returns(e: Sequence[float]) -> list[float]:
    out: list[float] = []
    for prev, cur in pairwise(e):
        out.append(cur / prev - 1.0)
        if cur <= 0:
            break
    return out


def _mean(x: Sequence[float]) -> float:
    return math.fsum(x) / len(x)


def _std(x: Sequence[float]) -> float:
    m = _mean(x)
    return math.sqrt(math.fsum((v - m) ** 2 for v in x) / (len(x) - 1))


def _max_dd_days(stamps: Sequence[datetime], e: Sequence[float]) -> float:
    best = timedelta(0)
    peak = e[0]
    peak_ts = stamps[0]
    underwater = False
    for i in range(1, len(e)):
        if e[i] >= peak:
            if underwater:
                best = max(best, stamps[i] - peak_ts)
                underwater = False
            peak = e[i]
            peak_ts = stamps[i]
        else:
            underwater = True
    if underwater:
        best = max(best, stamps[-1] - peak_ts)
    return best / _DAY


def curve_stats(
    ts: Sequence[datetime],
    equity: Sequence[float],
    timeframe: Timeframe,
    calendar: Calendar = ALWAYS_OPEN,
) -> CurveStats:
    """Compute CurveStats for one curve; raises InvariantError on malformed input."""
    stamps, e = _validate(ts, equity)
    p = calendar.periods_per_year("1d")  # Sharpe, vol and Sortino are on daily returns
    years = _years(stamps, timeframe, calendar)
    total_return = e[-1] / e[0] - 1.0
    if years == 0:
        cagr = _NAN
    elif e[-1] <= 0:
        cagr = -1.0
    else:
        cagr = (e[-1] / e[0]) ** (1.0 / years) - 1.0

    pts = [e[i] for i in daily_points(stamps, timeframe, calendar)]
    if pts[0] <= 0:  # wiped out before the first session: sample the loss from row 0
        pts = [e[0], *pts]
    r = _returns(pts)
    vol = sharpe = sortino = _NAN
    if p <= 0:  # no trading days a year: annualised ratios are undefined
        r = []
    if len(r) >= 2:
        sd = _std(r)
        if sd <= _ZERO_SPREAD_REL_TOL * max(abs(_mean(r)), 1e-300):
            sd = 0.0
        vol = sd * math.sqrt(p)
        if sd != 0:
            sharpe = _mean(r) / sd * math.sqrt(p)
    if r:
        downside = math.sqrt(math.fsum(min(v, 0.0) ** 2 for v in r) / len(r))
        if downside <= _ZERO_SPREAD_REL_TOL * max(abs(_mean(r)), 1e-300):
            downside = 0.0
        if downside != 0:
            sortino = _mean(r) / downside * math.sqrt(p)

    max_dd = -min(drawdown_series(e))
    calmar = _NAN if max_dd == 0 or math.isnan(cagr) else cagr / max_dd
    return CurveStats(
        total_return=float(total_return),
        cagr=float(cagr),
        vol_annual=float(vol),
        sharpe=float(sharpe),
        sortino=float(sortino),
        max_drawdown=float(max_dd),
        max_drawdown_days=float(_max_dd_days(stamps, e)),
        calmar=float(calmar),
    )


def yearly_returns(ts: Sequence[datetime], equity: Sequence[float]) -> list[tuple[int, float]]:
    """Calendar-year returns: last equity of the year over the last of the previous year."""
    stamps, e = _validate(ts, equity)
    last: dict[int, float] = {}
    for t, v in zip(stamps, e, strict=True):
        last[t.year] = v
    out: list[tuple[int, float]] = []
    base = e[0]
    for year in sorted(last):
        out.append((year, last[year] / base - 1.0))
        base = last[year]
    return out


@dataclass(frozen=True, slots=True)
class TradeReplay:
    """Chronological replay of a run's fills and liquidations.

    Invariants: `fill_realized[i]` is the realised PnL of the closing part of `result.fills[i]`
    (0 when it only opens); `pnls` holds one entry per closing fill and per liquidation, in
    replay order; n_buys and n_sells count fills by side.
    """

    n_buys: int
    n_sells: int
    pnls: tuple[float, ...]
    fill_realized: tuple[float, ...]


def _replay_order(result: EngineResult) -> list[tuple[int, int]]:
    """(kind, index) of fills (kind 0) and liquidations (kind 1), stably sorted by (ts, rank):
    liquidation at the open 1, fill 2, liquidation in the range 3."""
    rows: list[tuple[datetime, int, int, int]] = []
    for i, f in enumerate(result.fills):
        rows.append((f.ts, 2, 0, i))
    for i, liq in enumerate(result.liquidations):
        rows.append((liq.ts, 1 if liq.phase == "open" else 3, 1, i))
    rows.sort(key=lambda r: (r[0], r[1]))
    return [(r[2], r[3]) for r in rows]


def trade_replay(result: EngineResult) -> TradeReplay:
    """Replay fills and liquidations in row order, sign-aware per symbol.

    A fill's closing part realises (price - avg) * closing * sign(held); a flip counts one PnL
    and opens the rest at the fill price. A liquidation adds one PnL of -margin_lost and resets
    that symbol to flat."""
    qty: dict[str, float] = {}
    avg: dict[str, float] = {}
    n_buys = n_sells = 0
    pnls: list[float] = []
    realized = [0.0] * len(result.fills)
    for kind, i in _replay_order(result):
        if kind == 1:
            liq = result.liquidations[i]
            pnls.append(-liq.margin_lost)
            qty[liq.symbol] = 0.0
            avg[liq.symbol] = 0.0
            continue
        f = result.fills[i]
        held = qty.get(f.symbol, 0.0)
        entry = avg.get(f.symbol, 0.0)
        if f.side == Side.BUY:
            n_buys += 1
        else:
            n_sells += 1
        closing, opening = split_close(held, f.side, f.qty)
        if opening <= QTY_REL_TOL * max(abs(held), f.qty) + math.ulp(held):
            opening = 0.0  # float dust from rounding is not a new position
        remaining = held
        if closing > 0:
            sign = 1.0 if held > 0 else -1.0
            realized[i] = (f.price - entry) * closing * sign
            pnls.append(realized[i])
            remaining = held - sign * closing
            if abs(remaining) <= QTY_REL_TOL * max(abs(held), f.qty) + math.ulp(held):
                remaining = 0.0
        if opening > 0:
            new_sign = 1.0 if f.side == Side.BUY else -1.0
            total = abs(remaining) + opening
            entry = (abs(remaining) * entry + opening * f.price) / total
            remaining += new_sign * opening
        if remaining == 0.0:
            entry = 0.0
        qty[f.symbol] = remaining
        avg[f.symbol] = entry
    return TradeReplay(n_buys, n_sells, tuple(pnls), tuple(realized))


def _trade_stats(result: EngineResult) -> tuple[int, int, list[float]]:
    rep = trade_replay(result)
    return rep.n_buys, rep.n_sells, list(rep.pnls)


@dataclass(frozen=True, slots=True)
class RampFractions:
    """On- and off-ramp fees as fractions of the amount moved.

    Invariants: on and off are in [0, 1).
    """

    on: float
    off: float

    def __post_init__(self) -> None:
        for name, v in (("on", self.on), ("off", self.off)):
            if not (math.isfinite(v) and 0.0 <= v < 1.0):
                raise InvariantError(f"RampFractions.{name} must be in [0, 1), got {v!r}")


def tax_by_fiscal_year(
    taxes: Sequence[TaxEvent],
) -> list[tuple[int | None, float, float, float]]:
    """(period, disposal tax, withheld, withholding released for that period) in USDT, by period.

    The first figure is disposal + funding tax + business accruals (a net of both signs).

    The period is the model's own label (event.tax_year). A release is filed under the period it
    releases from (event.tax_year), not the one of its ts. Events with tax_year None form one
    row, last."""
    rows: dict[int | None, list[float]] = {}
    for e in taxes:
        row = rows.setdefault(e.tax_year, [0.0, 0.0, 0.0])
        if e.kind in ("disposal", "funding", "business_accrual"):
            row[0] += e.tax
        elif e.kind == "withheld":
            row[1] += e.tax
        else:
            row[2] += -e.tax
    keys = sorted(k for k in rows if k is not None)
    order: list[int | None] = [*keys, *([None] if None in rows else [])]
    return [(k, rows[k][0], rows[k][1], rows[k][2]) for k in order]


def _pre_tax_curve(result: EngineResult, pre_tax: EngineResult | None) -> list[float]:
    """The pre-tax equity curve: the shadow run's equity when given, else equity + tax_paid -
    tax_payable (the part of tax_paid not yet debited from cash).

    The shadow's snapshot timestamps must equal the result's exactly, else InvariantError."""
    snaps = result.equity
    if pre_tax is None:
        return [s.equity + s.tax_paid - s.tax_payable for s in snaps]
    shadow = pre_tax.equity
    if [s.ts for s in shadow] != [s.ts for s in snaps]:
        raise InvariantError("pre_tax run's equity timestamps differ from the result's")
    return [s.equity for s in shadow]


def _add_tax_and_ramp(m: dict[str, float], result: EngineResult, ramp: RampFractions) -> None:
    last = result.equity[-1]
    fx = m["report_fx"]
    disposals = [e for e in result.taxes if e.kind == "disposal"]
    gains = math.fsum(e.taxable_amount for e in disposals if e.taxable_amount > 0)
    business: dict[int | None, float] = {}
    for e in result.taxes:
        if e.kind == "business_accrual":
            business[e.tax_year] = business.get(e.tax_year, 0.0) + e.taxable_amount
    gains += math.fsum(v for v in business.values() if v > 0)  # a year's perp net, when positive
    m["withheld_held_end_usdt"] = float(last.withheld_held)
    m["withheld_held_end_report"] = float(last.withheld_held * fx)
    m["tax_payable_end_usdt"] = float(last.tax_payable)
    m["tax_payable_end_report"] = float(last.tax_payable * fx)
    deferred = float(result.deferred_tax)
    m["deferred_tax_usdt"] = deferred
    m["deferred_tax_report"] = float(deferred * fx)
    m["final_equity_usdt_after_tax_liquidation"] = float(
        m["final_equity_usdt_after_tax"] - deferred
    )
    m["final_equity_report_after_tax_liquidation"] = float(
        m["final_equity_report_after_tax"] - deferred * fx
    )
    m["tax_effective_rate"] = float(m["cost_tax_usdt"] / gains) if gains > 0 else _NAN
    m["n_disposals"] = float(len(disposals))
    m["n_loss_disposals"] = float(sum(e.taxable_amount <= 0 for e in disposals))
    m["ramp_on_frac"] = float(ramp.on)
    m["ramp_off_frac"] = float(ramp.off)
    fiat_in = m["initial_equity_report"] / (1.0 - ramp.on)
    m["fiat_in_report"] = float(fiat_in)
    m["cost_ramp_report"] = float(
        fiat_in - m["initial_equity_report"] + m["final_equity_report_after_tax"] * ramp.off
    )
    for sfx in ("pre_tax", "after_tax"):
        out = m[f"final_equity_report_{sfx}"] * (1.0 - ramp.off)
        m[f"fiat_out_report_{sfx}"] = float(out)
        m[f"return_after_ramp_{sfx}"] = float(out / fiat_in - 1.0)


def _charge_metrics(result: EngineResult) -> dict[str, float]:
    """Metrics of a charges run, in USDT: `charges_by_name.<name>` (every line of the name, all
    stages), `charges_intraday_by_name.<name>` (its intraday-stage lines) and
    `intraday_adjustment_usdt` (all intraday-stage lines, charges on them included). Fees in
    `cost_fees_usdt` already include every line."""
    total: dict[str, list[float]] = {}
    intraday: dict[str, list[float]] = {}
    for c in result.charges:
        total.setdefault(c.name, []).append(c.amount)
        if c.stage == "intraday":
            intraday.setdefault(c.name, []).append(c.amount)
    out: dict[str, float] = {}
    for name in sorted(total):
        out[f"charges_by_name.{name}"] = float(math.fsum(total[name]))
        out[f"charges_intraday_by_name.{name}"] = float(math.fsum(intraday.get(name, ())))
    out["intraday_adjustment_usdt"] = float(math.fsum(math.fsum(v) for v in intraday.values()))
    return out


def compute_metrics(
    result: EngineResult,
    timeframe: Timeframe,
    initial_equity: float,
    report_fx: float,
    *,
    pre_tax: EngineResult | None = None,
    ramp: RampFractions = RampFractions(0.0, 0.0),  # noqa: B008
    calendar: Calendar = ALWAYS_OPEN,
    charges: bool = False,
) -> dict[str, float]:
    """Return every metric as a flat dict of floats (NaN when undefined).

    `charges` is True for a charges run (`costs.fees = "charges"`): it adds the charge metrics,
    `intraday_adjustment_usdt` included even when the run traded nothing."""
    if result.charges and not charges:
        raise EngineError("compute_metrics: the result has charge lines but charges=False")
    snaps = result.equity
    ts = [s.ts for s in snaps]
    after = [s.equity + s.withheld_held - s.tax_payable for s in snaps]
    pre = _pre_tax_curve(result, pre_tax)
    m: dict[str, float] = {}

    for sfx, curve in (("pre_tax", pre), ("after_tax", after)):
        st = curve_stats(ts, curve, timeframe, calendar)
        for fld in fields(st):
            m[f"{fld.name}_{sfx}"] = float(getattr(st, fld.name))
        m[f"final_equity_usdt_{sfx}"] = float(curve[-1])
        m[f"final_equity_report_{sfx}"] = float(curve[-1] * report_fx)

    n = len(snaps)
    years = _years(ts, timeframe, calendar)
    m["initial_equity_usdt"] = float(initial_equity)
    m["initial_equity_report"] = float(initial_equity * report_fx)
    m["report_fx"] = float(report_fx)
    m["n_bars"] = float(n)
    m["years"] = float(years)
    m["missing_bars"] = 0.0

    last = snaps[-1]
    lines = {
        "fees": last.fees_paid,
        "slippage": last.slippage_paid,
        "funding": last.funding_paid,
        "tax": last.tax_paid,
    }
    for name, usdt in lines.items():
        m[f"cost_{name}_usdt"] = float(usdt)
        m[f"cost_{name}_report"] = float(usdt * report_fx)
        m[f"cost_{name}_frac"] = float(usdt / initial_equity)
    total = math.fsum(lines.values())
    m["cost_total_usdt"] = float(total)
    m["cost_total_report"] = float(total * report_fx)
    m["cost_total_frac"] = float(total / initial_equity)

    _add_tax_and_ramp(m, result, ramp)
    if charges:  # a charges run; venue runs keep exactly their old keys
        m.update(_charge_metrics(result))

    notional = math.fsum(f.qty * f.price for f in result.fills)
    m["traded_notional_usdt"] = float(notional)
    m["turnover_annual"] = float(notional / _mean(after) / years) if years > 0 else _NAN
    m["exposure_time"] = float(sum(s.gross_exposure > EXPOSURE_ABS_TOL for s in snaps) / n)
    # Leverage is undefined at equity <= 0, so those rows are skipped.
    lev = [s.gross_exposure / s.equity for s in snaps if s.equity > 0]
    m["avg_gross_leverage"] = float(_mean(lev)) if lev else _NAN

    n_buys, n_sells, pnls = _trade_stats(result)
    m["n_fills"] = float(len(result.fills))
    m["n_buys"] = float(n_buys)
    m["n_sells"] = float(n_sells)
    m["win_rate"] = float(sum(p > 0 for p in pnls) / len(pnls)) if pnls else _NAN
    m["avg_trade_pnl_usdt"] = float(_mean(pnls)) if pnls else _NAN

    m["n_orders"] = float(len({r.order.id for r in result.orders}))
    m["n_rejected"] = float(sum(r.status == OrderStatus.REJECTED for r in result.orders))
    m["n_canceled"] = float(sum(r.status == OrderStatus.CANCELED for r in result.orders))
    m["n_skipped"] = float(len(result.skipped))
    m["killed"] = 1.0 if result.killed_at else 0.0
    m["liquidated"] = float(result.liquidated)
    lost = math.fsum(liq.margin_lost for liq in result.liquidations)
    m["n_liquidations"] = float(len(result.liquidations))
    m["liquidation_loss_usdt"] = float(lost)
    m["liquidation_loss_report"] = float(lost * report_fx)
    m["missing_funding"] = 0.0  # run_backtest overwrites it from the funding data

    for key in BENCHMARK_KEYS:  # M4: run_backtest overwrites via analytics/benchmark.py
        m[key] = _NAN
    return m
