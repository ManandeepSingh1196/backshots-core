"""Terminal report: header, metrics, costs, activity, yearly returns, ASCII equity, warnings."""

import json
import math
import re
import textwrap
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Final

import plotext  # pyright: ignore[reportMissingTypeStubs]
import polars as pl

from bt.analytics.metrics import yearly_returns
from bt.core.calendar import AlwaysOpen, daily_bar_day
from bt.core.events import DelistRecord, TransferRecord
from bt.data.validate import TIMEFRAME_DELTA
from bt.research.splits import Splits, splits_lines
from bt.runs.config import RunConfig, calendar_of, universe_symbols
from bt.runs.meta import RunMeta

SURVIVORSHIP_NOTE: Final = (
    "Survivorship: fixed universe; assets delisted during the window are left out."
)
TAX_NOT_MODELLED: Final = "tax not modelled; after-tax = pre-tax"
PRE_TAX_NOTE: Final = (
    "Pre-tax = a separate run with tax off; it keeps more cash, so its trade sizes differ."
)
TAX_NOTE: Final = (
    "Tax: each sale's gain is taxed on its own, at the sale; losses never offset. "
    "Tax withheld at a sale is released after the tax year ends."
)
NO_RAMP_LINE: Final = "ramp: none (zero, assumed)"
SKIP_WARN_FRAC: Final = 0.05
WARNING_PREFIX: Final = "WARNING: "

DELIST_MARK: Final = " delisted while held: "
TRANSFER_MARK: Final = " UTC transfer: "
STALE_DATA_WARNING: Final = (
    "a symbol whose data simply stops early (for example a stale catalog) is treated as delisted."
)

_MIN_WIDTH: Final = 80
_CHART_HEIGHT: Final = 12
_AXIS_DATE: Final = "%Y-%m-%d"
_DATE_LABEL: Final = re.compile(r"\d{4}-\d{2}-\d{2}")
_NA: Final = "n/a"
_NO_POINTS: Final = "(not enough points to plot)"
_FY_KEY: Final = re.compile(
    r"^(tax|funding_tax|withheld|withheld_released)_period_(\d+|none)_usdt$"
)
_ANSI: Final = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_DAY: Final = timedelta(days=1)
_MICRO: Final = timedelta(microseconds=1)
_EPOCH: Final = datetime(1970, 1, 1, tzinfo=UTC)


def _fin(x: float) -> bool:
    return math.isfinite(x)


def _pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}%" if _fin(x) else _NA


def _num(x: float, fmt: str) -> str:
    return format(x, fmt) if _fin(x) else _NA


def _money(x: float, currency: str = "") -> str:
    if not _fin(x):
        return _NA
    return f"{x:,.2f} {currency}" if currency else f"{x:,.2f}"


def _usdt(x: float) -> str:
    return f"{x:,.2f}" if _fin(x) else _NA


def _count(x: float) -> str:
    return str(int(x)) if _fin(x) else _NA


def _untaxed(config: RunConfig) -> bool:
    """True when the tax model is none: after-tax cells then equal the pre-tax ones."""
    return config.costs.tax.model == "none"


def _g(m: Mapping[str, float], key: str) -> float:
    return m.get(key, math.nan)


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """Fixed-width table: first column left-aligned, the rest right-aligned."""
    grid = [list(header), *[list(r) for r in rows]]
    widths = [max(len(r[i]) for r in grid) for i in range(len(header))]

    def fmt(r: Sequence[str]) -> str:
        cells = [r[0].ljust(widths[0])] + [
            c.rjust(w) for c, w in zip(r[1:], widths[1:], strict=True)
        ]
        return " | ".join(cells).rstrip()

    rule = "-+-".join("-" * w for w in widths)
    return [fmt(grid[0]), rule, *[fmt(r) for r in grid[1:]]]


def _wrap(text: str, width: int) -> list[str]:
    return [ln.rstrip() for ln in textwrap.wrap(text, width=width, subsequent_indent="  ")]


def _ascii_equity(
    ts: Sequence[datetime],
    values: Sequence[float],
    width: int,
    height: int = _CHART_HEIGHT,
) -> str:
    if len(values) < 2 or len(ts) != len(values):
        return _NO_POINTS
    f: Any = plotext.figure  # plotext ships no type hints
    try:
        f.clear()
        f.plot_size(width, height)
        f.date().activate(form=_AXIS_DATE)
        f.draw(f.signal([t.strftime(_AXIS_DATE) for t in ts], list(values)).lines())
        raw = str(f.build().string(colorless=True))
    finally:
        f.clear()
    lines = [ln.rstrip() for ln in _ANSI.sub("", raw).splitlines()]
    if lines:
        lines[-1] = _dedupe_dates(lines[-1])
    return "\n".join(lines)


def _dedupe_dates(axis: str) -> str:
    """Blank every date label that repeats the one before it (short windows tick sub-daily)."""
    seen: str | None = None

    def keep(m: re.Match[str]) -> str:
        nonlocal seen
        label, repeat = m.group(0), m.group(0) == seen
        seen = label
        return " " * len(label) if repeat else label

    return _DATE_LABEL.sub(keep, axis).rstrip()


def _has_perp(config: RunConfig) -> bool:
    return any(m == "perp" for m, _ in universe_symbols(config))


def _universe_line(config: RunConfig) -> str:
    """`universe A, B (kind)`; a mixed universe lists its spot and perp symbols apart."""
    pairs = universe_symbols(config)
    spot = [s for m, s in pairs if m == "spot"]
    perp = [s for m, s in pairs if m == "perp"]
    if spot and perp:
        return f"universe spot {', '.join(spot)}; perp {', '.join(perp)} (mixed)"
    names = [s for _, s in pairs]
    return f"universe {', '.join(names)} ({pairs[0][0]})"


def _header(
    config: RunConfig, metrics: Mapping[str, float], meta: RunMeta, width: int
) -> list[str]:
    run = config.run
    params = ", ".join(f"{k}={json.dumps(v)}" for k, v in config.params.items()) or "(none)"
    commit = (meta.git_commit or "unknown")[:10] + (" (dirty)" if meta.git_dirty else "")
    cost = config.costs
    out = [f"backshots run {meta.run_id}"]
    out += _wrap(f"strategy {run.strategy}  params {params}", width)
    out += _wrap(
        f"window {run.start} → {run.end} ({_count(metrics['n_bars'])} bars, {run.timeframe})",
        width,
    )
    out += _wrap(_universe_line(config), width)
    capital = f"capital {_usdt(metrics['initial_equity_usdt'])} USDT"
    if run.report_currency != "USDT":
        capital += (
            f" (= {_money(metrics['initial_equity_report'])} {run.report_currency}"
            f" at {run.report_fx:g} {run.report_currency}/USDT)"
        )
    out += _wrap(capital, width)
    out += _wrap(
        f"costs fees={cost.fees}  slippage={cost.slippage.model} {cost.slippage.bps:g}"
        f"  tax={cost.tax.model}",
        width,
    )
    if config.engine.signal_delay_bars > 0:
        out.append(f"Signal delay: {config.engine.signal_delay_bars} bar(s)")
    if config.engine.max_drawdown_kill == "off":
        out.append("Drawdown kill switch: off (set engine.max_drawdown_kill to enable)")
    tax = cost.tax
    if tax.model == "plugin":
        tax_line = f"tax: {tax.model} {tax.target}"
    elif tax.model == "yearly_net":
        tax_line = f"tax: {tax.model} (sensitivity: contested reading)"
    else:
        tax_line = f"tax: {tax.model}"
    out += _wrap(tax_line, width)
    if _has_perp(config):
        maint = _pct(metrics.get("maint_margin_rate", math.nan), 1)
        out += _wrap(
            f"Perps: isolated {config.engine.perp_leverage:g}x, maint {maint}, "
            "liquidation at bar extremes of trade prices",
            width,
        )
    for line in splits_lines(Splits.from_config(config)):
        out += _wrap(line, width)
    out.append(f"code {commit}  hash {meta.hash8}")
    out.append(SURVIVORSHIP_NOTE)
    for note in meta.data_notes:
        if DELIST_MARK not in note and TRANSFER_MARK not in note:  # own sections
            out += _wrap(f"Data: {note}", width)
    return out


def _num_text(x: float) -> str:
    return format(round(x, 8), "f").rstrip("0").rstrip(".") if x != 0 else "0"


def delist_note(rec: DelistRecord) -> str:
    """The one report line of a delisting while held, kept in RunMeta.data_notes."""
    how = "" if rec.mark == "zero" else ", sold at last close"
    return (
        f"{rec.symbol}{DELIST_MARK}{_num_text(rec.qty)} @ {_num_text(rec.last_price)}{how}, "
        f"value lost {_num_text(rec.value_lost)}"
    )


def transfer_note(rec: TransferRecord) -> str:
    """One row of the report's transfers table, kept in RunMeta.data_notes."""
    outcome = rec.status if not rec.reason else f"{rec.status}: {rec.reason}"
    amount = f"{_num_text(rec.amount)} USDT to {rec.to}"
    return f"{rec.ts:%Y-%m-%d %H:%M}{TRANSFER_MARK}{amount} ({outcome})"


def _books(m: Mapping[str, float], meta: RunMeta, width: int) -> list[str]:
    """Mixed runs: each book's balance at the end, then the transfers table."""
    out = ["Books"]
    out += _wrap(
        f"at the end: spot cash {_usdt(_g(m, 'spot_cash_end_usdt'))} USDT, "
        f"perp wallet {_usdt(_g(m, 'perp_wallet_end_usdt'))} USDT, "
        f"posted margin {_usdt(_g(m, 'perp_margin_end_usdt'))} USDT",
        width,
    )
    notes = [n for n in meta.data_notes if TRANSFER_MARK in n]
    if not notes:
        out.append("transfers: none")
    for note in notes:
        out += _wrap(f"transfer {note.replace(TRANSFER_MARK, ' UTC ')}", width)
    return out


def _has_delistings(meta: RunMeta) -> bool:
    return any(DELIST_MARK in n for n in meta.data_notes)


def _delistings(meta: RunMeta, width: int) -> list[str]:
    notes = [n for n in meta.data_notes if DELIST_MARK in n]
    out = ["Delistings"]
    for note in notes:
        out += _wrap(note, width)
    return out


def _performance(config: RunConfig, m: Mapping[str, float], width: int) -> list[str]:
    bench = {
        "total_return": m["benchmark_total_return"],
        "cagr": m["benchmark_cagr"],
        "sharpe": m["benchmark_sharpe"],
        "max_drawdown": m["benchmark_max_drawdown"],
    }

    untaxed = _untaxed(config)

    def row(label: str, key: str, fmt: str, bkey: str | None = None) -> list[str]:
        cells: list[str] = []
        for sfx in ("pre_tax", "after_tax"):
            v = m[f"{key}_pre_tax" if untaxed and sfx == "after_tax" else f"{key}_{sfx}"]
            if fmt == "pct":
                cells.append(_pct(v))
            elif fmt == "money":
                cells.append(_money(v))
            else:
                cells.append(_num(v, fmt))
        b = ""
        if bkey is not None:
            b = _pct(bench[bkey]) if fmt == "pct" else _num(bench[bkey], fmt)
        return [label, *cells, b]

    rows = [
        row("Total return", "total_return", "pct", "total_return"),
        row("CAGR", "cagr", "pct", "cagr"),
        row("Volatility (ann.)", "vol_annual", "pct"),
        row("Sharpe", "sharpe", ".2f", "sharpe"),
        row("Sortino", "sortino", ".2f"),
        row("Max drawdown", "max_drawdown", "pct", "max_drawdown"),
        row("Max DD length (days)", "max_drawdown_days", ".0f"),
        row("Calmar", "calmar", ".2f"),
        row(f"Final equity {config.run.report_currency}", "final_equity_report", "money"),
    ]
    if _g(m, "deferred_tax_usdt") > 0.0 and not untaxed:
        rows.append(
            [
                f"Final equity {config.run.report_currency}, after tax if closed at last price",
                _money(m["final_equity_report_pre_tax"]),
                _money(m["final_equity_report_after_tax_liquidation"]),
                "",
            ]
        )
    out = ["Performance"]
    out += _table(["metric", "pre-tax", "after-tax", "BTC buy&hold"], rows)
    if not _untaxed(config):
        out += _wrap(PRE_TAX_NOTE, width)
    out.append(f"BTC correlation: {_num(m['benchmark_correlation'], '.2f')}")
    return out


def _costs(config: RunConfig, m: Mapping[str, float]) -> list[str]:
    rows: list[list[str]] = []
    untaxed = _untaxed(config)
    for label, k in (
        ("Fees", "fees"),
        ("Slippage", "slippage"),
        ("Funding", "funding"),
        ("Tax", "tax"),
        ("Total", "total"),
    ):
        if k == "tax" and untaxed:  # no model: the cost is zero by definition
            rows.append([label, _money(0.0), _usdt(0.0), _pct(0.0, 3)])
            continue
        rows.append(
            [
                label,
                _money(_g(m, f"cost_{k}_report")),
                _usdt(_g(m, f"cost_{k}_usdt")),
                _pct(_g(m, f"cost_{k}_frac"), 3),
            ]
        )
    ramp_rep = _g(m, "cost_ramp_report")
    initial_rep = _g(m, "initial_equity_report")
    rows.append(
        [
            "Ramp (not in total)",
            _money(ramp_rep),
            _usdt(ramp_rep / config.run.report_fx),
            _pct(ramp_rep / initial_rep, 3) if initial_rep > 0 else _NA,
        ]
    )
    out = ["Costs"]
    out += _table(["cost", config.run.report_currency, "USDT", "% of initial"], rows)
    if config.costs.fees == "charges":
        out += ["", *_charges_table(m)]
    return out


_BY_NAME: Final = "charges_by_name."
_INTRADAY_BY_NAME: Final = "charges_intraday_by_name."
_NAME_WIDTH: Final = 40


def _charges_table(m: Mapping[str, float]) -> list[str]:
    """Per charge name: its total and the part that came from intraday adjustments (USDT)."""
    rows: list[list[str]] = []
    for name in sorted(k.removeprefix(_BY_NAME) for k in m if k.startswith(_BY_NAME)):
        # names come from pack and config files: no control characters; long ones go on
        # several rows, so they stay whole and lines stay within the report width
        shown = name if name.isprintable() else ascii(name)
        head, *rest = [shown[i : i + _NAME_WIDTH] for i in range(0, len(shown), _NAME_WIDTH)]
        total, intraday = _g(m, _BY_NAME + name), _g(m, _INTRADAY_BY_NAME + name)
        rows.append([head, _usdt(total), _usdt(intraday)])
        rows += [[part, "", ""] for part in rest]
    out = ["Charges (USDT)"]
    out += _table(["name", "total", "of which intraday"], rows) if rows else ["No charges."]
    out.append(f"intraday adjustment total: {_usdt(_g(m, 'intraday_adjustment_usdt'))} USDT")
    if _fin(_g(m, "benchmark_total_return")):
        out.append("The buy-and-hold benchmark pays the venue's taker fee, not these charges.")
    return out


def _fy_label(fy: int | None, split_year: bool) -> str:
    """`2024` for a year that starts on 1 January, `2024-25` for one that starts later."""
    if fy is None:
        return "none"
    return f"{fy}-{(fy + 1) % 100:02d}" if split_year else str(fy)


def _tax_block(config: RunConfig, m: Mapping[str, float], width: int) -> list[str]:
    out = ["Tax"]
    if _untaxed(config):
        return [*out, TAX_NOT_MODELLED]
    fx = config.run.report_fx
    cur = config.run.report_currency
    tax = config.costs.tax
    built_in = tax.model in ("per_disposal", "yearly_net")
    if tax.model == "plugin":  # the run records a tax year that starts after 1 January
        split_year = m.get("tax_year_split", 0.0) == 1.0
    else:
        split_year = tax.model != "none" and not tax.tax_year().starts_on_january_first
    by_fy: dict[int | None, dict[str, float]] = {}
    for key, val in m.items():
        hit = _FY_KEY.match(key)
        if hit:
            label = None if hit.group(2) == "none" else int(hit.group(2))
            by_fy.setdefault(label, {})[hit.group(1)] = val
    out.append(f"effective rate {_pct(_g(m, 'tax_effective_rate'))} of gains")
    if by_fy:
        out.append("tax year")
    for fy in sorted(by_fy, key=lambda k: (k is None, k or 0)):
        row = by_fy[fy]
        total = row.get("tax", math.nan)
        funding_tax = row.get("funding_tax", 0.0)
        tax_cells = f"tax {_money(total * fx, cur)}"
        split = _has_perp(config) and tax.model != "yearly_net"
        if split:  # disposal and funding tax on separate cells
            tax_cells = (
                f"disposal tax {_money((total - funding_tax) * fx, cur)}"
                f"  funding tax {_money(funding_tax * fx, cur)}"
            )
        out.append(
            f"{_fy_label(fy, split_year)}  {tax_cells}"
            f"  withheld {_money(row.get('withheld', math.nan) * fx, cur)}"
            f"  withholding released (for this year)"
            f" {_money(row.get('withheld_released', math.nan) * fx, cur)}"
        )
    if not built_in:
        return out
    out += _wrap(
        f"Withheld tax held at the end: {_money(_g(m, 'withheld_held_end_report'), cur)} "
        f"({_usdt(_g(m, 'withheld_held_end_usdt'))} USDT), "
        "counted in after-tax equity as a receivable",
        width,
    )
    if _g(m, "tax_payable_end_usdt") > 0.0:
        out += _wrap(
            f"Tax payable at end: {_money(_g(m, 'tax_payable_end_report'), cur)} "
            f"({_usdt(_g(m, 'tax_payable_end_usdt'))} USDT), perp tax due but not yet debited "
            "for lack of cash; deducted from after-tax equity",
            width,
        )
    out += _wrap(TAX_NOTE, width)
    return out


def _ramp_block(config: RunConfig, m: Mapping[str, float], width: int) -> list[str]:
    ramp = config.costs.ramp
    untaxed = _untaxed(config)
    cur = config.run.report_currency
    out = ["Ramp (reports only; not in the curves)"]
    out += _wrap(NO_RAMP_LINE if ramp.model == "none" else ramp.label, width)
    if ramp.model == "assumed":
        out.append(f"on {ramp.on_bps:g} bps, off {ramp.off_bps:g} bps")
    out.append(
        f"ramp cost: {_money(_g(m, 'cost_ramp_report'), cur)}"
        f"  (amount in {_money(_g(m, 'fiat_in_report'), cur)})"
    )

    def cell(sfx: str, key: str, fmt: str) -> str:
        v = _g(m, f"{key}_pre_tax" if untaxed and sfx == "after_tax" else f"{key}_{sfx}")
        return _money(v) if fmt == "money" else _pct(v)

    rows = [
        [
            f"Result before ramp ({config.run.report_currency})",
            *[cell(s, "final_equity_report", "money") for s in ("pre_tax", "after_tax")],
        ],
        [
            f"Result after ramp ({config.run.report_currency})",
            *[cell(s, "fiat_out_report", "money") for s in ("pre_tax", "after_tax")],
        ],
        [
            "Return after ramp",
            *[cell(s, "return_after_ramp", "pct") for s in ("pre_tax", "after_tax")],
        ],
    ]
    return [*out, *_table(["", "pre-tax", "after-tax"], rows)]


def _activity(m: Mapping[str, float], width: int) -> list[str]:
    out = ["Activity"]
    lines = [
        f"fills {_count(m['n_fills'])} (buys {_count(m['n_buys'])}, sells {_count(m['n_sells'])})"
        f"  win rate {_pct(m['win_rate'])}  avg trade pnl USDT {_usdt(m['avg_trade_pnl_usdt'])}",
        f"traded notional USDT {_usdt(m['traded_notional_usdt'])}"
        f"  turnover (ann.) {_num(m['turnover_annual'], '.2f')}"
        f"  time exposed {_pct(m['exposure_time'])}"
        f"  avg gross leverage {_num(m['avg_gross_leverage'], '.2f')}",
        f"orders {_count(m['n_orders'])}  rejected {_count(m['n_rejected'])}"
        f"  canceled {_count(m['n_canceled'])}  skipped {_count(m['n_skipped'])}",
    ]
    for ln in lines:
        out += _wrap(ln, width)
    return out


def _yearly(ts: list[datetime], pre: list[float], after: list[float]) -> list[str]:
    a = dict(yearly_returns(ts, pre))
    b = dict(yearly_returns(ts, after))
    rows = [[str(y), _pct(a[y]), _pct(b.get(y, math.nan))] for y in sorted(a)]
    return ["Yearly returns", *_table(["year", "pre-tax", "after-tax"], rows)]


def _chart(
    ts: list[datetime], curve_rep: list[float], width: int, untaxed: bool, currency: str
) -> list[str]:
    out = [
        f"Equity curve (pre-tax = after-tax, {currency})"
        if untaxed
        else f"Equity curve (after tax, {currency})"
    ]
    chart = _ascii_equity(ts, curve_rep, width)
    out += chart.split("\n")
    return out


def _stamp(t: datetime) -> str:
    return t.strftime("%Y-%m-%d %H:%M")


def _short_stamp(t: datetime) -> str:
    return t.strftime("%Y-%m-%d") if t.time() == time(0) else _stamp(t)


def _window_short(config: RunConfig, ts: Sequence[datetime]) -> bool:
    """True when the curve does not span the configured window (the calendar's sessions count)."""
    run = config.run
    cal = calendar_of(config)
    if isinstance(cal, AlwaysOpen):
        first_ok = _midnight(run.start)
        last_ok = _midnight(run.end) + _DAY - TIMEFRAME_DELTA[run.timeframe]
        return ts[0] != first_ok or ts[-1] < last_ok
    if run.timeframe == "1d":
        days = [run.start + timedelta(days=k) for k in range((run.end - run.start).days + 1)]
        trading = [d for d in days if cal.is_trading_day(d)]
        if not trading:
            return True
        return daily_bar_day(cal, ts[0]) != trading[0] or daily_bar_day(cal, ts[-1]) < trading[-1]
    # The run selects bars by UTC date, so clip each local day's sessions to the UTC window and
    # expect the first and last bar of the UTC timeframe grid (the catalogue's) inside them.
    delta = TIMEFRAME_DELTA[run.timeframe]
    lo, hi = _midnight(run.start), _midnight(run.end) + _DAY
    edges: list[tuple[datetime, datetime]] = []
    # from two dates back: a session past midnight can reach a UTC window that late (UTC-12)
    # ordinals, clamped so that neither a date nor its UTC sessions leave datetime's range
    first_day = max(run.start.toordinal() - 2, date.min.toordinal() + 1)
    last_day = min(run.end.toordinal() + 1, date.max.toordinal() - 2)
    for n in range(first_day, last_day + 1):
        for o, c in cal.sessions(date.fromordinal(n)):
            first, last = _ceil(max(o, lo), delta), _floor(min(c, hi) - _MICRO, delta)
            if first <= last:
                edges.append((first, last))
    if not edges:
        return True
    # min and max: at a DST change a tail can end after the next day's session
    return ts[0] != min(e[0] for e in edges) or ts[-1] < max(e[1] for e in edges)


def _floor(t: datetime, delta: timedelta) -> datetime:
    return t - (t - _EPOCH) % delta


def _ceil(t: datetime, delta: timedelta) -> datetime:
    return t + (_EPOCH - t) % delta


def _midnight(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=UTC)


def _warnings(
    config: RunConfig, m: Mapping[str, float], ts: list[datetime], meta: RunMeta, width: int
) -> list[str]:
    msgs: list[str] = []
    if m["liquidated"] == 1.0:
        n_liq = m.get("n_liquidations", 0.0)
        if n_liq > 0:
            msgs.append(
                f"liquidation occurred ({_count(n_liq)} position(s), "
                f"{_usdt(m['liquidation_loss_usdt'])} USDT of margin lost); "
                "the run counts as failed."
            )
        else:
            msgs.append("liquidation occurred; the run counts as failed.")
    if meta.killed_at is not None:
        msgs.append(
            f"drawdown kill switch fired at {_stamp(meta.killed_at)}; positions were flattened."
        )
    r = m["n_rejected"] + m["n_skipped"]
    d = m["n_orders"] + m["n_skipped"]
    if r > 0 and r / max(d, 1) >= SKIP_WARN_FRAC:
        msgs.append(
            f"{_count(r)} of {_count(d)} orders rejected or skipped ({_pct(r / max(d, 1))})."
        )
    ends_early = False
    for cov in sorted(meta.coverage, key=lambda c: c.symbol):
        if cov.missing > 0:
            msgs.append(
                f"{cov.symbol} has {cov.missing} missing bar(s) between its first and last bar; "
                "its orders wait and its mark carries forward."
            )
        if ts and cov.first_ts is not None and cov.first_ts > ts[0]:
            msgs.append(f"{cov.symbol} lists at {_short_stamp(cov.first_ts)}.")
        if ts and cov.last_ts is not None and cov.last_ts < ts[-1]:
            ends_early = True
            msgs.append(
                f"{cov.symbol} has its last bar at {_short_stamp(cov.last_ts)}; "
                "it is treated as delisted after that."
            )
    if ends_early:
        msgs.append(STALE_DATA_WARNING)
    gaps = m.get("missing_funding", 0.0)
    if gaps > 0:
        msgs.append(
            f"{_count(gaps)} funding event(s) missing from the data; funding costs are understated."
        )
    run = config.run
    if ts and _window_short(config, ts):
        msgs.append(
            f"data covers {_short_stamp(ts[0])} → {_short_stamp(ts[-1])}, "
            f"not the configured window {run.start} → {run.end}."
        )
    if meta.git_dirty is True:
        msgs.append("working tree was dirty; this run is not reproducible from the commit alone.")
    out = ["Warnings"]
    if not msgs:
        return [*out, "No warnings."]
    for msg in msgs:
        out += _wrap(WARNING_PREFIX + msg, width)
    return out


def render_report(
    config: RunConfig,
    metrics: Mapping[str, float],
    equity: pl.DataFrame,
    meta: RunMeta,
    *,
    width: int = 100,
) -> str:
    """Render the report as deterministic plain text (no ANSI, no clock)."""
    if width < _MIN_WIDTH:
        raise ValueError(f"width must be >= {_MIN_WIDTH}, got {width}")
    ts: list[datetime] = equity["ts"].to_list()
    pre: list[float] = equity["equity_pre_tax"].to_list()
    after: list[float] = equity["equity_after_tax"].to_list()
    fx = config.run.report_fx
    untaxed = _untaxed(config)
    sections = [
        _header(config, metrics, meta, width),
        _performance(config, metrics, width),
        _costs(config, metrics),
        _tax_block(config, metrics, width),
        _ramp_block(config, metrics, width),
        _activity(metrics, width),
        *([_delistings(meta, width)] if _has_delistings(meta) else []),
        *([_books(metrics, meta, width)] if "spot_cash_end_usdt" in metrics else []),
        _yearly(ts, pre, pre if untaxed else after),
        _chart(
            ts,
            [v * fx for v in (pre if untaxed else after)],
            width,
            untaxed,
            config.run.report_currency,
        ),
        _warnings(config, metrics, ts, meta, width),
    ]
    lines: list[str] = []
    for i, sec in enumerate(sections):
        if i:
            lines.append("")
        lines += [ln.rstrip() for ln in sec]
    return "\n".join(lines) + "\n"
