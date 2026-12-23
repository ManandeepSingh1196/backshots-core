"""Run-file frames: an EngineResult as typed polars DataFrames (pure, no I/O).

Every frame has exactly its `*_SCHEMA` columns, in order, even when empty. Timestamps are
`Datetime("us", "UTC")`; enums are written as their string value.

Row order in `trades_frame`: stable by (ts, rank), see its docstring.

A mixed (spot + perp) run adds a last `book` column ("spot" or "perp") to the trades and orders
frames (`TRADES_MIXED_SCHEMA`, `ORDERS_MIXED_SCHEMA`); other runs keep the plain schemas.

Row order in `orders_frame`: log order (OrderRecord) first, then skipped orders. Within one
step, engine rejections precede broker NEW records, so row order is NOT intent order.
"""

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from types import MappingProxyType
from typing import Final

import polars as pl

from bt.analytics.metrics import (
    _pre_tax_curve,  # pyright: ignore[reportPrivateUsage]
    drawdown_series,
    trade_replay,
)
from bt.core.tax import MODEL_PERP_SYMBOL
from bt.core.types import Side
from bt.costs.charges import ChargeQuote
from bt.data.validate import TIMEFRAME_DELTA, Timeframe
from bt.engine.loop import EngineResult
from bt.runs.fingerprint import canonical_json

_TS = pl.Datetime("us", "UTC")
_D = pl.Date()
_F = pl.Float64()
_S = pl.String()
_B = pl.Boolean()

EQUITY_SCHEMA: Final[Mapping[str, pl.DataType]] = MappingProxyType(
    {
        "ts": _TS,
        "close_ts": _TS,
        "equity_pre_tax": _F,
        "equity_after_tax": _F,
        "cash": _F,
        "gross_exposure": _F,
        "net_exposure": _F,
        "drawdown": _F,
        "realized_pnl": _F,
        "fees_paid": _F,
        "slippage_paid": _F,
        "funding_paid": _F,
        "tax_paid": _F,
        "withheld_held": _F,
    }
)
TRADES_SCHEMA: Final[Mapping[str, pl.DataType]] = MappingProxyType(
    {
        "event": _S,
        "ts": _TS,
        "symbol": _S,
        "order_id": _S,
        "side": _S,
        "qty": _F,
        "price": _F,
        "notional": _F,
        "fee": _F,
        "slippage_cost": _F,
        "is_maker": _B,
        "cash_flow": _F,
        "tag": _S,
    }
)
ORDERS_SCHEMA: Final[Mapping[str, pl.DataType]] = MappingProxyType(
    {
        "ts": _TS,
        "order_id": _S,
        "symbol": _S,
        "side": _S,
        "type": _S,
        "qty": _F,
        "limit_price": _F,
        "stop_price": _F,
        "reduce_only": _B,
        "tag": _S,
        "status": _S,
        "reason": _S,
    }
)
TRADES_MIXED_SCHEMA: Final[Mapping[str, pl.DataType]] = MappingProxyType(
    {**TRADES_SCHEMA, "book": _S}
)
ORDERS_MIXED_SCHEMA: Final[Mapping[str, pl.DataType]] = MappingProxyType(
    {**ORDERS_SCHEMA, "book": _S}
)
MESSAGES_SCHEMA: Final[Mapping[str, pl.DataType]] = MappingProxyType(
    {"ts": _TS, "message": _S, "fields": _S}
)
CHARGES_SCHEMA: Final[Mapping[str, pl.DataType]] = MappingProxyType(
    {
        "ts": _TS,
        "day": _D,
        "stage": _S,
        "name": _S,
        "origin": _S,
        "symbol": _S,
        "order_id": _S,
        "amount": _F,
    }
)


def _is_perp_fn(result: EngineResult) -> Callable[[str], bool]:
    """Whether a symbol is on the perp book: by name in a mixed run, else the run's own kind."""
    if result.books_end is not None:
        return frozenset(result.perp_symbols).__contains__
    return lambda _symbol: result.perp


def _book_of(is_perp: Callable[[str], bool], symbol: str) -> str:
    model_level = symbol == MODEL_PERP_SYMBOL  # e.g. business accruals
    return "perp" if is_perp(symbol) or model_level else "spot"


def _frame(
    columns: Mapping[str, Sequence[object]], schema: Mapping[str, pl.DataType]
) -> pl.DataFrame:
    return pl.DataFrame(columns, schema=dict(schema))


def equity_frame(
    result: EngineResult, timeframe: Timeframe, *, pre_tax: EngineResult | None = None
) -> pl.DataFrame:
    """One row per EquitySnapshot; ts is the bar open, close_ts = ts + timeframe.

    equity_after_tax is equity + withheld_held - tax_payable; equity_pre_tax is the shadow run's
    equity when `pre_tax` is given, else equity + tax_paid - tax_payable."""
    snaps = result.equity
    delta = TIMEFRAME_DELTA[timeframe]
    after = [s.equity + s.withheld_held - s.tax_payable for s in snaps]
    cols: Mapping[str, Sequence[object]] = {
        "ts": [s.ts for s in snaps],
        "close_ts": [s.ts + delta for s in snaps],
        "equity_pre_tax": _pre_tax_curve(result, pre_tax),
        "equity_after_tax": list(after),
        "cash": [s.cash for s in snaps],
        "gross_exposure": [s.gross_exposure for s in snaps],
        "net_exposure": [s.net_exposure for s in snaps],
        "drawdown": list(drawdown_series(after)),
        "realized_pnl": [s.realized_pnl for s in snaps],
        "fees_paid": [s.fees_paid for s in snaps],
        "slippage_paid": [s.slippage_paid for s in snaps],
        "funding_paid": [s.funding_paid for s in snaps],
        "tax_paid": [s.tax_paid for s in snaps],
        "withheld_held": [s.withheld_held for s in snaps],
    }
    return _frame(cols, EQUITY_SCHEMA)


def _liq_rank(phase: str) -> int:
    return 1 if phase == "open" else 3


def trades_frame(result: EngineResult) -> pl.DataFrame:
    """One row per fill, funding payment, liquidation and tax event, sorted by (ts, rank).

    Rank: withholding_released -1, funding 0, open-phase liquidation 1, fill 2, range-phase
    liquidation 3. A disposal or withheld row has its fill's rank and follows the last fill
    of the same symbol and ts (else the end of rank 2); the tax row's side is null. On spot
    cash_flow is signed (BUY pays notional + fee); on perps it is the change in wallet cash:
    a fill's closing PnL minus its fee, a funding row's amount, a liquidation's -margin_lost.
    A fill's cash_flow also pays Fill.charges, which has no column of its own, so
    fees_paid = sum(fee) + the fills' charges (the charge lines not in fee)."""
    tags = {r.order.id: r.order.tag for r in result.orders}
    fills = result.fills
    is_perp = _is_perp_fn(result)
    realized = trade_replay(result).fill_realized if result.perp else ()
    rows: list[tuple[datetime, int, int, dict[str, object]]] = []
    for fr in result.funding:
        n = abs(fr.qty) * fr.mark
        rows.append(
            (
                fr.ts,
                0,
                0,
                _row("funding", fr.ts, fr.symbol, None, Side.BUY if fr.qty > 0 else Side.SELL)
                | {"qty": abs(fr.qty), "price": fr.mark, "notional": n, "cash_flow": fr.amount}
                | {"tag": "funding"},
            )
        )
    for liq in result.liquidations:
        n = abs(liq.qty) * liq.fill_price
        rows.append(
            (
                liq.ts,
                _liq_rank(liq.phase),
                0,
                _row(
                    "liquidation",
                    liq.ts,
                    liq.symbol,
                    None,
                    Side.SELL if liq.qty > 0 else Side.BUY,
                )
                | {"qty": abs(liq.qty), "price": liq.fill_price, "notional": n}
                | {"cash_flow": -liq.margin_lost, "tag": "liquidation"},
            )
        )
    for i, f in enumerate(fills):
        n = f.qty * f.price
        if is_perp(f.symbol):
            flow = realized[i] - (f.fee + f.charges)
        else:
            paid = f.fee + f.charges
            flow = -(n + paid) if f.side == Side.BUY else n - paid
        rows.append(
            (
                f.ts,
                2,
                i,
                _row("fill", f.ts, f.symbol, f.order_id, f.side)
                | {"qty": f.qty, "price": f.price, "notional": n, "fee": f.fee}
                | {"slippage_cost": f.slippage_cost, "is_maker": f.is_maker}
                | {"cash_flow": flow, "tag": tags.get(f.order_id, "")},
            )
        )
    # Each disposal takes the next closing source of its (ts, symbol): a SELL fill on spot; on
    # perps a fill against the held side or a liquidation, in event order. Its withheld
    # follows it; a funding tax row sits with its funding row.
    sources = _disposal_sources(result, is_perp)
    used: dict[tuple[datetime, str], int] = {}
    current: dict[tuple[datetime, str], tuple[int, int]] = {}
    end = (2, len(fills))
    for e in result.taxes:
        key = (e.ts, e.symbol)
        if e.kind == "disposal":
            queue = sources.get(key, [])
            n = used.get(key, 0)
            used[key] = n + 1
            current[key] = queue[n] if n < len(queue) else end
        if e.kind == "withholding_released":
            rank, sub = -1, 0
        elif e.kind == "funding":
            rank, sub = 0, 0
        else:
            rank, sub = current.get(key, end)
        rows.append(
            (
                e.ts,
                rank,
                sub,
                _row("tax", e.ts, e.symbol, None, Side.SELL)
                | {"side": None, "notional": e.taxable_amount, "cash_flow": -e.tax}
                | {"tag": e.kind},
            )
        )
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    cols: Mapping[str, Sequence[object]] = {k: [r[3][k] for r in rows] for k in TRADES_SCHEMA}
    if result.books_end is None:
        return _frame(cols, TRADES_SCHEMA)
    books = [_book_of(is_perp, r[3]["symbol"]) for r in rows]  # pyright: ignore[reportArgumentType]
    return _frame({**cols, "book": books}, TRADES_MIXED_SCHEMA)


def _disposal_sources(
    result: EngineResult, is_perp: Callable[[str], bool]
) -> dict[tuple[datetime, str], list[tuple[int, int]]]:
    """Per (ts, symbol), the (rank, sub) of each event that can carry a disposal, in order."""
    events: list[tuple[datetime, int, int, str, float]] = []  # ts, rank, index, symbol, signed qty
    for i, f in enumerate(result.fills):
        events.append((f.ts, 2, i, f.symbol, f.qty if f.side == Side.BUY else -f.qty))
    if result.perp:
        for liq in result.liquidations:
            events.append((liq.ts, _liq_rank(liq.phase), 0, liq.symbol, 0.0))
        for d in result.delistings:  # a zero-marked perp closes like a liquidation
            if d.mark == "zero" and is_perp(d.symbol):
                events.append((d.ts, 3, 0, d.symbol, 0.0))
    events.sort(key=lambda x: (x[0], x[1], x[2]))
    held: dict[str, float] = {}
    out: dict[tuple[datetime, str], list[tuple[int, int]]] = {}
    for ts, rank, idx, sym, signed in events:
        if signed == 0.0:  # liquidation: flattens the symbol and disposes of it
            held[sym] = 0.0
            out.setdefault((ts, sym), []).append((rank, idx))
            continue
        before = held.get(sym, 0.0)
        if is_perp(sym):
            if before * signed < 0.0:
                out.setdefault((ts, sym), []).append((rank, idx))
            now = before + signed
            held[sym] = 0.0 if abs(now) <= 1e-9 * max(1.0, abs(before)) else now
        elif signed < 0.0:
            out.setdefault((ts, sym), []).append((rank, idx))
    return out


def _row(
    event: str, ts: datetime, symbol: str, order_id: str | None, side: Side
) -> dict[str, object]:
    """A trades row with the non-fill defaults (zero fee and slippage, taker, no tag)."""
    return {
        "event": event,
        "ts": ts,
        "symbol": symbol,
        "order_id": order_id,
        "side": side.value,
        "qty": 0.0,
        "price": 0.0,
        "notional": 0.0,
        "fee": 0.0,
        "slippage_cost": 0.0,
        "is_maker": False,
        "cash_flow": 0.0,
        "tag": "",
    }


def orders_frame(result: EngineResult) -> pl.DataFrame:
    """OrderRecords in log order, then SkippedOrders (order_id and type null)."""
    recs, skips = result.orders, result.skipped
    cols: Mapping[str, Sequence[object]] = {
        "ts": [r.ts for r in recs] + [s.ts for s in skips],
        "order_id": [r.order.id for r in recs] + [None for _ in skips],
        "symbol": [r.order.symbol for r in recs] + [s.symbol for s in skips],
        "side": [r.order.side.value for r in recs] + [s.side.value for s in skips],
        "type": [r.order.type.value for r in recs] + [None for _ in skips],
        "qty": [r.order.qty for r in recs] + [s.qty for s in skips],
        "limit_price": [r.order.limit_price for r in recs] + [None for _ in skips],
        "stop_price": [r.order.stop_price for r in recs] + [None for _ in skips],
        "reduce_only": [r.order.reduce_only for r in recs] + [False for _ in skips],
        "tag": [r.order.tag for r in recs] + ["" for _ in skips],
        "status": [r.status.value for r in recs] + ["skipped" for _ in skips],
        "reason": [r.reason for r in recs] + [s.reason for s in skips],
    }
    if result.books_end is None:
        return _frame(cols, ORDERS_SCHEMA)
    is_perp = _is_perp_fn(result)
    books = [_book_of(is_perp, sym) for sym in cols["symbol"]]  # pyright: ignore[reportArgumentType]
    return _frame({**cols, "book": books}, ORDERS_MIXED_SCHEMA)


def messages_frame(result: EngineResult) -> pl.DataFrame:
    """One row per LogRecord (delistings are logged by the engine as "delisted" rows); fields is
    a canonical JSON object."""
    msgs = result.messages
    cols: Mapping[str, Sequence[object]] = {
        "ts": [m.ts for m in msgs],
        "message": [m.message for m in msgs],
        "fields": [canonical_json(dict(m.fields)) for m in msgs],
    }
    return _frame(cols, MESSAGES_SCHEMA)


def charges_frame(quotes: Sequence[ChargeQuote]) -> pl.DataFrame:
    """One row per committed charge line, in the order posted: `ts` is that of the fill that
    caused it, `day` the line's trading day, `order_id` null for per-security and intraday
    lines."""
    rows = [(q.fill.ts, ln) for q in quotes for ln in q.lines]
    cols: Mapping[str, Sequence[object]] = {
        "ts": [ts for ts, _ in rows],
        "day": [ln.day for _, ln in rows],
        "stage": [ln.stage for _, ln in rows],
        "name": [ln.name for _, ln in rows],
        "origin": [ln.origin for _, ln in rows],
        "symbol": [ln.symbol for _, ln in rows],
        "order_id": [ln.order_id for _, ln in rows],
        "amount": [ln.amount for _, ln in rows],
    }
    return _frame(cols, CHARGES_SCHEMA)
