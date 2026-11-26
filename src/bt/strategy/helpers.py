"""Sizing and data helpers for strategies; import only bt.core and the Context."""

import math
from typing import Final

import numpy as np

from bt.core.errors import InvariantError, StrategyError
from bt.core.rounding import floor_to_step
from bt.core.types import Instrument
from bt.strategy.context import Context

# Mirrors bt.execution.rules.QTY_REL_TOL (strategy may not import bt.execution).
_MIN_REL_TOL: Final = 1e-9


def _finite(name: str, x: object) -> float:
    if isinstance(x, bool):
        raise StrategyError(f"affordable_qty: {name} must be a number, got bool")
    try:
        f = float(x)  # pyright: ignore[reportArgumentType]
    except (TypeError, ValueError) as exc:
        raise StrategyError(f"affordable_qty: {name} must be a number, got {x!r}") from exc
    if not math.isfinite(f):
        raise StrategyError(f"affordable_qty: {name} must be finite, got {f!r}")
    return f


def affordable_qty(notional: float, price: float, inst: Instrument) -> float:
    """Largest grid quantity buyable with `notional` including the reserved fee, or 0.0.

    Returns 0.0 if the quantity is below min_qty or its notional below min_notional.
    """
    n = _finite("notional", notional)
    p = _finite("price", price)
    if n < 0:
        raise StrategyError(f"affordable_qty: notional must be >= 0, got {n!r}")
    if p <= 0:
        raise StrategyError(f"affordable_qty: price must be > 0, got {p!r}")
    rate = max(inst.maker_fee, inst.taker_fee, 0.0)
    try:
        qty = floor_to_step(n / (p * (1.0 + rate)), inst.qty_step)
    except InvariantError as exc:
        raise StrategyError(f"affordable_qty: cannot size {n!r} at {p!r}: {exc}") from exc
    keep = 1.0 - _MIN_REL_TOL
    if qty < inst.min_qty * keep or qty * p < inst.min_notional * keep:
        return 0.0
    return float(qty)


def spendable_cash(ctx: Context, reserved: float = 0.0, reserve: float = 0.0) -> float:
    """Cash a strategy can commit to buys this bar, as a notional for `affordable_qty`.

    Mirrors the engine's submission check: (cash - reserved) / (1 + reserve), floored at 0;
    `affordable_qty` then reserves the fee. `reserved` is what this bar's earlier buys already
    take (sum their `order_cost`). `reserve` is an optional safety margin against the next open
    being above the close (pass `ctx.buy_buffer` for slippage plus gap). Sale proceeds of orders
    sent this bar are not counted here (`ctx.cash` is cash now); to size a buy from a sale, add
    `ctx.sale_credit(symbol, qty)`, which is what the engine credits the sell when it checks the
    buy (spot; used only with `engine.same_step_proceeds`).
    """
    r = _finite("reserved", reserved)
    m = _finite("reserve", reserve)
    if r < 0 or m < 0:
        raise StrategyError(f"spendable_cash: reserved and reserve must be >= 0, got {r!r}, {m!r}")
    return max(ctx.cash - r, 0.0) / (1.0 + m)


def buy_notional(ctx: Context, budget: float, reserved: float = 0.0) -> float:
    """Notional for one buy: `budget`, or, when cash left is below it, that cash less the buffer.

    While the cash left covers `budget` the engine's submission check is the only limit and
    `budget` is returned unchanged (alloc is the caller's margin). When cash is the binding
    limit the buy would spend every unit of it, so `ctx.buy_buffer` is held back to keep the
    fill (at the next open, with slippage and gap) affordable.
    """
    b = _finite("budget", budget)
    if b < 0:
        raise StrategyError(f"buy_notional: budget must be >= 0, got {b!r}")
    if spendable_cash(ctx, reserved) >= b:
        return b
    return spendable_cash(ctx, reserved, ctx.buy_buffer)


def order_cost(qty: float, price: float, inst: Instrument) -> float:
    """Cash a BUY of `qty` at `price` is checked against at submission: qty * price * (1 + fee)."""
    q = _finite("qty", qty)
    p = _finite("price", price)
    if q < 0 or p <= 0:
        raise StrategyError(f"order_cost: need qty >= 0 and price > 0, got {q!r}, {p!r}")
    return q * p * (1.0 + max(inst.maker_fee, inst.taker_fee, 0.0))


def has_bar_now(ctx: Context, symbol: str) -> bool:
    """True when the last bar of ctx.history(symbol, 1) has ts == ctx.now."""
    ts = ctx.history(symbol, 1).ts
    if len(ts) == 0:
        return False
    now64 = np.datetime64(ctx.now.replace(tzinfo=None), "us")
    return bool(ts[-1] == now64)
