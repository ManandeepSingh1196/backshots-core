"""Target weights to exchange-valid market orders (spot). Pure: reads the world only via ctx."""

import math
import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final

from bt.core.errors import EngineError, InvariantError, StrategyError
from bt.core.events import SkippedOrder, SkipReason
from bt.core.margin import close_credit, split_close
from bt.core.rounding import close_tolerance, floor_to_step
from bt.core.types import Instrument, InstrumentKind, Order, OrderType, Side
from bt.execution.rules import QTY_REL_TOL
from bt.strategy.context import Context

REBALANCE_TAG: Final = "rebalance"

type FeeBound = Callable[[str, Side, float], float]


def _largest_k(cost: Callable[[float], float], budget: float, hi: float) -> float:
    """The largest k in [0, hi] with cost(k) <= budget, for a cost that never falls as k grows
    (0 when even k = 0 does not fit); found by bisection, so the result always fits."""
    if cost(hi) <= budget:
        return hi
    lo, top = 0.0, hi
    for _ in range(80):
        mid = (lo + top) / 2
        if cost(mid) <= budget:
            lo = mid
        else:
            top = mid
    return lo


def rebalance_order_id(symbol: str, ts: datetime) -> str:
    """Deterministic id of a rebalance order: one per symbol per bar close (minute resolution)."""
    return f"bt-rb-{symbol}-{ts:%Y%m%d%H%M}"


@dataclass(frozen=True, slots=True)
class _Cand:
    symbol: str
    inst: Instrument
    side: Side
    qty: float
    ref: float
    delta: float
    rate: float


def _real(x: object) -> float | None:
    """float(x) for a finite real non-bool number, else None."""
    if isinstance(x, bool) or not isinstance(x, numbers.Real):
        return None
    try:
        f = float(x)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def _check_args(band: object, cap: object, buf: object) -> tuple[float, float, float]:
    b, c, cb = _real(band), _real(cap), _real(buf)
    if b is None or b < 0:
        raise EngineError(f"weights_to_orders: band must be finite and >= 0, got {band!r}")
    if c is None or c <= 0:
        raise EngineError(f"weights_to_orders: max_gross_leverage must be > 0, got {cap!r}")
    if cb is None or not 0 <= cb < 1:
        raise EngineError(f"weights_to_orders: cash_buffer must be in [0, 1), got {buf!r}")
    return b, c, cb


def _check_leverage(margin_leverage: object) -> float:
    ml = _real(margin_leverage)
    if ml is None or ml < 1:
        raise EngineError(
            f"weights_to_orders: margin_leverage must be finite and >= 1, got {margin_leverage!r}"
        )
    return ml


def _check_weights(
    weights: Mapping[str, float], symbols: Sequence[str], *, allow_negative: bool = False
) -> dict[str, float]:
    out: dict[str, float] = {}
    for sym in sorted(weights, key=str):
        if sym not in symbols:
            raise StrategyError(f"weights_to_orders: unknown symbol {sym!r} in weights")
        w = _real(weights[sym])
        if w is None:
            raise StrategyError(
                f"weights_to_orders: weight for {sym!r} must be a finite real number, "
                f"got {weights[sym]!r}"
            )
        if w < 0 and not allow_negative:
            raise StrategyError(f"weights_to_orders: negative weight for {sym!r} on spot: {w!r}")
        out[sym] = w
    return out


def _ref_price(ctx: Context, symbol: str) -> float:
    close = ctx.history(symbol, 1).close
    if len(close) == 0:
        raise StrategyError(f"weights_to_orders: no price history for {symbol!r}")
    ref = float(close[-1])
    if not math.isfinite(ref) or ref <= 0:
        raise StrategyError(f"weights_to_orders: bad reference price {ref!r} for {symbol!r}")
    return ref


def _filter(
    inst: Instrument, qty: float, ref: float, *, check_notional: bool = True
) -> SkipReason | None:
    if qty == 0:
        return "zero_qty"
    if qty < inst.min_qty * (1 - QTY_REL_TOL):
        return "below_min_qty"
    if check_notional and qty * ref < inst.min_notional * (1 - QTY_REL_TOL):
        return "below_min_notional"
    return None


def weights_to_orders(
    weights: Mapping[str, float],
    ctx: Context,
    band: float,
    max_gross_leverage: float,
    *,
    open_orders: Sequence[Order] = (),
    cash_buffer: float = 0.0,
    margin_leverage: float = 1.0,
    sale_withholding: Callable[[str, float, float, float], float] | None = None,
    fee_bound: FeeBound | None = None,
) -> tuple[list[Order], list[SkippedOrder]]:
    """Turn target weights into sorted market orders plus logged skips.

    Invariants: output depends only on the argument values (never on mapping order); every
    order passes the exchange minimums (exits on perps skip min_notional).
    Spot: sells precede buys and each side is sorted by symbol; buys are scaled to fit the
    cash budget (cash + haircut sell proceeds - reserves of open buys); sells never exceed
    holdings net of pending sells; negative weights raise StrategyError.
    Perps: exits (reduce_only) and reduces come first, then grows, each
    sorted by symbol; a flip exits first and opens on a later bar. Grows are scaled so
    that, at ref prices, post-trade gross value is at most
    max(max_gross_leverage * equity, gross value before trading), counting positions left
    alone, and so that their margin fits the isolated-margin budget. margin_leverage is
    ignored on spot. sale_withholding (spot only; None keeps the arithmetic unchanged) is
    (symbol, qty, ref, skip_qty) -> cash withheld on a sale; it is subtracted from each market
    sell's proceeds, so buys shrink by the existing scale factor instead of being rejected.
    fee_bound (None keeps the venue-rate arithmetic unchanged) is (symbol, side, notional) -> the
    most a charge schedule can take on an order of that notional; it replaces the instrument's
    fee rate in every cash reservation and the buy scale factor is then the largest one whose
    notional plus bound fits the budget.
    """
    band, max_gross_leverage, cash_buffer = _check_args(band, max_gross_leverage, cash_buffer)
    margin_leverage = _check_leverage(margin_leverage)
    symbols = sorted(ctx.symbols())
    insts = {s: ctx.instrument(s) for s in symbols}
    kinds = {i.kind for i in insts.values()}
    if len(kinds) > 1:
        raise EngineError("weights_to_orders: mixed spot and perp instruments")
    perp = kinds == {InstrumentKind.PERP}
    w_in = _check_weights(weights, symbols, allow_negative=perp)
    equity = float(ctx.equity)
    if not math.isfinite(equity):
        raise EngineError(f"weights_to_orders: equity must be finite, got {equity!r}")
    if equity <= 0:
        return [], []
    cash = float(ctx.cash)

    try:
        gross = math.fsum(abs(v) for v in w_in.values())
    except OverflowError as exc:
        raise StrategyError("weights_to_orders: sum of |weights| overflows") from exc
    if gross > max_gross_leverage:
        scale = max_gross_leverage / gross
        w_in = {s: v * scale for s, v in w_in.items()}

    for o in open_orders:
        if o.symbol not in insts:
            raise EngineError(f"weights_to_orders: open order {o.id} for unknown {o.symbol!r}")

    if perp:
        return _perp_orders(
            ctx, insts, symbols, w_in, equity, cash, band, max_gross_leverage,
            open_orders, cash_buffer, margin_leverage, fee_bound,
        )  # fmt: skip
    return _spot_orders(
        ctx, insts, symbols, w_in, equity, cash, band, open_orders, cash_buffer, sale_withholding,
        fee_bound,
    )  # fmt: skip


def _spot_orders(
    ctx: Context,
    insts: Mapping[str, Instrument],
    symbols: Sequence[str],
    w_in: Mapping[str, float],
    equity: float,
    cash: float,
    band: float,
    open_orders: Sequence[Order],
    cash_buffer: float,
    sale_withholding: Callable[[str, float, float, float], float] | None = None,
    fee_bound: FeeBound | None = None,
) -> tuple[list[Order], list[SkippedOrder]]:
    refs: dict[str, float] = {}
    sells: list[_Cand] = []
    buys: list[_Cand] = []
    no_history: list[SkippedOrder] = []
    for sym in symbols:
        w = w_in.get(sym, 0.0)
        held = float(ctx.position(sym).qty)
        pend_buy = math.fsum(o.qty for o in open_orders if o.symbol == sym and o.side == Side.BUY)
        pend_sell = math.fsum(o.qty for o in open_orders if o.symbol == sym and o.side == Side.SELL)
        if w == 0 and held == 0 and pend_buy == 0 and pend_sell == 0:
            continue
        if w != 0 and len(ctx.history(sym, 1).close) == 0:  # not listed yet: nothing to size on
            no_history.append(
                SkippedOrder(
                    ctx.now, sym, Side.SELL if w < 0 else Side.BUY, 0.0, 0.0, "no_price_history"
                )
            )
            continue
        ref = _ref_price(ctx, sym)
        refs[sym] = ref
        inst = insts[sym]
        rate = max(inst.maker_fee, inst.taker_fee, 0.0)
        delta = w * equity - (held + pend_buy - pend_sell) * ref
        if delta == 0 or abs(delta) < band * equity:
            continue
        if delta < 0:
            sellable = held - pend_sell
            if sellable <= 0:
                continue
            if w == 0 and pend_buy == 0:
                qty = sellable
            else:
                qty = min(_floor(-delta / ref, inst), sellable)
            sells.append(_Cand(sym, inst, Side.SELL, qty, ref, delta, rate))
        else:
            buys.append(_Cand(sym, inst, Side.BUY, 0.0, ref, delta, rate))

    orders: list[Order] = []
    skipped: list[SkippedOrder] = list(no_history)
    proceeds: list[float] = []
    # qty of each symbol already counted as sold: open market sells first, then new sells
    counted: dict[str, float] = {}
    for o in open_orders:
        if o.side == Side.SELL and o.type == OrderType.MARKET:
            counted[o.symbol] = counted.get(o.symbol, 0.0) + o.qty
    for c in sells:
        reason = _filter(c.inst, c.qty, c.ref)
        if reason is not None:
            skipped.append(_skip(ctx.now, c, c.qty, reason))
            continue
        orders.append(_order(ctx.now, c, c.qty))
        gross = _sale_net(c.symbol, c.qty, c.ref, c.rate, cash_buffer, fee_bound)
        if sale_withholding is not None:
            gross -= sale_withholding(c.symbol, c.qty, c.ref, counted.get(c.symbol, 0.0))
        proceeds.append(gross)

    open_skip: dict[str, float] = {}
    reserves: list[float] = []
    for o in open_orders:
        inst = insts[o.symbol]
        rate = max(inst.maker_fee, inst.taker_fee, 0.0)
        if o.side == Side.SELL:
            if o.type == OrderType.MARKET:
                net = _sale_net(o.symbol, o.qty, refs[o.symbol], rate, cash_buffer, fee_bound)
                if sale_withholding is not None:
                    skip = open_skip.get(o.symbol, 0.0)
                    net -= sale_withholding(o.symbol, o.qty, refs[o.symbol], skip)
                    open_skip[o.symbol] = skip + o.qty
                proceeds.append(net)
            continue
        if o.type == OrderType.LIMIT and o.limit_price is not None:
            p = o.limit_price
        elif o.type == OrderType.STOP and o.stop_price is not None:
            p = o.stop_price
        else:
            p = refs[o.symbol]
        reserves.append(_buy_cost(o.symbol, o.qty, p, rate, cash_buffer, fee_bound))
    budget = max(0.0, cash + math.fsum(proceeds) - math.fsum(reserves))

    if buys:
        if fee_bound is None:
            need = math.fsum(c.delta * (1 + c.rate) * (1 + cash_buffer) for c in buys)
            k = min(1.0, budget / need)
        else:
            k = _largest_k(
                lambda x: math.fsum(
                    x * c.delta * (1 + cash_buffer)
                    + fee_bound(c.symbol, Side.BUY, x * c.delta * (1 + cash_buffer))
                    for c in buys
                ),
                budget,
                1.0,
            )
        for c in buys:
            qty = _floor(k * c.delta / c.ref, c.inst)
            reason = _filter(c.inst, qty, c.ref)
            if reason is not None:
                skipped.append(_skip(ctx.now, c, qty, reason))
            else:
                orders.append(_order(ctx.now, c, qty))
    return orders, skipped


def _sale_net(
    symbol: str, qty: float, ref: float, rate: float, buffer: float, bound: FeeBound | None
) -> float:
    """Haircut proceeds of a market sell: the venue rate, or the charge bound when given. The
    price buffer worsens the notional; a fixed charge is not discounted by it."""
    if bound is None:
        return qty * ref * (1 - rate) * (1 - buffer)
    n = qty * ref
    return n * (1 - buffer) - bound(symbol, Side.SELL, n)


def _buy_cost(
    symbol: str, qty: float, price: float, rate: float, buffer: float, bound: FeeBound | None
) -> float:
    """Cash a buy reserves: the notional worsened by the buffer plus the fee (the venue rate on
    both, or the charge bound on the worsened notional)."""
    if bound is None:
        return qty * price * (1 + rate) * (1 + buffer)
    n = qty * price * (1 + buffer)
    return n + bound(symbol, Side.BUY, n)


def _floor(value: float, inst: Instrument) -> float:
    try:
        return floor_to_step(value, inst.qty_step)
    except InvariantError as exc:
        raise StrategyError(f"weights_to_orders: cannot round {value!r}: {exc}") from exc


def _order(ts: datetime, c: _Cand, qty: float, *, reduce_only: bool = False) -> Order:
    try:
        return Order(
            rebalance_order_id(c.symbol, ts),
            c.symbol,
            c.side,
            float(qty),
            OrderType.MARKET,
            reduce_only=reduce_only,
            tag=REBALANCE_TAG,
        )
    except InvariantError as exc:
        raise StrategyError(f"weights_to_orders: bad order for {c.symbol}: {exc}") from exc


def _skip(ts: datetime, c: _Cand, qty: float, reason: SkipReason) -> SkippedOrder:
    try:
        return SkippedOrder(ts, c.symbol, c.side, float(qty), c.ref, reason)
    except InvariantError as exc:
        raise StrategyError(f"weights_to_orders: bad skip for {c.symbol}: {exc}") from exc


@dataclass(slots=True)
class _Run:
    """Running signed position while open orders are walked in order."""

    qty: float
    posted: float
    avg_entry: float


def _order_price(o: Order, ref: float) -> float:
    if o.type == OrderType.LIMIT and o.limit_price is not None:
        return o.limit_price
    if o.type == OrderType.STOP and o.stop_price is not None:
        return o.stop_price
    return ref


def _credit(
    run: _Run,
    side: Side,
    qty: float,
    ref: float,
    rate: float,
    buffer: float,
    symbol: str = "",
    bound: FeeBound | None = None,
) -> tuple[float, float]:
    """(closing qty, close_credit of the closing part) of an order against the running position.

    With a charge `bound` the rate is the bound on the closing notional, as a fraction of it."""
    closing, _ = split_close(run.qty, side, qty)
    if closing <= 0:
        return closing, 0.0
    if bound is not None:
        # close_credit takes fee = closing * p * rate at the buffered price p; the fixed charge
        # is the bound on the unbuffered notional, whatever the buffer does to the price
        sgn = 1.0 if run.qty > 0 else -1.0
        rate = bound(symbol, side, closing * ref) / (closing * ref * (1 - sgn * buffer))
    return closing, close_credit(run.qty, run.avg_entry, run.posted, closing, ref, rate, buffer)


def _advance(run: _Run, side: Side, qty: float, price: float, lev: float) -> None:
    """Apply an order to the running position (closing part first, then opening)."""
    closing, opening = split_close(run.qty, side, qty)
    sign = 1.0 if side == Side.BUY else -1.0
    if closing > 0:
        if closing >= abs(run.qty):
            run.qty, run.posted, run.avg_entry = 0.0, 0.0, 0.0
        else:
            run.posted *= 1 - closing / abs(run.qty)
            run.qty += sign * closing
    if opening > 0:
        run.avg_entry = (abs(run.qty) * run.avg_entry + opening * price) / (abs(run.qty) + opening)
        run.posted += opening * price / lev
        run.qty += sign * opening


def _perp_orders(
    ctx: Context,
    insts: Mapping[str, Instrument],
    symbols: Sequence[str],
    w_in: Mapping[str, float],
    equity: float,
    cash: float,
    band: float,
    cap: float,
    open_orders: Sequence[Order],
    cash_buffer: float,
    lev: float,
    fee_bound: FeeBound | None = None,
) -> tuple[list[Order], list[SkippedOrder]]:
    """Perp rebalance orders: exits and reduces first, then grows."""
    refs: dict[str, float] = {}
    x0s: dict[str, float] = {}
    exits: list[tuple[_Cand, bool, bool]] = []  # (candidate, is_exit, reduce_only)
    grows: list[tuple[_Cand, float]] = []  # (candidate, base)
    alone = 0.0
    no_history: list[SkippedOrder] = []
    for sym in symbols:
        w = w_in.get(sym, 0.0)
        held = float(ctx.position(sym).qty)
        pend_buy = math.fsum(o.qty for o in open_orders if o.symbol == sym and o.side == Side.BUY)
        pend_sell = math.fsum(o.qty for o in open_orders if o.symbol == sym and o.side == Side.SELL)
        if w == 0 and held == 0 and pend_buy == 0 and pend_sell == 0:
            continue
        if w != 0 and len(ctx.history(sym, 1).close) == 0:  # not listed yet: nothing to size on
            no_history.append(
                SkippedOrder(
                    ctx.now, sym, Side.SELL if w < 0 else Side.BUY, 0.0, 0.0, "no_price_history"
                )
            )
            continue
        ref = _ref_price(ctx, sym)
        refs[sym] = ref
        inst = insts[sym]
        rate = max(inst.maker_fee, inst.taker_fee, 0.0)
        x0 = held + pend_buy - pend_sell
        x0s[sym] = x0
        delta = w * equity - x0 * ref
        if delta == 0 or abs(delta) < band * equity:
            alone += abs(x0) * ref
            continue
        t = w * equity / ref
        if x0 != 0 and (w == 0 or (t > 0) != (x0 > 0)):
            side = Side.SELL if x0 > 0 else Side.BUY
            # reduce_only only if the position itself covers the exit; pending orders can
            # make x0 differ from held, and then the exit nets at fill as a plain order.
            same_side_pending = pend_buy if x0 > 0 else pend_sell
            covered = (
                held * x0 > 0
                and same_side_pending == 0
                and abs(x0) <= abs(held) + close_tolerance(held, inst.qty_step)
            )
            exits.append((_Cand(sym, inst, side, abs(x0), ref, delta, rate), True, covered))
        elif x0 != 0 and abs(t) < abs(x0):
            side = Side.SELL if x0 > 0 else Side.BUY
            qty = min(_floor(abs(delta) / ref, inst), abs(x0))
            exits.append((_Cand(sym, inst, side, qty, ref, delta, rate), False, False))
        else:
            side = Side.BUY if w > 0 else Side.SELL
            grows.append((_Cand(sym, inst, side, 0.0, ref, delta, rate), abs(x0) * ref))

    orders: list[Order] = []
    skipped: list[SkippedOrder] = list(no_history)
    kept = 0.0
    kept_orders: list[tuple[_Cand, bool]] = []
    for c, is_exit, reduce_only in exits:
        reason = _filter(c.inst, c.qty, c.ref, check_notional=not reduce_only)
        if reason is not None:
            skipped.append(_skip(ctx.now, c, c.qty, reason))
            alone += abs(x0s[c.symbol]) * c.ref
            continue
        orders.append(_order(ctx.now, c, c.qty, reduce_only=reduce_only))
        kept_orders.append((c, is_exit))
        if not is_exit:
            kept += (abs(x0s[c.symbol]) - c.qty) * c.ref

    if grows:
        add_sum = math.fsum(abs(c.delta) for c, _ in grows)
        room = max(0.0, cap * equity - alone - kept - math.fsum(b for _, b in grows))
        k_g = min(1.0, room / add_sum)

        runs: dict[str, _Run] = {}
        free = cash
        for sym in symbols:
            pv = ctx.position(sym)
            free -= float(pv.posted_margin)
            runs[sym] = _Run(float(pv.qty), float(pv.posted_margin), float(pv.avg_entry))
        credits: list[float] = []
        reserves: list[float] = []
        for o in open_orders:
            inst = insts[o.symbol]
            rate = max(inst.maker_fee, inst.taker_fee, 0.0)
            run = runs[o.symbol]
            ref = refs[o.symbol]
            closing, credit = _credit(
                run, o.side, o.qty, ref, rate, cash_buffer, o.symbol, fee_bound
            )
            if o.type == OrderType.MARKET and closing > 0:
                credits.append(credit)
            opening = o.qty - closing
            p = _order_price(o, ref)
            if opening > 0 and fee_bound is not None:
                n = opening * p * (1 + cash_buffer)
                reserves.append(n / lev + fee_bound(o.symbol, o.side, n))
            elif opening > 0:
                reserves.append(opening * p * (1 / lev + rate) * (1 + cash_buffer))
            _advance(run, o.side, o.qty, p, lev)
        for c, is_exit in kept_orders:
            # An exit closes against the actual position only; a reduce against the walked one.
            pv = ctx.position(c.symbol)
            run = (
                _Run(float(pv.qty), float(pv.posted_margin), float(pv.avg_entry))
                if is_exit
                else runs[c.symbol]
            )
            _, credit = _credit(run, c.side, c.qty, c.ref, c.rate, cash_buffer, c.symbol, fee_bound)
            credits.append(credit)
        budget = max(0.0, free + math.fsum(credits) - math.fsum(reserves))
        if fee_bound is None:
            need = math.fsum(
                abs(c.delta) * (1 / lev + c.rate) * (1 + cash_buffer) for c, _ in grows
            )
            k = min(k_g, min(1.0, budget / need))
        else:
            k = _largest_k(
                lambda x: math.fsum(
                    x * abs(c.delta) * (1 + cash_buffer) / lev
                    + fee_bound(c.symbol, c.side, x * abs(c.delta) * (1 + cash_buffer))
                    for c, _ in grows
                ),
                budget,
                min(k_g, 1.0),
            )
        for c, _ in grows:
            qty = _floor(k * abs(c.delta) / c.ref, c.inst)
            reason = _filter(c.inst, qty, c.ref)
            if reason is not None:
                skipped.append(_skip(ctx.now, c, qty, reason))
            else:
                orders.append(_order(ctx.now, c, qty))
    return orders, skipped
