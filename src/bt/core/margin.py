"""Pure isolated-margin maths for perpetuals. No state; bad input raises InvariantError."""

import math
from numbers import Real

from bt.core.errors import InvariantError
from bt.core.rounding import QTY_REL_TOL
from bt.core.types import Side


def _num(fn: str, name: str, x: object) -> float:
    if type(x) is float and math.isfinite(x):  # hot path: a plain finite float
        return x
    if isinstance(x, bool) or type(x).__name__ in ("bool", "bool_"):  # incl. numpy bools
        raise InvariantError(f"{fn}: {name} must be a number, got bool {x!r}")
    if isinstance(x, str) or not isinstance(x, Real):
        raise InvariantError(f"{fn}: {name} must be a number, got {x!r}")
    try:
        f = float(x)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvariantError(f"{fn}: {name} must be a number, got {x!r}") from exc
    if not math.isfinite(f):
        raise InvariantError(f"{fn}: {name} must be finite, got {f!r}")
    return f


def _check(fn: str, ok: bool, msg: str) -> None:
    if not ok:
        raise InvariantError(f"{fn}: {msg}")


def initial_margin(notional: float, leverage: float) -> float:
    """Margin needed to carry notional at leverage: notional / leverage."""
    fn = "initial_margin"
    n = _num(fn, "notional", notional)
    lev = _num(fn, "leverage", leverage)
    _check(fn, n >= 0, f"notional must be >= 0, got {n!r}")
    _check(fn, lev >= 1, f"leverage must be >= 1, got {lev!r}")
    return n / lev


def liquidation_price(
    qty: float, avg_entry: float, posted_margin: float, maint_margin_rate: float
) -> float:
    """Price at which equity of an isolated position equals its maintenance margin.

    Solves posted + qty * (P - avg_entry) == |qty| * P * mmr for P.
    Long (qty > 0): posted + qty*P - qty*avg == qty*P*mmr  =>  P = (avg - posted/qty) / (1 - mmr).
    Short (qty < 0), |q| = -qty: posted - |q|*P + |q|*avg == |q|*P*mmr
    =>  P = (avg + posted/|q|) / (1 + mmr).
    May be <= 0 for a long, meaning it can never be reached.
    """
    fn = "liquidation_price"
    q = _num(fn, "qty", qty)
    e = _num(fn, "avg_entry", avg_entry)
    m = _num(fn, "posted_margin", posted_margin)
    r = _num(fn, "maint_margin_rate", maint_margin_rate)
    _check(fn, q != 0, "qty must be != 0")
    _check(fn, e > 0, f"avg_entry must be > 0, got {e!r}")
    _check(fn, m >= 0, f"posted_margin must be >= 0, got {m!r}")
    _check(fn, 0 <= r < 1, f"maint_margin_rate must be in [0, 1), got {r!r}")
    if q > 0:
        return (e - m / q) / (1 - r)
    return (e + m / abs(q)) / (1 + r)


def bankruptcy_price(qty: float, avg_entry: float, posted_margin: float) -> float:
    """Price at which the position's loss equals its posted margin (long floored at 0)."""
    fn = "bankruptcy_price"
    q = _num(fn, "qty", qty)
    e = _num(fn, "avg_entry", avg_entry)
    m = _num(fn, "posted_margin", posted_margin)
    _check(fn, q != 0, "qty must be != 0")
    _check(fn, e > 0, f"avg_entry must be > 0, got {e!r}")
    _check(fn, m >= 0, f"posted_margin must be >= 0, got {m!r}")
    if q > 0:
        return max(e - m / q, 0.0)
    return e + m / abs(q)


def split_close(held: float, side: Side, qty: float) -> tuple[float, float]:
    """Split an order of qty into (closing_qty, opening_qty), both >= 0.

    The parts sum to qty within ulp(qty).
    An order on the side of the position, or against a flat one, is all opening. An
    opposing order closes up to |held| first and the rest opens.
    """
    fn = "split_close"
    h = _num(fn, "held", held)
    q = _num(fn, "qty", qty)
    _check(fn, q > 0, f"qty must be > 0, got {q!r}")
    if not isinstance(side, Side):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise InvariantError(f"{fn}: side must be a Side, got {side!r}")
    opposing = (h > 0 and side == Side.SELL) or (h < 0 and side == Side.BUY)
    if not opposing:
        return 0.0, q
    closing = min(q, abs(h))
    opening = q - closing
    return closing, opening


def funding_amount(qty: float, mark: float, rate: float) -> float:
    """Signed cash flow of one funding event: -qty * mark * rate (rate > 0: longs pay)."""
    fn = "funding_amount"
    q = _num(fn, "qty", qty)
    p = _num(fn, "mark", mark)
    r = _num(fn, "rate", rate)
    _check(fn, q != 0, "qty must be != 0")
    _check(fn, p > 0, f"mark must be > 0, got {p!r}")
    return -q * p * r


def close_credit(
    held: float,
    avg_entry: float,
    posted_margin: float,
    closing_qty: float,
    ref: float,
    rate: float,
    buffer: float,
) -> float:
    """Available cash a pending close frees, at a price worsened by buffer (may be negative).

    f = closing_qty / |held|, s = sign(held), p = ref * (1 - s * buffer):
    posted * f + closing_qty * s * (p - avg_entry) - closing_qty * p * rate.

    closing_qty must be > 0: callers must skip the call when split_close returns 0 closing.
    """
    fn = "close_credit"
    h = _num(fn, "held", held)
    e = _num(fn, "avg_entry", avg_entry)
    m = _num(fn, "posted_margin", posted_margin)
    c = _num(fn, "closing_qty", closing_qty)
    p0 = _num(fn, "ref", ref)
    r = _num(fn, "rate", rate)
    b = _num(fn, "buffer", buffer)
    _check(fn, h != 0, "held must be != 0")
    _check(fn, e > 0, f"avg_entry must be > 0, got {e!r}")
    _check(fn, m >= 0, f"posted_margin must be >= 0, got {m!r}")
    _check(fn, c > 0, f"closing_qty must be > 0, got {c!r}")
    _check(fn, c <= abs(h) * (1 + QTY_REL_TOL), f"closing_qty {c!r} exceeds |held| {abs(h)!r}")
    _check(fn, p0 > 0, f"ref must be > 0, got {p0!r}")
    _check(fn, r >= 0, f"rate must be >= 0, got {r!r}")
    _check(fn, 0 <= b < 1, f"buffer must be in [0, 1), got {b!r}")
    f = c / abs(h)
    s = 1.0 if h > 0 else -1.0
    p = p0 * (1 - s * b)
    return m * f + c * s * (p - e) - c * p * r
