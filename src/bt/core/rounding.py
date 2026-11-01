"""Exact grid rounding shared by execution and strategies. Stdlib only."""

import math
from decimal import Decimal, InvalidOperation
from typing import Final

from bt.core.errors import InvariantError


def _coerce(name: str, x: object, fn: str = "floor_to_step") -> float:
    if isinstance(x, bool) or type(x).__name__ in ("bool", "bool_"):  # incl. numpy bools
        raise InvariantError(f"{fn}: {name} must be a number, got bool {x!r}")
    try:
        f = float(x)  # pyright: ignore[reportArgumentType]
    except (TypeError, ValueError) as exc:
        raise InvariantError(f"{fn}: {name} must be a number, got {x!r}") from exc
    if not math.isfinite(f):
        raise InvariantError(f"{fn}: {name} must be finite, got {f!r}")
    return f


def floor_to_step(value: float, step: float) -> float:
    """Exact Decimal floor of value to a multiple of step.

    Coerces with float() first, so numpy scalars work. Always returns a Python float.
    value must be finite and >= 0, step finite and > 0, neither a bool; else InvariantError.
    """
    v = _coerce("value", value)
    s = _coerce("step", step)
    if v < 0:
        raise InvariantError(f"floor_to_step: value must be >= 0, got {v!r}")
    if s <= 0:
        raise InvariantError(f"floor_to_step: step must be > 0, got {s!r}")
    try:
        dstep = Decimal(repr(s))
        return float((Decimal(repr(v)) // dstep) * dstep)
    except InvalidOperation as exc:
        raise InvariantError(f"floor_to_step: {v!r} is too large for step {s!r}") from exc


QTY_REL_TOL: Final = 1e-9


def close_tolerance(held: float, step: float) -> float:
    """Quantity below which a remainder of held counts as fully closed.

    min(QTY_REL_TOL * max(step, |held|) + ulp(held), step / 2). Shared by the portfolio,
    validate_order and BrokerSim. held finite, step finite and > 0, neither a bool.
    """
    h = _coerce("held", held, "close_tolerance")
    s = _coerce("step", step, "close_tolerance")
    if s <= 0:
        raise InvariantError(f"close_tolerance: step must be > 0, got {s!r}")
    return min(QTY_REL_TOL * max(s, abs(h)) + math.ulp(h), 0.5 * s)
