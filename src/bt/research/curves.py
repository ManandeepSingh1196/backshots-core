"""Walk-forward curve stitching and per-regime returns.

Pure functions: no I/O, no clock.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from itertools import pairwise

from bt.core.clock import ensure_utc
from bt.core.errors import InvariantError
from bt.research.splits import REGIMES, Regime

Curve = tuple[Sequence[datetime], Sequence[float]]


def _utc_list(ts: Sequence[datetime], name: str) -> list[datetime]:
    try:
        return [ensure_utc(t, name) for t in ts]
    except InvariantError:
        raise
    except Exception as exc:  # naive datetimes raise a domain error; anything else is bad input
        raise InvariantError(f"{name}: invalid timestamp: {exc}") from exc


def stitch_curves(curves: Sequence[Curve]) -> tuple[list[datetime], list[float]]:
    """Chain curves into one; each next curve is rescaled to start at the previous end.

    Invariants: all rows kept; timestamps strictly increasing; first values positive.
    """
    if not curves:
        raise InvariantError("stitch_curves: no curves")
    out_ts: list[datetime] = []
    out_eq: list[float] = []
    for i, (cts, ceq) in enumerate(curves):
        if len(cts) != len(ceq):
            raise InvariantError(f"curve {i}: ts and values differ in length")
        if len(cts) == 0:
            raise InvariantError(f"curve {i} is empty")
        ts = _utc_list(cts, f"curve {i} ts")
        first = float(ceq[0])
        if not math.isfinite(first) or first <= 0.0:
            raise InvariantError(f"curve {i}: first value must be positive and finite")
        for a, b in pairwise(ts):
            if b <= a:
                raise InvariantError(f"curve {i}: ts not strictly increasing")
        if out_ts and ts[0] <= out_ts[-1]:
            raise InvariantError(f"curve {i} overlaps the previous curve")
        scale = out_eq[-1] / first if out_eq else 1.0
        out_ts.extend(ts)
        out_eq.extend(float(v) * scale for v in ceq)
    return out_ts, out_eq


@dataclass(frozen=True, slots=True)
class RegimeRow:
    """Return of one regime; NaN returns exactly when n_bars == 0."""

    name: str
    start: date
    end: date
    n_bars: int
    return_pre_tax: float
    return_after_tax: float


def _regime_return(days: Sequence[date], eq: Sequence[float], regime: Regime) -> tuple[int, float]:
    idx = [i for i, d in enumerate(days) if regime.start <= d <= regime.end]
    if not idx:
        return 0, math.nan
    before = [i for i, d in enumerate(days) if d < regime.start]
    base = eq[before[-1]] if before else eq[idx[0]]
    if not math.isfinite(base) or base <= 0.0:
        raise InvariantError(f"regime {regime.name!r}: base equity must be positive and finite")
    if not math.isfinite(eq[idx[-1]]):
        raise InvariantError(f"regime {regime.name!r}: last equity must be finite")
    return len(idx), eq[idx[-1]] / base - 1.0


def regime_table(
    ts: Sequence[datetime],
    equity_pre_tax: Sequence[float],
    equity_after_tax: Sequence[float],
    regimes: Sequence[Regime] = REGIMES,
) -> tuple[RegimeRow, ...]:
    """Return per regime: last row in the regime / base - 1.

    Base is the last row before the regime, or the regime's first row if none.
    A regime with no rows keeps its row with n_bars 0 and NaN returns.
    """
    if not (len(ts) == len(equity_pre_tax) == len(equity_after_tax)):
        raise InvariantError("regime_table: ts and equity lengths differ")
    utc = _utc_list(ts, "ts")
    for a, b in pairwise(utc):
        if b <= a:
            raise InvariantError("regime_table: ts not strictly increasing")
    days = [t.date() for t in utc]
    rows: list[RegimeRow] = []
    for r in regimes:
        n, pre = _regime_return(days, equity_pre_tax, r)
        _, post = _regime_return(days, equity_after_tax, r)
        rows.append(RegimeRow(r.name, r.start, r.end, n, pre, post))
    return tuple(rows)
