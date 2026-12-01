"""Exact CurveStats comparison that treats NaN as equal to NaN."""

import math
from dataclasses import astuple

from bt.analytics.metrics import CurveStats


def same_stats(a: CurveStats, b: CurveStats) -> bool:
    """True when every field is exactly equal, or NaN on both sides.

    Plain `==` on a dataclass can't be used: from Python 3.13 it compares fields with `==`, so a
    NaN field (sortino or calmar on a flat curve) never equals itself. On 3.12 it only passed
    because both sides held the same NaN object.
    """
    return all(
        x == y or (math.isnan(x) and math.isnan(y))
        for x, y in zip(astuple(a), astuple(b), strict=True)
    )
