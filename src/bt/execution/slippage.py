"""Slippage models."""

import math
from typing import Final, Protocol

from bt.core.errors import ExecutionError
from bt.core.types import Bar, Instrument, Side

DEFAULT_IMPACT_K: Final = 0.1


class SlippageModel(Protocol):
    """Adverse price move as a fraction of price for one fill."""

    def slippage_frac(self, inst: Instrument, side: Side, qty: float, bar: Bar) -> float:
        """Fraction >= 0 by which the fill price is worse than the reference."""
        ...


class FixedBps:
    """Constant slippage of bps / 10_000 for every fill.

    Invariants: 0 <= bps < 10_000 and finite. Stateless; result never depends on arguments.
    """

    def __init__(self, bps: float = 5.0) -> None:
        if not math.isfinite(bps) or not 0 <= bps < 10_000:
            raise ExecutionError(f"FixedBps.bps must be in [0, 10000), got {bps!r}")
        self._frac = bps / 10_000

    def slippage_frac(self, inst: Instrument, side: Side, qty: float, bar: Bar) -> float:
        return self._frac


class SqrtImpact:
    """Half-spread plus square-root market impact, capped at max_frac.

    slippage = min(max_frac, half_spread_bps / 10_000 + impact_k * sqrt(qty / bar.volume)).
    Invariants: half_spread_bps in [0, 10_000), impact_k >= 0, max_frac in (0, 1), all
    finite (bool rejected). Stateless and pure; same for BUY and SELL; result in [0, max_frac].
    Non-positive bar volume gives max_frac; zero qty gives the half-spread alone (capped).
    DEFAULT_IMPACT_K is an assumption, not a calibration.
    """

    def __init__(
        self,
        half_spread_bps: float = 5.0,
        impact_k: float = DEFAULT_IMPACT_K,
        max_frac: float = 0.05,
    ) -> None:
        for name, v in (
            ("half_spread_bps", half_spread_bps),
            ("impact_k", impact_k),
            ("max_frac", max_frac),
        ):
            if isinstance(v, bool) or not math.isfinite(v):
                raise ExecutionError(f"SqrtImpact.{name} must be a finite number, got {v!r}")
        if not 0 <= half_spread_bps < 10_000:
            raise ExecutionError(
                f"SqrtImpact.half_spread_bps must be in [0, 10000), got {half_spread_bps!r}"
            )
        if impact_k < 0:
            raise ExecutionError(f"SqrtImpact.impact_k must be >= 0, got {impact_k!r}")
        if not 0 < max_frac < 1:
            raise ExecutionError(f"SqrtImpact.max_frac must be in (0, 1), got {max_frac!r}")
        self._half = half_spread_bps / 10_000
        self._k = float(impact_k)
        self._cap = float(max_frac)

    def slippage_frac(self, inst: Instrument, side: Side, qty: float, bar: Bar) -> float:
        if not math.isfinite(qty) or qty < 0:
            raise ExecutionError(f"SqrtImpact: qty must be finite and >= 0, got {qty!r}")
        if not bar.volume > 0:
            return self._cap
        if qty == 0:
            return min(self._cap, self._half)
        return min(self._cap, self._half + self._k * math.sqrt(qty / bar.volume))
