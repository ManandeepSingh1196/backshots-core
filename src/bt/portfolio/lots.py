"""FIFO spot cost-basis book."""

import math
from datetime import datetime

from bt.core.clock import ensure_utc
from bt.core.errors import BtError, PortfolioError
from bt.core.rounding import QTY_REL_TOL


def _check_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not math.isfinite(value):
        raise PortfolioError(f"{name} must be finite, got {value!r}")
    return float(value)


class FifoLotBook:
    """Per-symbol FIFO lots of spot holdings.

    Invariants: every stored lot has qty > QTY_REL_TOL * max(1, qty) and a finite
    positive unit cost; lots are kept oldest first; symbols are independent; a failed
    call (PortfolioError) changes nothing; `peek_cost` never mutates state.
    """

    def __init__(self) -> None:
        self._lots: dict[str, list[tuple[float, float, datetime]]] = {}

    def add(self, symbol: str, qty: float, price: float, ts: datetime) -> None:
        q = _check_finite("qty", qty)
        p = _check_finite("price", price)
        if q <= 0.0 or p <= 0.0:
            raise PortfolioError(f"add: qty and price must be > 0, got {qty!r}, {price!r}")
        try:
            t = ensure_utc(ts)
        except BtError as exc:
            raise PortfolioError(f"add: bad ts: {exc}") from exc
        self._lots.setdefault(symbol, []).append((q, p, t))

    def qty(self, symbol: str) -> float:
        return math.fsum(q for q, _, _ in self._lots.get(symbol, ()))

    def lots(self, symbol: str) -> tuple[tuple[float, float, datetime], ...]:
        return tuple(self._lots.get(symbol, ()))

    def _walk(
        self, symbol: str, qty: float, skip_qty: float
    ) -> tuple[float, list[tuple[float, float, datetime]]]:
        """FIFO cost of `qty` after `skip_qty`, and the lots left if they were removed."""
        q = _check_finite("qty", qty)
        skip = _check_finite("skip_qty", skip_qty)
        if q < 0.0 or skip < 0.0:
            raise PortfolioError(f"qty and skip_qty must be >= 0, got {qty!r}, {skip_qty!r}")
        lots = self._lots.get(symbol, [])
        held = math.fsum(x for x, _, _ in lots)
        tol = QTY_REL_TOL * max(1.0, held)
        if skip + q > held + tol:
            raise PortfolioError(
                f"{symbol}: cannot consume {skip + q!r} (skip {skip!r} + qty {q!r}); held {held!r}"
            )
        full = skip + q >= held - tol
        costs: list[float] = []
        left: list[tuple[float, float, datetime]] = []
        to_skip = skip
        need = q
        for lq, unit, ts in lots:
            if to_skip >= lq:
                to_skip -= lq
                left.append((lq, unit, ts))
                continue
            if need <= 0.0:
                left.append((lq, unit, ts))
                continue
            avail = lq - to_skip
            to_skip = 0.0
            take = min(avail, need)
            if take >= avail - QTY_REL_TOL * max(1.0, lq):
                take = avail  # lot fully consumed (within tolerance)
            if take > 0.0:
                costs.append(lq * unit if take == lq else take * unit)
                need = max(need - take, 0.0)
            rem = lq - take  # the skipped part of this lot stays
            if rem > QTY_REL_TOL * max(1.0, lq):
                left.append((rem, unit, ts))
        if full:
            left = []
        return math.fsum(costs), left

    def peek_cost(self, symbol: str, qty: float, skip_qty: float = 0.0) -> float:
        return self._walk(symbol, qty, skip_qty)[0]

    def write_off(self, symbol: str) -> float:
        """Drop every lot of `symbol` without a sale; returns the cost basis removed."""
        lots = self._lots.pop(symbol, [])
        return math.fsum(q * unit for q, unit, _ in lots)

    def remove(self, symbol: str, qty: float, price: float, ts: datetime) -> float:
        p = _check_finite("price", price)
        if p <= 0.0:
            raise PortfolioError(f"remove: price must be > 0, got {price!r}")
        try:
            ensure_utc(ts)
        except BtError as exc:
            raise PortfolioError(f"remove: bad ts: {exc}") from exc
        cost, left = self._walk(symbol, qty, 0.0)
        if left:
            self._lots[symbol] = left
        else:
            self._lots.pop(symbol, None)
        return float(qty) * p - cost
