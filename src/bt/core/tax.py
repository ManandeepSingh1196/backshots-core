"""Tax records, protocols and fiscal-year helpers (India FY, 1 April to 31 March IST)."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from typing import Final, Literal, Protocol, runtime_checkable

from bt.core.clock import ensure_utc
from bt.core.types import (
    Fill,
    Instrument,
    _finite,  # pyright: ignore[reportPrivateUsage]
)

IST: Final = timezone(timedelta(hours=5, minutes=30))
MODEL_PERP_SYMBOL: Final = "PERP"  # symbol of tax events that belong to the perp book as a whole


def fiscal_year(ts: datetime) -> int:
    """India fiscal year of `ts` as its starting calendar year (FY 2024 = 2024-25)."""
    local = ensure_utc(ts, "fiscal_year ts").astimezone(IST)
    return local.year if local.month >= 4 else local.year - 1


def fiscal_year_end(fy: int) -> datetime:
    """First instant of the next fiscal year: `(fy+1)-03-31T18:30:00Z` (UTC)."""
    return datetime(fy + 1, 4, 1, tzinfo=IST).astimezone(UTC)


@dataclass(frozen=True, slots=True)
class TaxEvent:
    """One tax cash movement.

    Invariants: ts is UTC; taxable_amount and tax are finite. `tax` is cash out of `cash`
    now: disposal, funding and tds_withheld >= 0, tds_released < 0, business_accrual of
    either sign (enforced by Portfolio.apply_tax, not here). fy is the India fiscal year the
    event belongs to, or None. Hashable.
    """

    ts: datetime
    symbol: str
    kind: Literal["disposal", "funding", "tds_withheld", "tds_released", "business_accrual"]
    taxable_amount: float
    tax: float
    fy: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "ts", ensure_utc(self.ts, "TaxEvent.ts"))
        _finite("TaxEvent", taxable_amount=self.taxable_amount, tax=self.tax)


class LotBook(Protocol):
    """FIFO cost basis per symbol (implemented in portfolio/lots.py)."""

    def add(self, symbol: str, qty: float, price: float, ts: datetime) -> None: ...

    def remove(self, symbol: str, qty: float, price: float, ts: datetime) -> float: ...

    def qty(self, symbol: str) -> float: ...

    def peek_cost(self, symbol: str, qty: float, skip_qty: float = 0.0) -> float: ...

    def write_off(self, symbol: str) -> float:
        """Drop all lots of `symbol` (no sale, no tax event); returns the cost basis removed."""
        ...


class TaxModel(Protocol):
    """Turns fills, funding and period ends into TaxEvents."""

    def on_fill(self, fill: Fill, lots: LotBook, inst: Instrument) -> list[TaxEvent]: ...

    def on_funding(self, symbol: str, ts: datetime, amount: float) -> list[TaxEvent]: ...

    def on_period_end(self, ts: datetime) -> list[TaxEvent]: ...

    def sale_withholding(
        self,
        symbol: str,
        qty: float,
        price: float,
        fee: float,
        lots: LotBook,
        skip_qty: float = 0.0,
    ) -> float: ...


@runtime_checkable
class PerpTaxModel(TaxModel, Protocol):
    """A tax model that can run on perps: it is also told about liquidations.

    `on_liquidation(symbol, ts, qty, price)`: qty is the signed position before the close,
    price the bankruptcy price (>= 0).
    """

    def on_liquidation(
        self, symbol: str, ts: datetime, qty: float, price: float
    ) -> list[TaxEvent]: ...


@runtime_checkable
class DeferredTaxModel(TaxModel, Protocol):
    """A tax model that can price the tax due on closing every open position.

    `deferred_tax(positions, lots)`: positions maps symbol to (signed qty, price) for every
    open position. Returns the tax only (no TDS, which is refundable) that closing all of
    them now, one fill each at its price with fee 0, would add. Never mutates anything.
    """

    def deferred_tax(
        self, positions: Mapping[str, tuple[float, float]], lots: LotBook
    ) -> float: ...
