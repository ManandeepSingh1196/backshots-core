"""Tax records, protocols and the configurable tax year."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Final, Literal, Protocol, runtime_checkable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from bt.core.clock import ensure_utc
from bt.core.errors import ConfigError
from bt.core.types import (
    Fill,
    Instrument,
    _finite,  # pyright: ignore[reportPrivateUsage]
)

MODEL_PERP_SYMBOL: Final = "PERP"  # symbol of tax events that belong to the perp book as a whole


@dataclass(frozen=True, slots=True)
class TaxYear:
    """When a tax year starts: a month and day in an IANA time zone.

    Invariants: frozen; (start_month, start_day) is a real calendar date (29 February is not
    allowed); tz is a valid IANA name; otherwise ConfigError at construction. A tax year is
    named by the calendar year, in tz, in which it starts. Year Y runs from
    `end_of(Y - 1)` (inclusive) to `end_of(Y)` (exclusive).
    """

    start_month: int = 1
    start_day: int = 1
    tz: str = "UTC"

    def __post_init__(self) -> None:
        for name, v in (("start_month", self.start_month), ("start_day", self.start_day)):
            if isinstance(v, bool) or not isinstance(v, int):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise ConfigError(f"TaxYear {name} must be an int, got {v!r}")
        try:
            date(2001, self.start_month, self.start_day)  # 2001: not a leap year
        except ValueError as exc:
            raise ConfigError(
                f"TaxYear start {self.start_month}-{self.start_day} is not a valid date: {exc}"
            ) from exc
        if not isinstance(self.tz, str):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ConfigError(f"TaxYear tz must be an IANA time zone name, got {self.tz!r}")
        try:
            ZoneInfo(self.tz)
        except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
            raise ConfigError(f"TaxYear tz {self.tz!r} is not an IANA time zone name") from exc

    @property
    def starts_on_january_first(self) -> bool:
        """True when each tax year is one calendar year (labels are plain years)."""
        return self.start_month == 1 and self.start_day == 1

    def year_of(self, ts: datetime) -> int:
        """The calendar year (in tz) in which the tax year containing `ts` starts."""
        local = ensure_utc(ts, "TaxYear.year_of ts").astimezone(ZoneInfo(self.tz))
        started = (local.month, local.day) >= (self.start_month, self.start_day)
        return local.year if started else local.year - 1

    def end_of(self, year: int) -> datetime:
        """First UTC instant of the tax year after `year`."""
        zone = ZoneInfo(self.tz)
        return datetime(year + 1, self.start_month, self.start_day, tzinfo=zone).astimezone(UTC)


@dataclass(frozen=True, slots=True)
class TaxEvent:
    """One tax cash movement.

    Invariants: ts is UTC; taxable_amount and tax are finite. `tax` is cash out of `cash`
    now: disposal, funding and withheld >= 0, withholding_released < 0, business_accrual of
    either sign (enforced by Portfolio.apply_tax, not here). tax_year is the tax year the
    event belongs to (see TaxYear), or None. Hashable.
    """

    ts: datetime
    symbol: str
    kind: Literal["disposal", "funding", "withheld", "withholding_released", "business_accrual"]
    taxable_amount: float
    tax: float
    tax_year: int | None = None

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
    open position. Returns the tax only (no withholding, which is refundable) that closing all of
    them now, one fill each at its price with fee 0, would add. Never mutates anything.
    """

    def deferred_tax(
        self, positions: Mapping[str, tuple[float, float]], lots: LotBook
    ) -> float: ...
