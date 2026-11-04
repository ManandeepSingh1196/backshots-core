"""Test-support tax plugins: a flat rate on each sale's realized gain.

`flat_tax` labels events with the calendar year of the sale; `untagged_flat_tax` leaves the
period label None. Targets: `tests.support.tax_plugin:flat_tax` and `:untagged_flat_tax`.
"""

from datetime import datetime

from bt.core.errors import ConfigError
from bt.core.tax import LotBook, TaxEvent
from bt.core.types import Fill, Instrument, Side


class FlatTax:
    """Tax = rate * max(gain, 0) at each sale; period label is the sale's year or None."""

    def __init__(self, rate: float, tag_year: bool = True) -> None:
        if not 0.0 <= rate < 1.0:
            raise ConfigError(f"FlatTax rate must be in [0, 1), got {rate!r}")
        self._rate = rate
        self._tag_year = tag_year

    def on_fill(self, fill: Fill, lots: LotBook, inst: Instrument) -> list[TaxEvent]:
        if fill.side is Side.BUY:
            lots.add(fill.symbol, fill.qty, fill.price, fill.ts)
            return []
        gain = lots.remove(fill.symbol, fill.qty, fill.price, fill.ts)
        fy = fill.ts.year if self._tag_year else None
        return [TaxEvent(fill.ts, fill.symbol, "disposal", gain, self._rate * max(gain, 0.0), fy)]

    def on_funding(self, symbol: str, ts: datetime, amount: float) -> list[TaxEvent]:
        return []

    def on_period_end(self, ts: datetime) -> list[TaxEvent]:
        return []

    def sale_withholding(
        self,
        symbol: str,
        qty: float,
        price: float,
        fee: float,
        lots: LotBook,
        skip_qty: float = 0.0,
    ) -> float:
        gain = qty * price - lots.peek_cost(symbol, qty, skip_qty)
        return self._rate * max(gain, 0.0)


def flat_tax(rate: float) -> FlatTax:
    return FlatTax(rate)


def untagged_flat_tax(rate: float) -> FlatTax:
    return FlatTax(rate, tag_year=False)


def not_a_model() -> object:
    return object()


def broken_factory() -> FlatTax:
    raise RuntimeError("boom")


NOT_CALLABLE = 3
