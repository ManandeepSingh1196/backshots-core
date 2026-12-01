"""Test-support tax plugins: a flat rate on each sale's realized gain.

`flat_tax` labels events with the calendar year of the sale; `untagged_flat_tax` leaves the
period label None. Targets: `tests.support.tax_plugin:flat_tax` and `:untagged_flat_tax`.
"""

from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime
from typing import Literal

from bt.core.errors import ConfigError
from bt.core.tax import LotBook, TaxEvent, TaxYear
from bt.core.types import Fill, Instrument, Side
from bt.costs.tax import PerDisposalTax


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
        year = fill.ts.year if self._tag_year else None
        return [TaxEvent(fill.ts, fill.symbol, "disposal", gain, self._rate * max(gain, 0.0), year)]

    def deferred_tax(self, positions: Mapping[str, tuple[float, float]], lots: LotBook) -> float:
        gains = (qty * px - lots.peek_cost(sym, qty) for sym, (qty, px) in positions.items())
        return self._rate * sum(max(g, 0.0) for g in gains)

    def on_funding(self, symbol: str, ts: datetime, amount: float) -> list[TaxEvent]:
        return []

    def on_liquidation(self, symbol: str, ts: datetime, qty: float, price: float) -> list[TaxEvent]:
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


class FlatTaxNoLiquidation(FlatTax):
    """FlatTax without on_liquidation: fine on spot, refused on a perp run."""

    on_liquidation = None  # pyright: ignore[reportAssignmentType]


def flat_tax_no_liquidation(rate: float) -> FlatTaxNoLiquidation:
    return FlatTaxNoLiquidation(rate)


def untagged_flat_tax(rate: float) -> FlatTax:
    return FlatTax(rate, tag_year=False)


class YearFlatTax(FlatTax):
    """Untagged FlatTax that declares its tax year (1 April, Asia/Kolkata)."""

    tax_year = TaxYear(4, 1, "Asia/Kolkata")


def year_flat_tax(rate: float) -> YearFlatTax:
    return YearFlatTax(rate, tag_year=False)


class OldKindTax(FlatTax):
    """Emits an event kind from before 0.3.0."""

    def on_fill(self, fill: Fill, lots: LotBook, inst: Instrument) -> list[TaxEvent]:
        old: Literal["withheld"] = "tds_withheld"  # type: ignore[assignment]
        return [TaxEvent(fill.ts, fill.symbol, old, 1.0, 0.01)]


def old_kind_tax(rate: float) -> OldKindTax:
    return OldKindTax(rate)


class UntaggedPerpWithholding:
    """A per-disposal tax with perp withholding whose events carry no tax year at all."""

    def __init__(self, perp_withholding_rate: float) -> None:
        self._inner = PerDisposalTax(
            0.30, 0.04, 0.0, tax_year=TaxYear(), perp_withholding_rate=perp_withholding_rate
        )

    @staticmethod
    def _strip(events: list[TaxEvent]) -> list[TaxEvent]:
        return [replace(e, tax_year=None) for e in events]

    def on_fill(self, fill: Fill, lots: LotBook, inst: Instrument) -> list[TaxEvent]:
        return self._strip(self._inner.on_fill(fill, lots, inst))

    def on_funding(self, symbol: str, ts: datetime, amount: float) -> list[TaxEvent]:
        return self._strip(self._inner.on_funding(symbol, ts, amount))

    def on_liquidation(self, symbol: str, ts: datetime, qty: float, price: float) -> list[TaxEvent]:
        return self._strip(self._inner.on_liquidation(symbol, ts, qty, price))

    def on_period_end(self, ts: datetime) -> list[TaxEvent]:
        return self._strip(self._inner.on_period_end(ts))

    def sale_withholding(
        self,
        symbol: str,
        qty: float,
        price: float,
        fee: float,
        lots: LotBook,
        skip_qty: float = 0.0,
    ) -> float:
        return self._inner.sale_withholding(symbol, qty, price, fee, lots, skip_qty)


def untagged_perp_withholding(rate: float) -> UntaggedPerpWithholding:
    return UntaggedPerpWithholding(rate)


def not_a_model() -> object:
    return object()


def broken_factory() -> FlatTax:
    raise RuntimeError("boom")


NOT_CALLABLE = 3


class BadTax(FlatTax):
    """FlatTax whose output is deliberately wrong in one `mode`."""

    def __init__(self, mode: str) -> None:
        super().__init__(0.1)
        self._mode = mode

    def on_fill(self, fill: Fill, lots: LotBook, inst: Instrument) -> list[TaxEvent]:
        if self._mode == "not_list":
            return ()  # pyright: ignore[reportReturnType]
        if self._mode == "not_event":
            return [object()]  # pyright: ignore[reportReturnType]
        if self._mode == "neg_disposal":
            return [TaxEvent(fill.ts, fill.symbol, "disposal", 1.0, -1.0, 1)]
        if self._mode == "pos_release":
            return [TaxEvent(fill.ts, fill.symbol, "withholding_released", 1.0, 1.0, 1)]
        if self._mode == "nan_event":
            return [TaxEvent(fill.ts, fill.symbol, "disposal", 1.0, float("nan"), 1)]
        if self._mode == "bool_fy":
            return [TaxEvent(fill.ts, fill.symbol, "disposal", 1.0, 1.0, True)]
        if self._mode == "str_fy":
            return [TaxEvent(fill.ts, fill.symbol, "disposal", 1.0, 1.0, "x")]  # pyright: ignore[reportArgumentType]
        return super().on_fill(fill, lots, inst)

    def on_liquidation(self, symbol: str, ts: datetime, qty: float, price: float) -> list[TaxEvent]:
        if self._mode == "not_list":
            return ()  # pyright: ignore[reportReturnType]
        if self._mode == "neg_disposal":
            return [TaxEvent(ts, symbol, "disposal", 1.0, -1.0, 1)]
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
        if self._mode == "nan_withholding":
            return float("nan")
        if self._mode == "neg_withholding":
            return -1.0
        if self._mode == "inf_withholding":
            return float("inf")
        return 0.0


def bad_tax(mode: str) -> BadTax:
    return BadTax(mode)


class FlatTaxNoDeferred(FlatTax):
    """FlatTax without deferred_tax (so it cannot run with close_at_end = false)."""

    deferred_tax = None  # pyright: ignore[reportAssignmentType]


def flat_tax_no_deferred(rate: float) -> FlatTaxNoDeferred:
    return FlatTaxNoDeferred(rate)


class BadDeferredTax(FlatTax):
    """FlatTax whose deferred_tax returns a negative number."""

    def deferred_tax(self, positions: Mapping[str, tuple[float, float]], lots: LotBook) -> float:
        return -1.0


def bad_deferred_tax(rate: float) -> BadDeferredTax:
    return BadDeferredTax(rate)
