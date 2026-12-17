"""Mixed run account: one spot book and one isolated-margin perp book under one equity."""

import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from types import MappingProxyType

from bt.core.clock import ensure_utc
from bt.core.errors import PortfolioError
from bt.core.events import (
    EquitySnapshot,
    FundingRecord,
    LiquidationPass,
    LiquidationRecord,
    TransferRecord,
)
from bt.core.tax import TaxEvent
from bt.core.types import (
    Book,
    Fill,
    FundingEvent,
    Instrument,
    InstrumentKind,
    PortfolioView,
    PositionView,
)
from bt.portfolio.portfolio import Portfolio

_TRANSFER_TOL = 1e-6  # same absolute cash tolerance as Portfolio


class MixedPortfolio:
    """A spot Portfolio and a perp Portfolio that share one equity but never share cash.

    Invariants: the books hold disjoint symbols (spot instruments are SPOT, perp ones PERP);
    equity == spot.equity + perp.equity and cash == spot.cash + perp.cash; money moves between
    the books only through `transfer` (equity is unchanged by it); every call that targets a
    symbol is routed to the book that owns it; fill, mark, liquidation and transfer timestamps
    never go backwards across both books (a done transfer advances the shared clock); a
    rejected transfer changes nothing; `mark` marks both books so their clocks stay together.
    Per book, equity - initial == realized + unrealized - fees - funding - tax holds against
    the initial cash plus the net transfers in; combined, transfers cancel.
    """

    def __init__(
        self,
        initial_spot_cash: float,
        initial_perp_wallet: float,
        spot_instruments: Sequence[Instrument],
        perp_instruments: Sequence[Instrument],
        *,
        margin_leverage: float,
    ) -> None:
        if any(i.kind != InstrumentKind.SPOT for i in spot_instruments):
            raise PortfolioError("spot_instruments must all be spot")
        if any(i.kind != InstrumentKind.PERP for i in perp_instruments):
            raise PortfolioError("perp_instruments must all be perp")
        self._spot = Portfolio(initial_spot_cash, spot_instruments)
        self._perp = Portfolio(
            initial_perp_wallet, perp_instruments, margin_leverage=margin_leverage
        )
        self._book_of: dict[str, Book] = {i.symbol: "spot" for i in spot_instruments}
        for inst in perp_instruments:
            if inst.symbol in self._book_of:
                raise PortfolioError(f"symbol {inst.symbol!r} is in both books")
            self._book_of[inst.symbol] = "perp"
        self._margin_leverage = margin_leverage
        self._last_event_ts: datetime | None = None

    def _book(self, book: Book) -> Portfolio:
        if book == "spot":
            return self._spot
        if book == "perp":
            return self._perp
        raise PortfolioError(f"unknown book {book!r}")

    def _owner(self, symbol: str) -> Portfolio:
        book = self._book_of.get(symbol)
        if book is None:
            raise PortfolioError(f"unknown symbol {symbol!r}")
        return self._book(book)

    def _not_before(self, ts: datetime, what: str) -> None:
        if self._last_event_ts is not None and ts < self._last_event_ts:
            raise PortfolioError(
                f"{what} ts {ts.isoformat()} before last event {self._last_event_ts.isoformat()}"
            )

    @property
    def ts(self) -> datetime | None:
        """Last mark time; None before the first mark."""
        return self._spot.ts

    @property
    def margin_leverage(self) -> float:
        return self._margin_leverage

    @property
    def equity(self) -> float:
        return self._spot.equity + self._perp.equity

    @property
    def cash(self) -> float:
        return self._spot.cash + self._perp.cash

    @property
    def withheld_held(self) -> float:
        return self._spot.withheld_held + self._perp.withheld_held

    @property
    def tax_payable(self) -> float:
        return self._spot.tax_payable + self._perp.tax_payable

    @property
    def available_cash(self) -> float:
        raise PortfolioError("available_cash is per book in a mixed run: use book_cash(book)")

    def book_cash(self, book: Book) -> float:
        """Available cash of one book."""
        return self._book(book).available_cash

    def view_for(self, book: Book) -> PortfolioView:
        """Read-only view of one book (its own cash, equity and positions)."""
        return self._book(book).view()

    def view(self) -> PortfolioView:
        """Read-only live proxy of the combined book."""
        return _MixedViewProxy(self)

    def position(self, symbol: str) -> PositionView:
        return self._owner(symbol).position(symbol)

    def positions(self) -> Mapping[str, PositionView]:
        merged = {**self._spot.positions(), **self._perp.positions()}
        return MappingProxyType(dict(sorted(merged.items())))

    def apply_fill(self, fill: Fill) -> None:
        owner = self._owner(fill.symbol)
        self._not_before(fill.ts, f"fill {fill.order_id}")
        owner.apply_fill(fill)
        self._last_event_ts = fill.ts

    def apply_charge(self, symbol: str, amount: float, ts: datetime) -> None:
        """Route by symbol to its book; see `Portfolio.apply_charge`."""
        owner = self._owner(symbol)
        ts = ensure_utc(ts, "apply_charge.ts")
        self._not_before(ts, f"charge on {symbol}")
        owner.apply_charge(symbol, amount, ts)
        self._last_event_ts = ts

    def apply_tax(self, event: TaxEvent) -> None:
        """Route by symbol; funding-tax and business-accrual events always go to the perp book."""
        perp_only = event.kind in ("funding", "business_accrual")
        owner = self._perp if perp_only else self._owner(event.symbol)
        owner.apply_tax(event)

    def apply_funding(self, event: FundingEvent, applied_ts: datetime) -> FundingRecord | None:
        return self._owner(event.symbol).apply_funding(event, applied_ts)

    def liquidation_price(self, symbol: str) -> float | None:
        return self._owner(symbol).liquidation_price(symbol)

    def liquidate(
        self, symbol: str, ts: datetime, trigger_price: float, phase: LiquidationPass
    ) -> LiquidationRecord:
        owner = self._owner(symbol)
        ts = ensure_utc(ts, "liquidation ts")
        self._not_before(ts, "liquidate")
        record = owner.liquidate(symbol, ts, trigger_price, phase)
        self._last_event_ts = ts
        return record

    def write_off(self, symbol: str, ts: datetime) -> float:
        """Write a held position off in the book that owns it (the other book is untouched)."""
        owner = self._owner(symbol)
        ts = ensure_utc(ts, "write_off ts")
        self._not_before(ts, "write_off")
        lost = owner.write_off(symbol, ts)
        self._last_event_ts = ts
        return lost

    def mark(self, ts: datetime, prices: Mapping[str, float]) -> None:
        """Mark both books (atomic: bad input changes neither)."""
        ts = ensure_utc(ts, "mark ts")
        self._not_before(ts, "mark")
        spot: dict[str, float] = {}
        perp: dict[str, float] = {}
        for sym, price in prices.items():
            book = self._book_of.get(sym)
            if book is None:
                raise PortfolioError(f"mark: unknown symbol {sym!r}")
            if not math.isfinite(price) or price <= 0:
                raise PortfolioError(f"mark: bad price for {sym}: {price!r}")
            (spot if book == "spot" else perp)[sym] = price
        self._spot.mark(ts, spot)
        self._perp.mark(ts, perp)
        self._last_event_ts = ts

    def snapshot(self) -> EquitySnapshot:
        """Both books' snapshots summed field by field; needs a prior mark."""
        a, b = self._spot.snapshot(), self._perp.snapshot()
        return EquitySnapshot(
            ts=a.ts,
            equity=a.equity + b.equity,
            cash=a.cash + b.cash,
            gross_exposure=a.gross_exposure + b.gross_exposure,
            net_exposure=a.net_exposure + b.net_exposure,
            realized_pnl=a.realized_pnl + b.realized_pnl,
            fees_paid=a.fees_paid + b.fees_paid,
            slippage_paid=a.slippage_paid + b.slippage_paid,
            funding_paid=a.funding_paid + b.funding_paid,
            tax_paid=a.tax_paid + b.tax_paid,
            withheld_held=a.withheld_held + b.withheld_held,
            tax_payable=a.tax_payable + b.tax_payable,
        )

    def transfer(self, amount: float, to: Book, ts: datetime) -> TransferRecord:
        """Move `amount` of the other book's available cash into book `to`.

        Rejected (nothing changes) as bad_amount when amount is not finite or <= 0, and as
        insufficient_funds when it exceeds the source's available cash by more than 1e-6.
        """
        ts = ensure_utc(ts, "transfer ts")
        self._not_before(ts, "transfer")
        dest = self._book(to)
        source = self._perp if to == "spot" else self._spot
        if not math.isfinite(amount) or amount <= 0:
            return TransferRecord(ts, amount, to, "rejected", "bad_amount")
        if amount > source.available_cash + _TRANSFER_TOL:
            return TransferRecord(ts, amount, to, "rejected", "insufficient_funds")
        # Portfolio has no deposit API and is not ours to change: move the wallet cash directly.
        source._cash -= amount  # pyright: ignore[reportPrivateUsage]
        dest._cash += amount  # pyright: ignore[reportPrivateUsage]
        dest.settle_tax_payable()  # tax owed is paid before the strategy can use the money
        self._last_event_ts = ts
        return TransferRecord(ts, amount, to, "done")


class _MixedViewProxy:
    """Read-only live window onto a MixedPortfolio (combined equity and cash, per-book cash)."""

    __slots__ = ("_p",)

    def __init__(self, portfolio: MixedPortfolio) -> None:
        self._p = portfolio

    @property
    def ts(self) -> datetime | None:
        return self._p.ts

    @property
    def cash(self) -> float:
        return self._p.cash

    @property
    def available_cash(self) -> float:
        return self._p.available_cash

    @property
    def equity(self) -> float:
        return self._p.equity

    @property
    def margin_leverage(self) -> float:
        return self._p.margin_leverage

    def book_cash(self, book: Book) -> float:
        return self._p.book_cash(book)

    def position(self, symbol: str) -> PositionView:
        return self._p.position(symbol)

    def positions(self) -> Mapping[str, PositionView]:
        return self._p.positions()
