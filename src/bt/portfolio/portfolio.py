"""Spot and isolated-margin perp portfolio: cash, positions, fees, funding, liquidation, view."""

import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from types import MappingProxyType

from bt.core.clock import ensure_utc
from bt.core.errors import PortfolioError
from bt.core.events import EquitySnapshot, FundingRecord, LiquidationPass, LiquidationRecord
from bt.core.margin import bankruptcy_price, funding_amount, split_close
from bt.core.margin import liquidation_price as _liquidation_price
from bt.core.rounding import QTY_REL_TOL, close_tolerance
from bt.core.tax import TaxEvent
from bt.core.types import (
    Fill,
    FundingEvent,
    Instrument,
    InstrumentKind,
    PortfolioView,
    Position,
    PositionView,
    Side,
)

# Aliases for the shared tolerances; _CASH_ABS_TOL is a private copy of bt.execution.rules'
# (portfolio may import only bt.core). T019 and test_tolerance_parity assert they stay equal.
_QTY_REL_TOL = QTY_REL_TOL
_CASH_ABS_TOL = 1e-6


def _opened_at(
    old_qty: float, new_qty: float, opened: datetime | None, ts: datetime
) -> datetime | None:
    """opened_at after a fill: set when flat becomes non-flat or the sign flips, cleared when
    flat, otherwise kept."""
    if new_qty == 0.0:
        return None
    if old_qty == 0.0 or (old_qty > 0) != (new_qty > 0):
        return ts
    return opened


class Portfolio:
    """Portfolio of one instrument kind: spot, or isolated-margin perps (long or short).

    Invariants: all instruments share one kind; a perp has margin_leverage * maint_margin_rate
    < 1. Spot: no shorting (every qty >= 0); cash >= -1e-6 after any accepted fill;
    equity == cash + sum(qty * last mark). Perp: cash is the wallet, available_cash == cash -
    sum(posted_margin), posted_margin >= 0 per position (0 when flat), and
    equity == cash + sum(qty * (mark - avg_entry)). Sums run in ascending symbol order.
    On both kinds equity - initial_cash == realized + unrealized - fees_paid - funding_paid
    - tax_paid + tax_payable (funding_paid is 0 on spot; liquidation losses are inside
    realized; fees are never part of avg_entry or posted_margin). tax_payable >= 0 and only
    arises on perps: a disposal, funding or accrual tax larger than the available cash debits
    only that cash and the rest waits in tax_payable, settled first from any later rise in
    available cash; available cash never falls below -1e-6 because of tax. A position's
    opened_at is the ts of the fill that took it from flat (or flipped it); it is None when
    flat. apply_fill, mark, apply_funding, liquidate and write_off are atomic (a PortfolioError
    leaves state unchanged); fill, mark, liquidation and write-off timestamps never go
    backwards; funding has its own clock; no state is shared between instances.
    """

    def __init__(
        self,
        initial_cash: float,
        instruments: Sequence[Instrument],
        *,
        margin_leverage: float = 1.0,
    ) -> None:
        if not math.isfinite(initial_cash) or initial_cash <= 0:
            raise PortfolioError(f"initial_cash must be finite and > 0, got {initial_cash!r}")
        if not instruments:
            raise PortfolioError("instruments must be non-empty")
        symbols = [i.symbol for i in instruments]
        if len(set(symbols)) != len(symbols):
            raise PortfolioError(f"duplicate instrument symbols: {sorted(symbols)}")
        if (
            isinstance(margin_leverage, bool)  # pyright: ignore[reportUnnecessaryIsInstance]
            or not math.isfinite(margin_leverage)
            or margin_leverage < 1
        ):
            raise PortfolioError(
                f"margin_leverage must be finite and >= 1, got {margin_leverage!r}"
            )
        self._margin_leverage = margin_leverage
        kinds = {i.kind for i in instruments}
        if len(kinds) != 1:
            raise PortfolioError(
                f"all instruments must share one kind, got {sorted(k.value for k in kinds)}"
            )
        self._perp = InstrumentKind.PERP in kinds
        if self._perp:
            for inst in instruments:
                if margin_leverage * inst.maint_margin_rate >= 1:
                    raise PortfolioError(
                        f"{inst.symbol}: margin_leverage * maint_margin_rate must be < 1, got "
                        f"{margin_leverage!r} * {inst.maint_margin_rate!r}"
                    )
        self._mmr: dict[str, float] = {i.symbol: i.maint_margin_rate for i in instruments}
        self._initial_cash = initial_cash
        self._steps: dict[str, float] = {i.symbol: i.qty_step for i in instruments}
        self._order: tuple[str, ...] = tuple(sorted(symbols))
        self._pos: dict[str, Position] = {s: Position(s, 0.0, 0.0) for s in self._order}
        self._marks: dict[str, float] = {}
        self._flat: dict[str, PositionView] = {}  # PositionView is frozen, so flat views are shared
        self._cash = initial_cash
        self._ts: datetime | None = None
        self._last_event_ts: datetime | None = None  # latest accepted fill, mark or liquidation
        self._last_funding_ts: datetime | None = None  # latest accepted funding event
        self._funding_paid = 0.0
        self._fees_paid = 0.0
        self._slippage_paid = 0.0
        self._realized = 0.0
        self._tax_paid = 0.0
        self._withheld_held = 0.0
        self._tax_payable = 0.0
        self._charged = False  # apply_charge was called: cash may have gone negative

    @property
    def ts(self) -> datetime | None:
        """Last mark time; None before the first mark."""
        return self._ts

    @property
    def cash(self) -> float:
        return self._cash

    @property
    def withheld_held(self) -> float:
        """Tax withheld and not yet released (USDT); excluded from equity."""
        return self._withheld_held

    @property
    def tax_payable(self) -> float:
        """Perp tax due but not yet debited for lack of available cash (USDT, >= 0).

        Counted in tax_paid, not yet out of cash; settled from later positive cash changes.
        Equity after tax is equity - tax_payable."""
        return self._tax_payable

    @property
    def margin_leverage(self) -> float:
        return self._margin_leverage

    @property
    def available_cash(self) -> float:
        """Spot: cash. Perp: wallet cash minus the margin posted on open positions."""
        if not self._perp:
            return self._cash
        return self._cash - sum(self._pos[s].posted_margin for s in self._order)

    @property
    def equity(self) -> float:
        total = self._cash
        for s in self._order:
            pos = self._pos[s]
            if pos.qty != 0.0:
                if self._perp:
                    total += pos.qty * (self._marks[s] - pos.avg_entry)
                else:
                    total += pos.qty * self._marks[s]
        return total

    def position(self, symbol: str) -> PositionView:
        pos = self._pos.get(symbol)
        if pos is None:
            raise PortfolioError(f"unknown symbol {symbol!r}")
        if pos.qty == 0.0:
            flat = self._flat.get(symbol)
            if flat is None:
                flat = self._flat[symbol] = PositionView(symbol, 0.0, 0.0, 0.0, 0.0)
            return flat
        mark = self._marks[symbol]
        return PositionView(
            symbol,
            pos.qty,
            pos.avg_entry,
            pos.qty * mark,
            pos.qty * (mark - pos.avg_entry),
            pos.posted_margin,
            pos.opened_at,
        )

    def positions(self) -> Mapping[str, PositionView]:
        out = {s: self.position(s) for s in self._order if self._pos[s].qty != 0.0}
        return MappingProxyType(out)

    def apply_fill(self, fill: Fill) -> None:
        """Apply a fill atomically; raises PortfolioError and changes nothing on violation."""
        pos = self._pos.get(fill.symbol)
        if pos is None:
            raise PortfolioError(f"fill {fill.order_id}: unknown symbol {fill.symbol!r}")
        if self._last_event_ts is not None and fill.ts < self._last_event_ts:
            raise PortfolioError(
                f"fill {fill.order_id}: ts {fill.ts.isoformat()} before last event "
                f"{self._last_event_ts.isoformat()}"
            )
        step = self._steps[fill.symbol]
        if self._perp:
            self._apply_perp_fill(fill, pos, step)
            return
        notional = fill.qty * fill.price
        if fill.side == Side.BUY:
            new_cash = self._cash - (notional + fill.fee)
            if new_cash < -_CASH_ABS_TOL:
                raise PortfolioError(
                    f"fill {fill.order_id}: buy would leave cash {new_cash!r} (overspend)"
                )
            new_qty = pos.qty + fill.qty
            new_avg = (pos.qty * pos.avg_entry + notional) / new_qty
            new_realized = self._realized
            trade_pnl = 0.0
        else:
            new_qty = pos.qty - fill.qty
            # Capped at half a step so a whole-step oversell is never forgiven.
            tol = close_tolerance(pos.qty, step)
            if new_qty < -tol:
                raise PortfolioError(
                    f"fill {fill.order_id}: sell {fill.qty!r} exceeds holding {pos.qty!r}"
                )
            new_cash = self._cash + notional - fill.fee
            new_avg = pos.avg_entry
            trade_pnl = (fill.price - pos.avg_entry) * fill.qty
            new_realized = self._realized + trade_pnl
            if abs(new_qty) <= tol:
                new_qty = 0.0
                new_avg = 0.0
        # All checks passed: mutate.
        self._cash = new_cash
        pos.opened_at = _opened_at(pos.qty, new_qty, pos.opened_at, fill.ts)
        pos.qty = new_qty
        pos.avg_entry = new_avg
        self._realized = new_realized
        pos.realized_pnl += trade_pnl
        self._last_event_ts = fill.ts
        self._fees_paid += fill.fee
        self._slippage_paid += fill.slippage_cost
        self._marks.setdefault(fill.symbol, fill.price)

    def _apply_perp_fill(self, fill: Fill, pos: Position, step: float) -> None:
        held = pos.qty
        closing, opening = split_close(held, fill.side, fill.qty)
        tol = close_tolerance(held, step)
        if closing > 0 and opening <= tol:
            opening = 0.0  # an oversell within tolerance is not a dust flip
        abs_held = abs(held)
        sgn = 1.0 if held > 0 else -1.0
        pnl = 0.0
        posted = pos.posted_margin
        new_qty = held
        new_avg = pos.avg_entry
        if closing > 0:
            pnl = closing * sgn * (fill.price - pos.avg_entry)
            if abs_held - closing <= tol:
                new_qty, new_avg, posted = 0.0, 0.0, 0.0
            else:
                posted = posted * (1 - closing / abs_held)
                new_qty = held - sgn * closing
        if opening > 0:
            delta = opening if fill.side == Side.BUY else -opening
            old_abs = abs(new_qty)
            new_avg = (old_abs * new_avg + opening * fill.price) / (old_abs + opening)
            new_qty = new_qty + delta
            posted += opening * fill.price / self._margin_leverage
        new_cash = self._cash + pnl - fill.fee
        if opening > 0:
            if new_cash < -_CASH_ABS_TOL:
                raise PortfolioError(f"fill {fill.order_id}: would leave wallet cash {new_cash!r}")
            others = sum(self._pos[s].posted_margin for s in self._order if s != fill.symbol)
            avail = new_cash - others - posted
            if avail < -_CASH_ABS_TOL:
                raise PortfolioError(
                    f"fill {fill.order_id}: insufficient margin, available would be {avail!r}"
                )
        # All checks passed: mutate.
        self._cash = new_cash
        pos.opened_at = _opened_at(held, new_qty, pos.opened_at, fill.ts)
        pos.qty = new_qty
        pos.avg_entry = new_avg
        pos.posted_margin = posted
        pos.realized_pnl += pnl
        self._realized += pnl
        self._last_event_ts = fill.ts
        self._fees_paid += fill.fee
        self._slippage_paid += fill.slippage_cost
        self._marks.setdefault(fill.symbol, fill.price)
        self._settle_payable()

    def apply_charge(self, symbol: str, amount: float, ts: datetime) -> None:
        """Debit a charge line (not a fill) from cash and add it to fees_paid; negative credits.

        Atomic: PortfolioError (nothing changes) on an unknown symbol, a naive ts, a non-finite
        amount or a ts before the last event. Cash may go below zero (a real broker debits
        anyway); the caller logs it. Positions and lots are untouched.
        """
        if symbol not in self._pos:
            raise PortfolioError(f"charge: unknown symbol {symbol!r}")
        ts = ensure_utc(ts, "apply_charge.ts")
        if not math.isfinite(amount):
            raise PortfolioError(f"charge on {symbol}: non-finite amount {amount!r}")
        if self._last_event_ts is not None and ts < self._last_event_ts:
            raise PortfolioError(
                f"charge on {symbol}: ts {ts.isoformat()} before last event "
                f"{self._last_event_ts.isoformat()}"
            )
        self._cash -= amount
        self._fees_paid += amount
        self._charged = True
        self._last_event_ts = ts
        self._settle_payable()

    def apply_tax(self, event: TaxEvent) -> None:
        """Apply one tax event atomically; PortfolioError (nothing changes) on violation.

        Cash is the wallet on perps too; posted margin is never touched."""
        tax = event.tax
        if not math.isfinite(tax):
            raise PortfolioError(f"apply_tax: non-finite tax {tax!r}")
        release = event.kind == "withholding_released"
        if release:
            if tax >= 0:
                raise PortfolioError(
                    f"apply_tax: withholding_released tax must be < 0, got {tax!r}"
                )
            if -tax > self._withheld_held + _CASH_ABS_TOL:
                raise PortfolioError(
                    f"apply_tax: release {-tax!r} exceeds withheld_held {self._withheld_held!r}"
                )
        elif tax < 0 and event.kind != "business_accrual":  # an accrual may release tax
            raise PortfolioError(f"apply_tax: {event.kind} tax must be >= 0, got {tax!r}")
        debit = tax
        owed = 0.0
        # Perp tax beyond the available cash waits in tax_payable. A spot book gets the same once
        # apply_charge has been used on it (a charge can overdraw it, and a sale that lifts cash
        # a little must not crash on its tax); venue spot books never call it and keep refusing.
        capped = self._perp or self._charged
        if capped and tax > 0 and event.kind in ("disposal", "funding", "business_accrual"):
            debit = min(tax, max(self.available_cash, 0.0))
            owed = tax - debit
        new_cash = self._cash - debit
        # A charge can leave cash negative; a release or a credit that does not lower it further
        # is still fine, any further unaffordable debit is refused.
        if debit > 0 and new_cash < -_CASH_ABS_TOL:
            raise PortfolioError(f"apply_tax: would leave cash {new_cash!r}")
        # All checks passed: mutate.
        self._cash = new_cash
        self._tax_payable += owed
        if release:
            self._withheld_held = max(self._withheld_held + tax, 0.0)
        elif event.kind == "withheld":
            self._withheld_held += tax
        else:
            self._tax_paid += tax
        self._settle_payable()

    def settle_tax_payable(self) -> None:
        """Pay tax_payable from available cash (called after any cash arrives from outside)."""
        self._settle_payable()

    def _settle_payable(self) -> None:
        """Pay tax_payable from available cash, if any."""
        if self._tax_payable <= 0.0:
            return
        pay = min(self._tax_payable, max(self.available_cash, 0.0))
        self._cash -= pay
        self._tax_payable -= pay
        if self._tax_payable < 1e-12:
            self._tax_payable = 0.0

    def apply_funding(self, event: FundingEvent, applied_ts: datetime) -> FundingRecord | None:
        """Apply one funding event; None when the position is flat.

        Paid funding also erodes posted margin (floored at 0); received funding does not add.
        Uses its own clock, so it never blocks later fills or marks.
        """
        applied_ts = ensure_utc(applied_ts, "applied_ts")
        pos = self._pos.get(event.symbol)
        if pos is None:
            raise PortfolioError(f"funding: unknown symbol {event.symbol!r}")
        if not self._perp:
            raise PortfolioError(f"funding: {event.symbol} is not a perp")
        if self._last_funding_ts is not None and event.ts < self._last_funding_ts:
            raise PortfolioError(
                f"funding ts {event.ts.isoformat()} before last funding "
                f"{self._last_funding_ts.isoformat()}"
            )
        if pos.qty == 0.0:
            self._last_funding_ts = event.ts
            return None
        mark = self._marks[event.symbol]
        amount = funding_amount(pos.qty, mark, event.rate)
        record = FundingRecord(
            event.ts, applied_ts, event.symbol, event.rate, pos.qty, mark, amount
        )
        self._cash += amount
        self._funding_paid -= amount
        if amount < 0:
            pos.posted_margin = max(pos.posted_margin + amount, 0.0)
        self._last_funding_ts = event.ts
        self._settle_payable()
        return record

    def liquidation_price(self, symbol: str) -> float | None:
        """Liquidation price of an open perp position; None when flat or spot."""
        pos = self._pos.get(symbol)
        if pos is None:
            raise PortfolioError(f"unknown symbol {symbol!r}")
        if not self._perp or pos.qty == 0.0:
            return None
        return _liquidation_price(pos.qty, pos.avg_entry, pos.posted_margin, self._mmr[symbol])

    def liquidate(
        self, symbol: str, ts: datetime, trigger_price: float, phase: LiquidationPass
    ) -> LiquidationRecord:
        """Close a perp position at its bankruptcy price, losing exactly its posted margin."""
        ts = ensure_utc(ts, "liquidation ts")
        pos = self._pos.get(symbol)
        if pos is None:
            raise PortfolioError(f"liquidate: unknown symbol {symbol!r}")
        if not self._perp or pos.qty == 0.0:
            raise PortfolioError(f"liquidate: {symbol} has no open perp position")
        if not math.isfinite(trigger_price) or trigger_price <= 0:
            raise PortfolioError(f"liquidate: bad trigger price {trigger_price!r}")
        if self._last_event_ts is not None and ts < self._last_event_ts:
            raise PortfolioError(
                f"liquidate ts {ts.isoformat()} before last event {self._last_event_ts.isoformat()}"
            )
        liq = _liquidation_price(pos.qty, pos.avg_entry, pos.posted_margin, self._mmr[symbol])
        crossed = trigger_price <= liq if pos.qty > 0 else trigger_price >= liq
        if not crossed:
            raise PortfolioError(
                f"liquidate {symbol}: trigger {trigger_price!r} does not cross {liq!r}"
            )
        record = LiquidationRecord(
            ts,
            symbol,
            pos.qty,
            pos.avg_entry,
            liq,
            trigger_price,
            bankruptcy_price(pos.qty, pos.avg_entry, pos.posted_margin),
            pos.posted_margin,
            phase,
        )
        lost = pos.posted_margin
        self._realized -= lost
        pos.realized_pnl -= lost
        self._cash -= lost
        pos.qty = 0.0
        pos.avg_entry = 0.0
        pos.posted_margin = 0.0
        pos.opened_at = None
        self._last_event_ts = ts
        return record

    def write_off(self, symbol: str, ts: datetime) -> float:
        """Write a held position off at a zero price (its symbol stopped trading).

        Spot: qty goes to 0, realized P&L falls by the cost basis (qty * avg_entry), cash is
        untouched, equity falls by qty * last mark; returns that value lost. Perp: the position
        closes losing exactly its posted margin (like a liquidation); returns the margin lost.
        PortfolioError when the position is flat.
        """
        ts = ensure_utc(ts, "write_off ts")
        pos = self._pos.get(symbol)
        if pos is None:
            raise PortfolioError(f"write_off: unknown symbol {symbol!r}")
        if pos.qty == 0.0:
            raise PortfolioError(f"write_off: {symbol} has no open position")
        if self._last_event_ts is not None and ts < self._last_event_ts:
            raise PortfolioError(
                f"write_off ts {ts.isoformat()} before last event {self._last_event_ts.isoformat()}"
            )
        if self._perp:
            lost = pnl = pos.posted_margin
            self._cash -= lost
        else:
            lost = pos.qty * self._marks[symbol]
            pnl = pos.qty * pos.avg_entry
        self._realized -= pnl
        pos.realized_pnl -= pnl
        pos.qty = 0.0
        pos.avg_entry = 0.0
        pos.posted_margin = 0.0
        pos.opened_at = None
        self._last_event_ts = ts
        return lost

    def mark(self, ts: datetime, prices: Mapping[str, float]) -> None:
        """Mark to market; symbols missing from prices keep their previous mark."""
        ts = ensure_utc(ts, "mark ts")
        if self._last_event_ts is not None and ts < self._last_event_ts:
            raise PortfolioError(
                f"mark ts {ts.isoformat()} before last event {self._last_event_ts.isoformat()}"
            )
        for sym, price in prices.items():
            if sym not in self._pos:
                raise PortfolioError(f"mark: unknown symbol {sym!r}")
            if not math.isfinite(price) or price <= 0:
                raise PortfolioError(f"mark: bad price for {sym}: {price!r}")
        self._marks.update({sym: float(price) for sym, price in prices.items()})
        self._ts = ts
        self._last_event_ts = ts

    def snapshot(self) -> EquitySnapshot:
        """Equity snapshot at the last mark; raises PortfolioError before the first mark."""
        if self._ts is None:
            raise PortfolioError("snapshot requires a prior mark")
        values = [self._pos[s].qty * self._marks[s] for s in self._order if self._pos[s].qty != 0.0]
        return EquitySnapshot(
            ts=self._ts,
            equity=self.equity,
            cash=self._cash,
            gross_exposure=sum(abs(v) for v in values),
            net_exposure=sum(values),
            realized_pnl=self._realized,
            fees_paid=self._fees_paid,
            slippage_paid=self._slippage_paid,
            funding_paid=self._funding_paid,
            tax_paid=self._tax_paid,
            withheld_held=self._withheld_held,
            tax_payable=self._tax_payable,
        )

    def view(self) -> PortfolioView:
        """Read-only live proxy without mutators."""
        return _PortfolioViewProxy(self)


class _PortfolioViewProxy:
    """Read-only live window onto a Portfolio; exposes exactly the PortfolioView members."""

    __slots__ = ("_p",)  # private reference to the live Portfolio; strategies must not use it

    def __init__(self, portfolio: Portfolio) -> None:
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

    def position(self, symbol: str) -> PositionView:
        return self._p.position(symbol)

    def positions(self) -> Mapping[str, PositionView]:
        return self._p.positions()
