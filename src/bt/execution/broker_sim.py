"""Simulated broker: fills queued orders against the next bar, pessimistically."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Protocol, runtime_checkable

from bt.core.clock import ensure_utc
from bt.core.errors import ExecutionError
from bt.core.events import CancelReason, EventLog, LogRecord, OrderRecord, RejectReason
from bt.core.margin import split_close
from bt.core.rounding import close_tolerance
from bt.core.tax import LotBook, TaxEvent, TaxModel
from bt.core.types import (
    Bar,
    Book,
    Fill,
    Instrument,
    InstrumentKind,
    Order,
    OrderAck,
    OrderStatus,
    OrderType,
    PortfolioView,
    Side,
    Step,
)
from bt.costs.charges import ChargeLedger, FillContext
from bt.execution.fees import FeeModel
from bt.execution.rules import CASH_ABS_TOL
from bt.execution.slippage import SlippageModel


@runtime_checkable
class _BookedView(Protocol):
    """A PortfolioView of a mixed run: it reports each book's available cash separately."""

    def book_cash(self, book: Book) -> float: ...


@dataclass(slots=True)
class _Open:
    order: Order
    age: int = 0


@dataclass(frozen=True, slots=True)
class _Exec:
    price: float
    base: float
    is_maker: bool


@dataclass(slots=True)
class _Wallet:
    """The perp cash the account will really have once this walk's fills and their tax are
    applied: the same capping and payable rules as Portfolio.apply_tax."""

    cash: float
    payable: float

    def _settle(self) -> None:
        pay = min(self.payable, max(self.cash, 0.0))
        self.cash -= pay
        self.payable -= pay

    def apply(self, delta: float, events: Sequence[TaxEvent]) -> None:
        """One fill: its cash change, then its tax events."""
        self.cash += delta
        self._settle()
        for e in events:
            debit = min(e.tax, max(self.cash, 0.0)) if e.tax > 0 else e.tax
            if e.kind in ("disposal", "funding", "business_accrual"):
                self.payable += e.tax - debit
            self.cash -= debit  # withholding that does not fit is dropped, not owed
            self._settle()


@dataclass(slots=True)
class _Run:
    """Running budgets of one walk: available cash per book and per-symbol position state."""

    cash: dict[Book, float]
    held: dict[str, float]
    posted: dict[str, float]
    avg: dict[str, float]
    sold: dict[str, float] = field(default_factory=dict[str, float])  # qty sold/closed this walk
    start: dict[str, float] = field(default_factory=dict[str, float])  # start-of-step perp qty
    wallet: float = 0.0  # start-of-step available perp cash
    closed: bool = False  # a perp fill of this walk has closed something
    delta: float = 0.0  # cash change (before tax) of the perp fill being settled
    pending: list[tuple[Fill, float]] = field(default_factory=list[tuple[Fill, float]])
    shadow: tuple[TaxModel, _Wallet] | None = None


def _book(inst: Instrument) -> Book:
    return "perp" if inst.kind == InstrumentKind.PERP else "spot"


def _stops_first(orders: list[Order]) -> list[Order]:
    """Move each (symbol, side)'s STOP orders in front of that pair's first LIMIT order.

    Stops keep their relative order, and every other order keeps its relative order."""
    stops: dict[tuple[str, Side], list[Order]] = {}
    for o in orders:
        if o.type == OrderType.STOP:
            stops.setdefault((o.symbol, o.side), []).append(o)
    out: list[Order] = []
    placed: set[int] = set()
    for o in orders:
        key = (o.symbol, o.side)
        if o.type == OrderType.LIMIT:
            for st in stops.get(key, ()):
                if id(st) not in placed:
                    placed.add(id(st))
                    out.append(st)
        if id(o) not in placed:
            placed.add(id(o))
            out.append(o)
    return out


class BrokerSim:
    """Queues orders decided on bar t and fills them against bar t+1.

    Invariants: open orders keep submission order; an order id is accepted at most once
    ever; process() timestamps strictly increase; each order gets exactly ttl_bars
    fill chances; within a step orders that close a position are walked first, then
    sells, then buys, and fills are checked against running cash, holdings and margin
    budgets; no partial fills; deterministic. Cash is budgeted per book: a spot SELL's proceeds
    fund only spot BUYs and a perp close frees only perp margin (a run with one kind has one
    book; a mixed run needs a portfolio view with `book_cash`). With a tax model, a spot SELL
    credits running cash net of tax.sale_withholding (so a same-step buy cannot spend withheld
    tax); on a perp the same holds for the closing part of a fill against start-of-step lots
    (never its opening part), capped at the free cash, and withholding never rejects a fill;
    with an exact PerDisposalTax or YearlyNetTax a perp open is also rejected when the tax the
    walk's earlier fills will really be debited (worked out on a copy of the model) leaves too
    little for it; `tax` and `lots` are both given or both absent.
    A `charges` ledger is spot only (any perp instrument is refused). With it, the ledger prices
    every fill instead of `fees` (Fill.fee, Fill.charges), dated
    `trading_day(ts)` (default: the UTC date), and a fill that would leave cash below zero
    after notional, fee, charges and withholding is rejected, sells included. The ledger is
    committed only for accepted fills. `trading_day` needs `charges`.
    Fills are returned, not recorded: the engine records them (the log gets order records).
    """

    def __init__(
        self,
        instruments: Sequence[Instrument],
        fees: FeeModel,
        slippage: SlippageModel,
        portfolio: PortfolioView,
        log: EventLog,
        ttl_bars: int = 3,
        *,
        tax: TaxModel | None = None,
        lots: LotBook | None = None,
        charges: ChargeLedger | None = None,
        trading_day: Callable[[datetime], date] | None = None,
    ) -> None:
        if (tax is None) != (lots is None):
            raise ExecutionError("BrokerSim: tax and lots must be given together")
        if not instruments:
            raise ExecutionError("BrokerSim: instruments must be non-empty")
        self._inst: dict[str, Instrument] = {}
        for inst in instruments:
            if inst.symbol in self._inst:
                raise ExecutionError(f"BrokerSim: duplicate instrument {inst.symbol}")
            self._inst[inst.symbol] = inst
        kinds = {i.kind for i in instruments}
        if len(kinds) > 1 and not isinstance(portfolio, _BookedView):
            raise ExecutionError("BrokerSim: spot and perp instruments need a view with book_cash")
        if charges is not None and InstrumentKind.PERP in kinds:
            raise ExecutionError("BrokerSim: charges are spot only")
        if charges is None and trading_day is not None:
            raise ExecutionError("BrokerSim: trading_day needs charges")
        if isinstance(ttl_bars, bool) or not isinstance(ttl_bars, int) or ttl_bars < 1:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ExecutionError(f"BrokerSim: ttl_bars must be an int >= 1, got {ttl_bars!r}")
        self._fees = fees
        self._slippage = slippage
        self._portfolio = portfolio
        self._log = log
        self._ttl = ttl_bars
        self._tax = tax
        self._lots = lots
        self._charges = charges
        self._trading_day = trading_day
        self._open: list[_Open] = []
        self._seen: set[str] = set()
        self._last_ts: datetime | None = None
        self._last_bar: dict[str, Bar] = {}

    # -- public API ---------------------------------------------------------------

    def submit(self, orders: Sequence[Order]) -> list[OrderAck]:
        ts = self._last_ts
        if ts is None:
            raise ExecutionError("submit before first process")
        acks: list[OrderAck] = []
        for order in orders:
            if order.symbol not in self._inst:
                ack = OrderAck(order.id, OrderStatus.REJECTED, "unknown_symbol")
            elif order.id in self._seen:
                ack = OrderAck(order.id, OrderStatus.REJECTED, "duplicate_id")
            else:
                ack = OrderAck(order.id, OrderStatus.NEW)
                self._open.append(_Open(order))
            self._seen.add(order.id)
            self._log.record_order(OrderRecord(ts, order, ack.status, ack.reason))
            acks.append(ack)
        return acks

    def process(self, step: Step) -> list[Fill]:
        if self._last_ts is not None and step.ts <= self._last_ts:
            raise ExecutionError(f"process: step {step.ts} is not after {self._last_ts}")
        self._last_ts = step.ts
        for sym, bar in step.bars.items():
            self._last_bar[sym] = bar
        if not self._open:  # nothing can fill or expire
            return []
        run = self._start_run()
        fills: list[Fill] = []
        done: set[int] = set()
        for entry in self._walk_order(run):
            bar = step.bars.get(entry.order.symbol)
            if bar is None:
                entry.age += 1
                continue
            ex = self._try_fill(entry.order, bar)
            if ex is None:
                entry.age += 1
                continue
            done.add(id(entry))
            fill = self._settle(entry.order, ex, step.ts, run)
            if fill is not None:
                fills.append(fill)
        self._open = [e for e in self._open if id(e) not in done]
        expired = [e for e in self._open if e.age >= self._ttl]
        for e in expired:
            self._log.record_order(
                OrderRecord(step.ts, e.order, OrderStatus.CANCELED, "ttl_expired")
            )
        self._open = [e for e in self._open if e.age < self._ttl]
        return fills

    def cancel(self, order_id: str) -> OrderAck:
        for i, e in enumerate(self._open):
            if e.order.id == order_id:
                del self._open[i]
                return self._cancelled(e.order, "user")
        raise ExecutionError(f"cancel: order {order_id!r} is not open")

    def open_orders(self) -> list[Order]:
        return [e.order for e in self._open]

    def cancel_all(self, reason: CancelReason) -> list[OrderAck]:
        entries, self._open = self._open, []
        return [self._cancelled(e.order, reason) for e in entries]

    def settle_at_close(self, ts: datetime, orders: Sequence[Order]) -> list[Fill]:
        ts = ensure_utc(ts, "settle_at_close.ts")
        if self._last_ts is None or ts != self._last_ts:
            raise ExecutionError(f"settle_at_close: ts {ts} != last processed ts {self._last_ts}")
        ids: set[str] = set()
        for o in orders:
            if o.type != OrderType.MARKET:
                raise ExecutionError(f"settle_at_close: order {o.id} is not a market order")
            if o.symbol not in self._inst:
                raise ExecutionError(f"settle_at_close: unknown symbol {o.symbol}")
            if o.id in self._seen or o.id in ids:
                raise ExecutionError(f"settle_at_close: duplicate order id {o.id}")
            if o.symbol not in self._last_bar:
                raise ExecutionError(f"settle_at_close: no bar seen for {o.symbol}")
            ids.add(o.id)
        self._seen |= ids
        for o in orders:
            self._log.record_order(OrderRecord(ts, o, OrderStatus.NEW))
        run = self._start_run()
        fills: list[Fill] = []
        for o in self._sorted(list(orders), run):
            bar = self._last_bar[o.symbol]
            s = self._slip(o, bar)
            base = bar.close
            price = base * (1 + s) if o.side == Side.BUY else base * (1 - s)
            fill = self._settle(o, _Exec(price, base, False), ts, run)
            if fill is not None:
                fills.append(fill)
            elif self._charges is not None:  # the position stays open
                self._log.record_message(
                    LogRecord(ts, "close_at_end_rejected", (("symbol", o.symbol),))
                )
        return fills

    def cancel_symbol(self, symbol: str, ts: datetime, reason: CancelReason) -> list[OrderAck]:
        """Cancel the symbol's open orders at ts, in submission order."""
        ts = ensure_utc(ts, "cancel_symbol.ts")
        if symbol not in self._inst:
            raise ExecutionError(f"cancel_symbol: unknown symbol {symbol!r}")
        if self._last_ts is not None and ts < self._last_ts:
            raise ExecutionError(f"cancel_symbol: ts {ts} is before last processed {self._last_ts}")
        gone = [e for e in self._open if e.order.symbol == symbol]
        self._open = [e for e in self._open if e.order.symbol != symbol]
        acks: list[OrderAck] = []
        for e in gone:
            self._log.record_order(OrderRecord(ts, e.order, OrderStatus.CANCELED, reason))
            acks.append(OrderAck(e.order.id, OrderStatus.CANCELED, reason))
        return acks

    # -- internals ----------------------------------------------------------------

    def _start_run(self) -> _Run:
        views = {s: self._portfolio.position(s) for s in self._inst}
        cash = self._book_cash()
        return _Run(
            cash,
            {s: v.qty for s, v in views.items()},
            {s: v.posted_margin for s, v in views.items()},
            {s: v.avg_entry for s, v in views.items()},
            start={s: v.qty for s, v in views.items()},
            wallet=cash.get("perp", 0.0),
        )

    def _book_cash(self) -> dict[Book, float]:
        """Available cash of each book the instruments live in."""
        port = self._portfolio
        if isinstance(port, _BookedView):
            books: set[Book] = {_book(i) for i in self._inst.values()}
            return {b: port.book_cash(b) for b in sorted(books)}
        return {_book(next(iter(self._inst.values()))): port.available_cash}

    def _closes(self, order: Order, run: _Run) -> bool:
        """True for a perp order that closes part of the start-of-step position (never on spot)."""
        if self._inst[order.symbol].kind != InstrumentKind.PERP:
            return False
        return split_close(run.held[order.symbol], order.side, order.qty)[0] > 0

    def _sorted(self, orders: list[Order], run: _Run) -> list[Order]:
        """Orders that close against the start-of-step position first, then sells, then buys.

        Inside each group, per (symbol, side), STOP orders go ahead of that pair's LIMIT orders,
        so a bar that reaches both a protective stop and a take-profit fills the stop."""
        closing = [o for o in orders if self._closes(o, run)]
        ids = {id(o) for o in closing}
        rest = [o for o in orders if id(o) not in ids]
        return (
            _stops_first(closing)
            + _stops_first([o for o in rest if o.side == Side.SELL])
            + _stops_first([o for o in rest if o.side == Side.BUY])
        )

    def _walk_order(self, run: _Run) -> list[_Open]:
        by_order = {id(e.order): e for e in self._open}
        return [by_order[id(o)] for o in self._sorted([e.order for e in self._open], run)]

    def _cancelled(self, order: Order, reason: CancelReason) -> OrderAck:
        assert self._last_ts is not None
        self._log.record_order(OrderRecord(self._last_ts, order, OrderStatus.CANCELED, reason))
        return OrderAck(order.id, OrderStatus.CANCELED, reason)

    def _slip(self, order: Order, bar: Bar) -> float:
        inst = self._inst[order.symbol]
        s = self._slippage.slippage_frac(inst, order.side, order.qty, bar)
        if not math.isfinite(s) or not 0 <= s < 1:
            raise ExecutionError(f"slippage for order {order.id} must be in [0, 1), got {s!r}")
        return s

    def _try_fill(self, order: Order, bar: Bar) -> _Exec | None:
        buy = order.side == Side.BUY
        if order.type == OrderType.MARKET:
            s = self._slip(order, bar)
            base = bar.open
            return _Exec(base * (1 + s) if buy else base * (1 - s), base, False)
        if order.type == OrderType.LIMIT:
            assert order.limit_price is not None
            lim = order.limit_price
            if buy and bar.low < lim:
                return _Exec(min(lim, bar.open), min(lim, bar.open), True)
            if not buy and bar.high > lim:
                return _Exec(max(lim, bar.open), max(lim, bar.open), True)
            return None
        assert order.stop_price is not None
        stop = order.stop_price
        if buy and bar.high >= stop:
            base = max(stop, bar.open)
        elif not buy and bar.low <= stop:
            base = min(stop, bar.open)
        else:
            return None
        s = self._slip(order, bar)
        return _Exec(base * (1 + s) if buy else base * (1 - s), base, False)

    def _settle(self, order: Order, ex: _Exec, ts: datetime, run: _Run) -> Fill | None:
        """Apply fill-time funds checks on the running budgets; log; return the fill."""
        inst = self._inst[order.symbol]
        qty = order.qty
        quote = None
        if self._charges is None:
            fee = self._fees.fee(inst, order.side, qty, ex.price, ex.is_maker)
            charges = 0.0
        else:
            day = ts.date() if self._trading_day is None else self._trading_day(ts)
            quote = self._charges.quote(
                FillContext(order.id, order.symbol, inst.kind, order.side, qty, ex.price, ts, day)
            )
            fee, charges = quote.fee, quote.charges
        if inst.kind == InstrumentKind.PERP:
            reason = self._settle_perp(order, inst, ex.price, fee, run)
        else:
            reason = self._settle_spot(order, inst, ex.price, fee, charges, run)
        if reason is not None:
            self._reject(order, ts, reason)
            return None
        if self._charges is not None and quote is not None:
            self._charges.commit(quote)
        self._log.record_order(OrderRecord(ts, order, OrderStatus.FILLED))
        fill = Fill(
            order.id,
            order.symbol,
            ts,
            order.side,
            qty,
            ex.price,
            fee,
            abs(ex.price - ex.base) * qty,
            ex.is_maker,
            charges,
        )
        if inst.kind == InstrumentKind.PERP and self._tax is not None:
            run.pending.append((fill, run.delta))
        return fill

    def _overdraws(self, run: _Run, delta: float) -> bool:
        """True when an open costing `delta` does not fit the cash left after real tax.

        Running cash knows only sale_withholding, not what on_fill will debit (a yearly_net
        accrual, gains on lots opened this step, tax still payable). Only an exact PerDisposalTax
        or YearlyNetTax is previewed: a plugin or subclass cannot be copied safely, so it keeps
        the running check alone."""
        # before a close there is no tax to preview; checking `closed` only saves the copy
        if self._tax is None or self._lots is None or not run.closed:
            return False
        if run.shadow is None:
            # looked up on the type, so an object forwarding attributes to a built-in has none
            fork: Callable[[TaxModel], TaxModel | None] | None
            fork = getattr(type(self._tax), "_fork", None)
            twin = None if fork is None else fork(self._tax)
            if twin is None:
                return False
            payable = float(getattr(self._portfolio, "_tax_payable", 0.0))
            run.shadow = (twin, _Wallet(run.wallet, payable))
        twin, wallet = run.shadow
        for fill, change in run.pending:
            wallet.apply(change, twin.on_fill(fill, self._lots, self._inst[fill.symbol]))
        run.pending.clear()
        return wallet.cash + delta < -CASH_ABS_TOL

    def _settle_spot(
        self,
        order: Order,
        inst: Instrument,
        price: float,
        fee: float,
        charges: float,
        run: _Run,
    ) -> RejectReason | None:
        qty = order.qty
        sym = order.symbol
        if order.side == Side.SELL:
            if qty > run.held[sym] + close_tolerance(run.held[sym], inst.qty_step):
                return "insufficient_holdings_at_fill"
            paid = fee + charges
            if self._charges is None:
                cash = run.cash["spot"] + (qty * price - paid)
            else:  # rounded as Portfolio.apply_fill rounds it (it takes any tax off event by event)
                cash = run.cash["spot"] + qty * price - paid
            skip = run.sold.get(sym, 0.0)
            if self._tax is not None and self._lots is not None:
                cash -= self._tax.sale_withholding(sym, qty, price, fee, self._lots, skip)
            if self._charges is not None and cash < -CASH_ABS_TOL:
                return "insufficient_cash_at_fill"
            run.held[sym] -= qty
            run.cash["spot"] = cash
            run.sold[sym] = skip + qty  # read only for withholding
        else:
            cost = qty * price + (fee + charges)
            cash = run.cash["spot"] - cost
            if self._charges is None:  # kept as it was: the two forms round differently
                short = cost > run.cash["spot"] + CASH_ABS_TOL
            else:  # as Portfolio.apply_fill checks it
                short = cash < -CASH_ABS_TOL
            if short:
                return "insufficient_cash_at_fill"
            run.cash["spot"] = cash
        return None

    def _settle_perp(
        self, order: Order, inst: Instrument, price: float, fee: float, run: _Run
    ) -> RejectReason | None:
        sym = order.symbol
        held = run.held[sym]
        closing, opening = split_close(held, order.side, order.qty)
        tol = close_tolerance(held, inst.qty_step)
        if closing > 0 and opening <= tol:
            opening = 0.0  # an oversell within tolerance is not a dust flip
        if order.reduce_only and opening > 0:
            return "reduce_only_increases"
        posted, avg, new_held = run.posted[sym], run.avg[sym], held
        sold = run.sold.get(sym, 0.0)
        withheld = 0.0
        avail = run.cash["perp"] - fee
        if closing > 0:
            sgn = 1.0 if held > 0 else -1.0
            avail += posted * (closing / abs(held)) + closing * sgn * (price - avg)
            # Withholding applies only to lots held at the start of the step (the tax model's
            # book); it never rejects a fill, it is taken from the running cash afterwards.
            if self._tax is not None and self._lots is not None and run.start[sym] * held > 0:
                skip = run.sold.get(sym, 0.0)
                part_fee = fee * closing / order.qty
                withheld = self._tax.sale_withholding(
                    sym, closing, price, part_fee, self._lots, skip
                )
                sold = skip + closing
            if abs(held) - closing <= tol:
                new_held, avg, posted = 0.0, 0.0, 0.0
            else:
                posted *= 1 - closing / abs(held)
                new_held = held - sgn * closing
        if opening > 0:
            delta = opening if order.side == Side.BUY else -opening
            avg = (abs(new_held) * avg + opening * price) / (abs(new_held) + opening)
            new_held += delta
            posted += opening * price / self._portfolio.margin_leverage
            avail -= opening * price / self._portfolio.margin_leverage
            if avail - withheld < -CASH_ABS_TOL:  # the closing half's tax is not spendable
                return "insufficient_margin_at_fill"
        delta = avail - run.cash["perp"]
        if opening > 0 and self._overdraws(run, delta):
            return "insufficient_margin_at_fill"
        run.delta, run.closed = delta, run.closed or closing > 0
        run.cash["perp"] = avail - min(withheld, max(avail, 0.0))  # capped at the cash there is
        run.sold[sym] = sold
        run.held[sym], run.posted[sym], run.avg[sym] = new_held, posted, avg
        return None

    def _reject(self, order: Order, ts: datetime, reason: RejectReason) -> None:
        self._log.record_order(OrderRecord(ts, order, OrderStatus.REJECTED, reason))
