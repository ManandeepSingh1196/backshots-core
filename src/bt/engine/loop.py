"""The engine loop: event order, order validation with reservations,
the max-drawdown kill switch and the close at end of data."""

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import Final, Literal, Protocol, cast, runtime_checkable

from bt.core.clock import ensure_utc
from bt.core.errors import BtError, ConfigError, EngineError, InvariantError, StrategyError
from bt.core.events import (
    DelistRecord,
    EquitySnapshot,
    EventLog,
    FundingRecord,
    LiquidationPass,
    LiquidationRecord,
    LogRecord,
    OrderRecord,
    SkippedOrder,
    TransferRecord,
)
from bt.core.margin import bankruptcy_price, close_credit, split_close
from bt.core.tax import DeferredTaxModel, LotBook, PerpTaxModel, TaxEvent, TaxModel
from bt.core.types import (
    Bar,
    Book,
    Fill,
    FundingEvent,
    Instrument,
    InstrumentKind,
    Order,
    OrderStatus,
    OrderType,
    PortfolioView,
    PositionView,
    Side,
)
from bt.costs.charges import (
    ChargeLine,
    ChargeModel,
    ChargeOrigin,
    ChargeSchedule,
    FillContext,
    Stage,
)
from bt.costs.tax import _label_tax_year  # pyright: ignore[reportPrivateUsage]
from bt.data.feed import DataFeed
from bt.engine.rebalance import FeeBound, weights_to_orders
from bt.execution.broker import BacktestBroker
from bt.execution.broker_sim import BrokerSim
from bt.execution.rules import CASH_ABS_TOL, validate_order
from bt.portfolio.mixed import MixedPortfolio
from bt.portfolio.portfolio import Portfolio
from bt.strategy.base import NoAction, Orders, Strategy, TargetWeights, Transfer
from bt.strategy.context import Context, SignalSource, StepContext

_KILL_REL_TOL: Final = 1e-9
_RESERVED_PREFIX: Final = "bt-"
_REBALANCE_PREFIX: Final = "bt-rb-"

_Withholding = Callable[[str, float, float, float], float]
_FeeRate = Callable[[Instrument, Side, float], float]  # (inst, side, notional) -> fee / notional
type _Account = Portfolio | MixedPortfolio


@dataclass(frozen=True, slots=True)
class EngineConfig:
    """Engine switches.

    Invariants: max_drawdown_kill is None or in (0, 1]; rebalance_band >= 0;
    global_max_leverage >= 1; buy_buffer is in [0, 1); every number is finite; delisted_mark is
    "zero" (a held position of a delisted symbol is written off) or "last" (it is sold at its
    last close, no fee, no slippage).
    """

    close_at_end: bool = True
    max_drawdown_kill: float | None = None
    rebalance_band: float = 0.02
    global_max_leverage: float = 2.0
    buy_buffer: float = 0.0055
    delisted_mark: Literal["zero", "last"] = "zero"
    same_step_proceeds: bool = False

    def __post_init__(self) -> None:
        if self.delisted_mark not in ("zero", "last"):
            raise EngineError(f"delisted_mark must be 'zero' or 'last', got {self.delisted_mark!r}")
        k = self.max_drawdown_kill
        if k is not None and (isinstance(k, bool) or not (math.isfinite(k) and 0 < k <= 1)):
            raise EngineError(f"max_drawdown_kill must be None or in (0, 1], got {k!r}")
        if not math.isfinite(self.rebalance_band) or self.rebalance_band < 0:
            raise EngineError(
                f"rebalance_band must be finite and >= 0, got {self.rebalance_band!r}"
            )
        if not math.isfinite(self.global_max_leverage) or self.global_max_leverage < 1:
            raise EngineError(
                f"global_max_leverage must be finite and >= 1, got {self.global_max_leverage!r}"
            )
        b = self.buy_buffer
        if (
            isinstance(b, bool)
            or not isinstance(b, int | float)  # pyright: ignore[reportUnnecessaryIsInstance]
            or not (math.isfinite(b) and 0 <= b < 1)
        ):
            raise EngineError(f"buy_buffer must be finite and in [0, 1), got {b!r}")


@dataclass(frozen=True, slots=True)
class ChargeRecord:
    """One charge line as it hit cash: `ts` is when (a fill-stage line: the fill's ts), `day` the
    trading day it belongs to. Invariants: `ts` is UTC-aware and `amount` is finite (negative is a
    credit)."""

    ts: datetime
    day: date
    stage: Stage
    name: str
    origin: ChargeOrigin
    symbol: str
    order_id: str | None
    amount: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "ts", ensure_utc(self.ts, "ChargeRecord.ts"))
        if not math.isfinite(self.amount):
            raise InvariantError(
                f"ChargeRecord {self.name}: amount must be finite, got {self.amount!r}"
            )


@dataclass(frozen=True, slots=True)
class BookBalances:
    """End-of-run balances of a mixed run: spot cash, perp wallet and margin posted on perps."""

    spot_cash: float
    perp_wallet: float
    perp_margin: float


@dataclass(frozen=True, slots=True)
class EngineResult:
    """Everything a run produced, in memory.

    Invariants: `equity` has exactly one snapshot per step (the last one after the
    close-out); all sequences are in event order; final_positions are non-flat and sorted by
    symbol; liquidated is True exactly when `liquidations` is non-empty; `funding` and
    `liquidations` are in event order and empty on spot; perp is True when the instruments
    are perps; `delistings` holds one record per symbol that stopped trading while held;
    `deferred_tax` (>= 0, USDT) is the tax due if every open position were closed at its last
    close, and is 0.0 when `close_at_end` is true or there is no tax model. In a mixed run
    (`books_end` is not None) `perp` means "has a perp book", `transfers` holds every transfer
    the strategy asked for in event order, `perp_symbols` names the symbols of the perp book,
    and `books_end` is the cash of each book after the close-out. `charges` holds every charge
    line of a `charges` run in the order it was posted (empty otherwise).
    """

    equity: tuple[EquitySnapshot, ...]
    fills: tuple[Fill, ...]
    orders: tuple[OrderRecord, ...]
    skipped: tuple[SkippedOrder, ...]
    messages: tuple[LogRecord, ...]
    final_positions: tuple[PositionView, ...]
    killed_at: datetime | None
    liquidated: bool
    funding: tuple[FundingRecord, ...] = ()
    liquidations: tuple[LiquidationRecord, ...] = ()
    perp: bool = False
    taxes: tuple[TaxEvent, ...] = ()
    delistings: tuple[DelistRecord, ...] = ()
    deferred_tax: float = 0.0
    transfers: tuple[TransferRecord, ...] = ()
    perp_symbols: tuple[str, ...] = ()
    books_end: BookBalances | None = None
    charges: tuple[ChargeRecord, ...] = ()


@runtime_checkable
class _HasLastBar(Protocol):
    """A feed that knows where each symbol's data ends (ParquetFeed); others never delist."""

    def last_bar_ts(self, symbol: str) -> datetime: ...


@dataclass(slots=True)
class _PerpRun:
    """Running perp position of one symbol while pending orders are walked."""

    qty: float
    avg_entry: float
    posted: float


def _advance(run: _PerpRun, side: Side, qty: float, price: float, lev: float) -> None:
    """Apply an order to the running position (closing part first, then opening)."""
    closing, opening = split_close(run.qty, side, qty)
    sign = 1.0 if side == Side.BUY else -1.0
    if closing > 0:
        if closing >= abs(run.qty):
            run.qty, run.posted, run.avg_entry = 0.0, 0.0, 0.0
        else:
            run.posted *= 1 - closing / abs(run.qty)
            run.qty += sign * closing
    if opening > 0:
        run.avg_entry = (abs(run.qty) * run.avg_entry + opening * price) / (abs(run.qty) + opening)
        run.posted += opening * price / lev
        run.qty += sign * opening


def _venue_rate(inst: Instrument) -> float:
    return max(inst.maker_fee, inst.taker_fee, 0.0)


def _spot_credit(
    inst: Instrument,
    qty: float,
    ref: float,
    buffer: float,
    withholding: _Withholding | None,
    skip_qty: float,
    fee_rate: _FeeRate | None = None,
) -> float:
    """Haircut net proceeds of a market sell: qty * ref * (1 - max fee) * (1 - buffer) minus the
    sale's withholding (FIFO-consistent after `skip_qty` already credited). A charges run's fee
    rate is the charge bound on this sale's notional."""
    if fee_rate is None:
        net = qty * ref * (1 - _venue_rate(inst)) * (1 - buffer)
    else:  # the buffer worsens the price; a fixed charge is not discounted by it
        net = qty * ref * (1 - buffer) - fee_rate(inst, Side.SELL, qty * ref) * qty * ref
    if withholding is not None:
        net -= withholding(inst.symbol, qty, ref, skip_qty)
    return net


class _ReservingView:
    """PortfolioView that holds back cash and holdings already promised to pending orders.

    Invariants: available_cash == base.available_cash - reserved cash + credited sale proceeds
    (credits are of the engine's rebalance sells on the target-weights path, and of MARKET sells
    on the Orders path when same_step_proceeds is on; with a tax model a credit is net of the
    sale's withholding, FIFO-consistent across the credited sells of a symbol; on perps the
    withholding covers the closing quantity only);
    position(sym).qty == base qty - reserved sells (never below zero); everything else
    delegates to the base view.
    On perps, position(sym).qty is signed, held + pending buys - pending sells, keeps the
    base posted_margin, and reserve/credit_sale follow the perp margin rules.
    In a mixed run (`books` given) every rule is chosen by the order's own symbol, the reserved
    cash is kept per book, and `for_symbol(sym)` is the view of sym's book: its own cash less its
    own reservations (the combined `available_cash` is never defined there).
    """

    def __init__(
        self,
        base: PortfolioView,
        instruments: Mapping[str, Instrument],
        last_close: Mapping[str, float],
        withholding: _Withholding | None = None,
        books: Mapping[Book, PortfolioView] | None = None,
        fee_rate: _FeeRate | None = None,
    ) -> None:
        self._base = base
        self._withholding = withholding
        self._fee_rate = fee_rate
        self._credited: dict[str, float] = {}
        self._inst = instruments
        self._last_close = last_close
        self._books = books
        self._cash_by: dict[Book, float] = {"spot": 0.0, "perp": 0.0}
        self._sells: dict[str, float] = {}
        self._perp = all(i.kind == InstrumentKind.PERP for i in instruments.values())
        self._runs: dict[str, _PerpRun] = {}
        # order id -> (closing qty, held, avg_entry, posted) of the running position before it
        self._closes: dict[str, tuple[float, float, float, float]] = {}

    @property
    def perp(self) -> bool:
        """True in a pure perp run (every instrument is a perp)."""
        return self._perp

    def _rate(self, inst: Instrument, side: Side, notional: float) -> float:
        """Fee as a fraction of an order's notional: the venue's worst rate, or the charge
        schedule's bound on this notional."""
        if self._fee_rate is None:
            return _venue_rate(inst)
        return self._fee_rate(inst, side, notional)

    def _is_perp(self, symbol: str) -> bool:
        inst = self._inst.get(symbol)
        return inst is not None and inst.kind == InstrumentKind.PERP

    def for_symbol(self, symbol: str) -> PortfolioView:
        """The view validation sees for `symbol`: this one, or its book's view in a mixed run."""
        if self._books is None:
            return self
        return _BookView(self, "perp" if self._is_perp(symbol) else "spot")

    def book_available(self, book: Book) -> float:
        """Available cash of one book of a mixed run, less what pending orders reserve there."""
        if self._books is None:
            raise EngineError("book_available: not a mixed run")
        return self._books[book].available_cash - self._cash_by[book]

    def book_base(self, book: Book) -> PortfolioView:
        if self._books is None:
            raise EngineError("book_base: not a mixed run")
        return self._books[book]

    def _price(self, order: Order) -> float:
        if order.type == OrderType.LIMIT:
            if order.limit_price is None:
                raise EngineError(f"limit order {order.id} has no limit_price")
            return order.limit_price
        if order.type == OrderType.STOP:
            if order.stop_price is None:
                raise EngineError(f"stop order {order.id} has no stop_price")
            return order.stop_price
        return self._last_close[order.symbol]

    def _run(self, symbol: str) -> _PerpRun:
        run = self._runs.get(symbol)
        if run is None:
            pv = self._base.position(symbol)
            run = _PerpRun(pv.qty, pv.avg_entry, pv.posted_margin)
            self._runs[symbol] = run
        return run

    def reserve(self, order: Order) -> None:
        if self._is_perp(order.symbol):
            self._reserve_perp(order)
            return
        if order.side == Side.SELL:
            self._sells[order.symbol] = self._sells.get(order.symbol, 0.0) + order.qty
            return
        inst = self._inst[order.symbol]
        p = self._price(order)
        rate = self._rate(inst, Side.BUY, order.qty * p)
        self._cash_by["spot"] += order.qty * p * (1 + rate)

    def _reserve_perp(self, order: Order) -> None:
        inst = self._inst[order.symbol]
        p = self._price(order)
        rate = self._rate(inst, order.side, order.qty * p)
        run = self._run(order.symbol)
        closing, opening = split_close(run.qty, order.side, order.qty)
        self._closes[order.id] = (closing, run.qty, run.avg_entry, run.posted)
        lev = self._base.margin_leverage
        self._cash_by["perp"] += opening * p / lev + order.qty * p * rate
        _advance(run, order.side, order.qty, p, lev)

    def credit_sale(self, order: Order, buffer: float) -> None:
        """Count the haircut proceeds of a pending market sell as cash (rebalance rotations).

        On perps: the close_credit of the order's closing part against the running position.
        """
        inst = self._inst[order.symbol]
        if self._is_perp(order.symbol):
            snap = self._closes.get(order.id)
            if snap is None:
                raise EngineError(f"credit_sale: order {order.id} was never reserved")
            closing, held, avg_entry, posted = snap
            if closing <= 0:
                return
            ref = self._last_close[order.symbol]
            rate = self._rate(inst, order.side, closing * ref)
            if self._fee_rate is not None:
                # close_credit takes fee = closing * p * rate at the buffered price p; the charge
                # bound is on the unbuffered notional, not discounted by the buffer
                sgn = 1.0 if held > 0 else -1.0
                rate /= 1 - sgn * buffer
            net = close_credit(held, avg_entry, posted, closing, ref, rate, buffer)
            base_qty = self._base.position(order.symbol).qty
            if self._withholding is not None and base_qty * held > 0:  # held lots only
                skip = self._credited.get(order.symbol, 0.0)
                w = self._withholding(order.symbol, closing, ref, skip)
                net -= min(w, max(net, 0.0))  # capped at the credit, like the broker
                self._credited[order.symbol] = skip + closing
            self._cash_by["perp"] -= net
            return
        skip = self._credited.get(order.symbol, 0.0)
        ref = self._last_close[order.symbol]
        self._cash_by["spot"] -= _spot_credit(
            inst, order.qty, ref, buffer, self._withholding, skip, self._fee_rate
        )
        self._credited[order.symbol] = skip + order.qty

    def credited(self, symbol: str) -> float:
        """Quantity of `symbol` already credited (the FIFO skip for the next credited sell)."""
        return self._credited.get(symbol, 0.0)

    @property
    def ts(self) -> datetime | None:
        return self._base.ts

    @property
    def cash(self) -> float:
        return self._base.cash

    @property
    def available_cash(self) -> float:
        return self._base.available_cash - sum(self._cash_by.values())

    @property
    def equity(self) -> float:
        return self._base.equity

    @property
    def margin_leverage(self) -> float:
        return self._base.margin_leverage

    def position(self, symbol: str) -> PositionView:
        pv = self._base.position(symbol)
        if self._is_perp(symbol):
            run = self._runs.get(symbol)
            if run is None or run.qty == pv.qty:
                return pv
            mark = self._last_close[symbol]
            return PositionView(
                symbol,
                run.qty,
                pv.avg_entry,
                run.qty * mark,
                run.qty * (mark - pv.avg_entry) if pv.qty != 0.0 else 0.0,
                pv.posted_margin,
                pv.opened_at,
            )
        reserved = self._sells.get(symbol, 0.0)
        if reserved == 0.0 or pv.qty == 0.0:
            return pv
        qty = max(pv.qty - reserved, 0.0)
        mark = self._last_close[symbol]
        return PositionView(
            symbol,
            qty,
            pv.avg_entry,
            qty * mark,
            qty * (mark - pv.avg_entry),
            pv.posted_margin,
            pv.opened_at,
        )

    def positions(self) -> Mapping[str, PositionView]:
        return self._base.positions()


class _BookView:
    """PortfolioView of one book of a mixed run, seen through a _ReservingView.

    Invariants: available_cash is the book's own available cash less the reservations made in
    that book; equity, cash and margin_leverage are the book's; positions are the combined ones.
    """

    __slots__ = ("_book", "_rv")

    def __init__(self, rv: _ReservingView, book: Book) -> None:
        self._rv = rv
        self._book: Book = book

    @property
    def ts(self) -> datetime | None:
        return self._rv.ts

    @property
    def cash(self) -> float:
        return self._rv.book_base(self._book).cash

    @property
    def available_cash(self) -> float:
        return self._rv.book_available(self._book)

    @property
    def equity(self) -> float:
        return self._rv.book_base(self._book).equity

    @property
    def margin_leverage(self) -> float:
        return self._rv.book_base(self._book).margin_leverage

    def position(self, symbol: str) -> PositionView:
        return self._rv.position(symbol)

    def positions(self) -> Mapping[str, PositionView]:
        return self._rv.positions()


def _new_view(
    portfolio: _Account,
    inst_by_sym: Mapping[str, Instrument],
    last_close: Mapping[str, float],
    withholding: _Withholding | None = None,
    fee_rate: _FeeRate | None = None,
) -> _ReservingView:
    """A fresh reserving view of the account (per-book views for a mixed run)."""
    if isinstance(portfolio, MixedPortfolio):
        books: dict[Book, PortfolioView] = {
            "spot": portfolio.view_for("spot"),
            "perp": portfolio.view_for("perp"),
        }
        return _ReservingView(
            portfolio.view(), inst_by_sym, last_close, withholding, books, fee_rate
        )
    return _ReservingView(portfolio.view(), inst_by_sym, last_close, withholding, fee_rate=fee_rate)


def _guard[**P, T](
    what: str, ts: datetime | None, fn: Callable[P, T], *args: P.args, **kwargs: P.kwargs
) -> T:
    """Run strategy code; BtErrors pass through, anything else becomes a StrategyError."""
    try:
        return fn(*args, **kwargs)
    except BtError:
        raise
    except Exception as exc:
        where = "" if ts is None else f" at {ts.isoformat()}"
        raise StrategyError(f"{what} raised {type(exc).__name__}: {exc}{where}") from exc


@dataclass(frozen=True, slots=True)
class _Taxing:
    """A run's tax model, lot book and instruments."""

    model: TaxModel
    lots: LotBook
    insts: Mapping[str, Instrument]
    # perp withholding not withheld for lack of cash, per (tax year, symbol); never released
    shortfall: dict[tuple[int | None, str], float] = field(
        default_factory=dict[tuple[int | None, str], float]
    )

    def perp_model(self) -> PerpTaxModel:
        if not isinstance(self.model, PerpTaxModel):
            raise EngineError("a perp run needs a tax model with on_liquidation")
        return self.model

    def withholding(self, symbol: str, qty: float, price: float, skip_qty: float) -> float:
        fee = qty * price * self.insts[symbol].taker_fee
        return self.model.sale_withholding(symbol, qty, price, fee, self.lots, skip_qty)


def _perp_cash(portfolio: _Account) -> float:
    """Available cash of the perp book (the whole account in a pure perp run)."""
    if isinstance(portfolio, MixedPortfolio):
        return portfolio.book_cash("perp")
    return portfolio.available_cash


def _fit(event: TaxEvent, taxing: _Taxing, portfolio: _Account, log: EventLog) -> TaxEvent | None:
    """Perp withholding is capped at the wallet cash there is (so it can never make cash negative);
    the shortfall is logged and later subtracted from that (fy, symbol)'s release. Everything
    else passes through."""
    inst = taxing.insts.get(event.symbol)  # e.g. a model-level symbol like "PERP"
    perp = inst is not None and inst.kind == InstrumentKind.PERP
    key = (event.tax_year, event.symbol)
    if event.kind == "withheld" and perp:
        paid = min(event.tax, max(_perp_cash(portfolio), 0.0))
        if paid < event.tax:
            taxing.shortfall[key] = taxing.shortfall.get(key, 0.0) + event.tax - paid
            fields = (("due", event.tax), ("symbol", event.symbol), ("withheld", paid))
            log.record_message(LogRecord(event.ts, "withholding_shortfall", fields))
            return replace(event, tax=paid)
    elif event.kind == "withholding_released" and perp:
        missed = min(taxing.shortfall.get(key, 0.0), -event.tax)
        if missed > 0.0:
            taxing.shortfall[key] -= missed
            if -event.tax - missed <= 0.0:
                return None
            return replace(
                event, taxable_amount=event.taxable_amount - missed, tax=event.tax + missed
            )
    return event


def _apply_tax(
    events: Sequence[TaxEvent], portfolio: _Account, log: EventLog, taxing: _Taxing
) -> None:
    for raw in events:
        event = _fit(raw, taxing, portfolio, log)
        if event is None:
            continue
        event = _label_tax_year(taxing.model, event)  # after _fit, which matches on raw labels
        before = portfolio.tax_payable
        portfolio.apply_tax(event)
        log.record_tax(event)
        if before <= 0.0 < portfolio.tax_payable:
            fields = (("amount", portfolio.tax_payable), ("symbol", event.symbol))
            log.record_message(LogRecord(event.ts, "tax_payable", fields))


def _tax_funding(
    rec: FundingRecord, taxing: _Taxing | None, portfolio: _Account, log: EventLog
) -> None:
    if taxing is not None:
        _apply_tax(taxing.model.on_funding(rec.symbol, rec.ts, rec.amount), portfolio, log, taxing)


def _apply(
    fills: Sequence[Fill], portfolio: _Account, log: EventLog, taxing: _Taxing | None = None
) -> None:
    for fill in fills:
        portfolio.apply_fill(fill)
        log.record_fill(fill)
        if taxing is not None:
            events = taxing.model.on_fill(fill, taxing.lots, taxing.insts[fill.symbol])
            _apply_tax(events, portfolio, log, taxing)


_OVERDRAFT_TOL: Final = 1e-6
_FEE_REL_TOL: Final = 1e-9
_RATE_LOOKAHEAD: Final = timedelta(days=10)
_ONE_DAY: Final = timedelta(days=1)


class _Charging:
    """A charges run's state: charge lines posted so far, and the fills still owed a stage.

    Invariants: fills are tracked per order (until it is no longer open) and per trading day
    (until that day has ended); each stage posts a fill's lines once; every line is debited
    through `portfolio.apply_charge` at the ts of the step that posts it, except fill-stage lines,
    which are already in the fill's fee and are only recorded.
    """

    def __init__(
        self,
        model: ChargeModel,
        insts: Mapping[str, Instrument],
        portfolio: _Account,
        log: EventLog,
        order_ttl_bars: int | None = None,
    ) -> None:
        self.model = model
        self._ttl = order_ttl_bars
        self._bar = _ONE_DAY  # the longest gap between steps seen so far (a day until two are)
        self._last_ts: datetime | None = None
        self._schedule: ChargeSchedule = model._schedule  # pyright: ignore[reportPrivateUsage]
        self._insts = insts
        self._portfolio = portfolio
        self._log = log
        self._by_order: dict[str, list[FillContext]] = {}
        self._by_day: dict[date, list[FillContext]] = {}
        self._today: date | None = None
        self.records: list[ChargeRecord] = []

    def start_step(self, ts: datetime) -> None:
        """Post the day-end lines of every day before this step's trading day."""
        today = self.model.day_of(ts)
        if self._last_ts is not None:
            self._bar = max(self._bar, ts - self._last_ts)
        self._last_ts = ts
        self._today = today
        for day in sorted(d for d in self._by_day if d < today):
            self._post(self.model.on_day_end(day, self._by_day.pop(day)), ts)

    def finish(self, ts: datetime) -> None:
        """At run end: order lines of every order still tracked, then every day's end."""
        self.orders_done((), ts)
        for day in sorted(self._by_day):
            self._post(self.model.on_day_end(day, self._by_day.pop(day)), ts)

    def bound(self, symbol: str, side: Side, notional: float) -> float:
        """The most the schedule can charge at fill and order stage on an order of `notional`.

        The order fills on a later bar, perhaps on a later trading day, so the bound is the
        largest over today and every day within the horizon on which a row takes effect. The
        horizon is the order's whole life: `max(10 days, ttl * bar + 1 day)`."""
        today = self._today
        if today is None:
            raise EngineError("charges: no step has started")
        kind = self._insts[symbol].kind
        days = {today} | {
            r.effective_from
            for r in self._schedule.rows
            if today < r.effective_from <= today + self._horizon()
        }
        return max(self._schedule.upper_bound(d, kind, side, notional) for d in days)

    # shortcut: the bar is the longest step gap seen so far (a day before two steps) and a broker
    # without a known ttl gets 10 days; upgrade when the engine gets the calendar and the ttl
    def _horizon(self) -> timedelta:
        if self._ttl is None:
            return _RATE_LOOKAHEAD
        return max(_RATE_LOOKAHEAD, self._ttl * self._bar + _ONE_DAY)

    def fee_rate(self, inst: Instrument, side: Side, notional: float) -> float:
        """`bound` as a fraction of the notional (0 for no notional)."""
        if not (math.isfinite(notional) and notional > 0):
            return 0.0
        return self.bound(inst.symbol, side, notional) / notional

    def fills(self, fills: Sequence[Fill]) -> None:
        """Record the fill-stage lines of broker fills and start tracking them.

        EngineError when a fill's fee is not the sum of this model's fill lines: the broker was
        built with another model (or none), and the file would record fees never charged."""
        for f in fills:
            ctx = FillContext(
                f.order_id,
                f.symbol,
                self._insts[f.symbol].kind,
                f.side,
                f.qty,
                f.price,
                f.ts,
                self.model.day_of(f.ts),
            )
            lines = self.model.on_fill(ctx)
            owed = math.fsum(ln.amount for ln in lines)
            if abs(f.fee - owed) > _FEE_REL_TOL * max(1.0, abs(owed)):
                raise EngineError(
                    f"order {f.order_id}: fill fee {f.fee!r} is not the charge model's {owed!r}; "
                    "the broker and the engine must be given the same ChargeModel"
                )
            self._record(lines, f.ts)
            self._by_order.setdefault(f.order_id, []).append(ctx)
            self._by_day.setdefault(ctx.day, []).append(ctx)

    def orders_done(self, open_ids: Collection[str], ts: datetime) -> None:
        """Post the order-stage lines of tracked orders that are no longer open."""
        for oid in [o for o in self._by_order if o not in open_ids]:
            self._post(self.model.on_order_done(oid, self._by_order.pop(oid)), ts)

    def _record(self, lines: Sequence[ChargeLine], ts: datetime) -> None:
        for ln in lines:
            self.records.append(
                ChargeRecord(
                    ts, ln.day, ln.stage, ln.name, ln.origin, ln.symbol, ln.order_id, ln.amount
                )
            )

    def _post(self, lines: Sequence[ChargeLine], ts: datetime) -> None:
        """Debit the lines from their symbols' books at `ts`, and record them."""
        for ln in lines:
            self._portfolio.apply_charge(ln.symbol, ln.amount, ts)
            cash = _book_cash(self._portfolio, self._insts[ln.symbol])
            if ln.amount > 0 and cash < -_OVERDRAFT_TOL:
                fields = (
                    ("amount", ln.amount),
                    ("cash", cash),
                    ("name", ln.name),
                    ("symbol", ln.symbol),
                )
                self._log.record_message(LogRecord(ts, "charge_overdraft", fields))
        self._record(lines, ts)


def _check_charges_wiring(broker: BacktestBroker, charges: ChargeModel | None) -> None:
    """EngineError unless the broker holds the very ChargeModel the engine was given (or neither
    holds one): else fees would be charged by one model and recorded by another.

    House pattern: read the broker's private `_charges`; a broker without one holds none."""
    held = cast("object", getattr(broker, "_charges", None))
    if held is not charges:
        raise EngineError(
            "run_engine: the broker and the engine must be given the same ChargeModel "
            f"(broker holds {type(held).__name__}, engine {type(charges).__name__})"
        )


def _broker_ttl(broker: BacktestBroker) -> int | None:
    """The simulator's order ttl in bars (house pattern: its private attribute); None if the
    broker is not a BrokerSim."""
    return broker._ttl if isinstance(broker, BrokerSim) else None  # pyright: ignore[reportPrivateUsage]


def _book_cash(portfolio: _Account, inst: Instrument) -> float:
    """Wallet cash of the book `inst` lives in (not available cash: posted margin is the
    wallet's, not an overdraft)."""
    if isinstance(portfolio, MixedPortfolio):
        return portfolio.view_for("perp" if inst.kind == InstrumentKind.PERP else "spot").cash
    return portfolio.cash


def _check_wiring(
    strategy: Strategy, feed: DataFeed, portfolio: _Account
) -> tuple[tuple[Instrument, ...], int, bool, bool]:
    """(instruments, warmup, perp, mixed): perp is a pure perp run, mixed has both kinds.

    A mixed feed needs a MixedPortfolio and a MixedPortfolio needs a mixed feed."""
    feed_insts = tuple(sorted(feed.instruments(), key=lambda i: i.symbol))
    if tuple(sorted(strategy.instruments, key=lambda i: i.symbol)) != feed_insts:
        raise EngineError("strategy instruments differ from feed instruments")
    kinds = {inst.kind for inst in feed_insts}
    mixed = len(kinds) > 1
    if mixed != isinstance(portfolio, MixedPortfolio):
        raise EngineError("a mixed spot+perp feed needs a MixedPortfolio, and only that")
    perp = kinds == {InstrumentKind.PERP}
    warmup = cast("object", _guard("warmup_bars", None, strategy.warmup_bars))
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise StrategyError(f"warmup_bars must be an int >= 0, got {warmup!r}")
    return feed_insts, warmup, perp, mixed


def _market_sells(
    portfolio: _Account,
    prefix: str,
    ts: datetime,
    tag: str,
    inst_by_sym: Mapping[str, Instrument],
) -> list[Order]:
    """Market orders that flatten every position: SELLs on spot; on perps the closing side
    (BUY for a short), |qty|, reduce_only."""
    orders: list[Order] = []
    for sym, pv in sorted(portfolio.positions().items()):
        oid = f"{prefix}-{sym}-{ts:%Y%m%d%H%M}"
        if inst_by_sym[sym].kind == InstrumentKind.PERP:
            side = Side.BUY if pv.qty < 0 else Side.SELL
            orders.append(
                Order(oid, sym, side, abs(pv.qty), OrderType.MARKET, tag=tag, reduce_only=True)
            )
        else:
            orders.append(Order(oid, sym, Side.SELL, pv.qty, OrderType.MARKET, tag=tag))
    return orders


def _submit_kill(
    ts: datetime,
    portfolio: _Account,
    broker: BacktestBroker,
    log: EventLog,
    inst_by_sym: Mapping[str, Instrument],
    last_close: Mapping[str, float],
    seen: set[str],
    kill_ids: dict[str, str],
    only: set[str] | None,
    fee_rate: _FeeRate | None = None,
) -> None:
    """Submit the close-out orders of the kill switch (for `only` symbols, when given).

    Perp kill orders skip validation: a dust position below min_qty must still be closable,
    and the broker's perp fill path has no size floor.
    """
    view = _new_view(portfolio, inst_by_sym, last_close, None, fee_rate)
    accepted: list[Order] = []
    for order in _market_sells(portfolio, "bt-kill", ts, "kill_switch", inst_by_sym):
        if only is not None and order.symbol not in only:
            continue
        seen.add(order.id)
        kill_ids[order.symbol] = order.id
        if inst_by_sym[order.symbol].kind != InstrumentKind.PERP:
            ack = validate_order(
                order,
                inst_by_sym[order.symbol],
                last_close[order.symbol],
                view.for_symbol(order.symbol),
            )
            if ack.status == OrderStatus.REJECTED:
                log.record_order(OrderRecord(ts, order, OrderStatus.REJECTED, ack.reason))
                continue
        view.reserve(order)
        accepted.append(order)
    broker.submit(accepted)


def _lapsed_kills(
    portfolio: _Account, broker: BacktestBroker, log: EventLog, kill_ids: Mapping[str, str]
) -> set[str]:
    """Symbols still held, with no open order, whose last kill order expired (ttl_expired)."""
    held = {sym for sym in portfolio.positions() if sym in kill_ids}
    if not held:
        return set()
    held -= {o.symbol for o in broker.open_orders()}
    if not held:
        return set()
    last: dict[str, OrderRecord] = {}
    for rec in log.orders():
        last[rec.order.id] = rec
    return {
        sym
        for sym in held
        if (r := last.get(kill_ids[sym])) is not None
        and r.status == OrderStatus.CANCELED
        and r.reason == "ttl_expired"
    }


def _liquidation_pass(
    step_bars: Mapping[str, Bar],
    ts: datetime,
    phase: LiquidationPass,
    portfolio: _Account,
    broker: BacktestBroker,
    log: EventLog,
    taxing: _Taxing | None = None,
) -> None:
    """Liquidate every position whose liquidation price this bar's open (phase "open") or
    worst price (phase "range") reaches; cancel that symbol's orders."""
    for sym in sorted(step_bars):
        liq = portfolio.liquidation_price(sym)
        if liq is None:
            continue
        bar = step_bars[sym]
        long = portfolio.position(sym).qty > 0
        trigger = bar.open if phase == "open" else (bar.low if long else bar.high)
        if not (trigger <= liq if long else trigger >= liq):
            continue
        rec = portfolio.liquidate(sym, ts, trigger, phase)
        broker.cancel_symbol(sym, ts, "liquidation")
        log.record_liquidation(rec)
        if taxing is not None:
            events = taxing.perp_model().on_liquidation(sym, ts, rec.qty, rec.fill_price)
            _apply_tax(events, portfolio, log, taxing)
        log.record_message(
            LogRecord(
                ts,
                "liquidation",
                (
                    ("fill_price", rec.fill_price),
                    ("liquidation_price", rec.liquidation_price),
                    ("margin_lost", rec.margin_lost),
                    ("qty", rec.qty),
                    ("symbol", rec.symbol),
                    ("trigger_price", rec.trigger_price),
                ),
            )
        )


def _delist(
    sym: str,
    ts: datetime,
    last_close: Mapping[str, float],
    mark: Literal["zero", "last"],
    portfolio: _Account,
    broker: BacktestBroker,
    log: EventLog,
    seen: set[str],
    taxing: _Taxing | None,
    perp: bool,
) -> None:
    """Handle the first step after `sym`'s last bar: cancel its orders, settle a held position.

    "zero": spot is written off (lots dropped, no tax event); a perp closes at its bankruptcy
    price like a liquidation (the tax model's on_liquidation is told). "last": the position is
    sold at its last close through an engine fill with no fee and no slippage.
    """
    broker.cancel_symbol(sym, ts, "symbol_delisted")
    pv = portfolio.position(sym)
    if pv.qty == 0.0:
        return
    price = last_close[sym]
    lost = 0.0
    if mark == "zero":
        bk = bankruptcy_price(pv.qty, pv.avg_entry, pv.posted_margin) if perp else 0.0
        lost = portfolio.write_off(sym, ts)
        if taxing is not None:
            if perp:
                events = taxing.perp_model().on_liquidation(sym, ts, pv.qty, bk)
                _apply_tax(events, portfolio, log, taxing)
            else:
                taxing.lots.write_off(sym)
    else:
        oid = f"bt-delist-{sym}-{ts:%Y%m%d%H%M}"
        side = Side.BUY if pv.qty < 0 else Side.SELL
        order = Order(
            oid, sym, side, abs(pv.qty), OrderType.MARKET, tag="delisted", reduce_only=perp
        )
        seen.add(oid)
        log.record_order(OrderRecord(ts, order, OrderStatus.NEW))
        log.record_order(OrderRecord(ts, order, OrderStatus.FILLED))
        fill = Fill(oid, sym, ts, side, abs(pv.qty), price, 0.0, 0.0, False)
        _apply([fill], portfolio, log, taxing)
    rec = DelistRecord(ts, sym, pv.qty, price, mark, lost)
    log.record_delisting(rec)
    log.record_message(
        LogRecord(
            ts,
            "delisted",
            (
                ("last_price", price),
                ("mark", mark),
                ("qty", pv.qty),
                ("symbol", sym),
                ("value_lost", lost),
            ),
        )
    )


def run_engine(
    strategy: Strategy,
    feed: DataFeed,
    broker: BacktestBroker,
    portfolio: Portfolio | MixedPortfolio,
    log: EventLog,
    config: EngineConfig,
    *,
    tax: TaxModel | None = None,
    lots: LotBook | None = None,
    charges: ChargeModel | None = None,
) -> EngineResult:
    """Run the event loop over every step of `feed` and return the result.

    `tax` and `lots` come together (the same objects the broker holds): each sale fill is then
    taxed at once, withholding is released at the first step after tax year end, and the drawdown
    kill counts held withholding. On perps the model must also have on_liquidation; it is
    called after every liquidation, and on_funding for every applied funding record. Without
    `tax` and `lots` nothing tax-related runs.

    A feed with both spot and perp instruments is a mixed run: it needs a MixedPortfolio,
    the strategy returns Orders (TargetWeights raise StrategyError), and each Orders' transfers
    run first at the step's time. The perp rules (funding, liquidation, trailing funding) apply
    to the perp book only.

    `charges` (the model the broker was given) turns on charge lines: fill-stage lines are in the
    fills' fees; when an order is no longer open its order-stage lines are debited, and at the
    first step of a later trading day (or at run end) each earlier day's lines are debited, before
    the strategy is called. Non-fill lines are costs only: positions and lots are untouched, and
    the tax model does not see them. Cash reservations use the schedule's upper bound for the
    step's trading day instead of the instrument's fee rate.
    """
    if (tax is None) != (lots is None):
        raise EngineError("run_engine: tax and lots must be given together")
    _check_charges_wiring(broker, charges)
    instruments, warmup, perp, mixed = _check_wiring(strategy, feed, portfolio)
    has_perp = perp or mixed
    inst_by_sym = {i.symbol: i for i in instruments}
    signal_insts = tuple(feed.signal_instruments()) if isinstance(feed, SignalSource) else ()
    taxing = None if tax is None or lots is None else _Taxing(tax, lots, inst_by_sym)
    charging = (
        None
        if charges is None
        else _Charging(charges, inst_by_sym, portfolio, log, _broker_ttl(broker))
    )
    fee_rate = None if charging is None else charging.fee_rate
    withholding = None if taxing is None else taxing.withholding
    if has_perp and taxing is not None:
        taxing.perp_model()  # fail before the first step, not at the first liquidation
    if taxing is not None and not config.close_at_end:
        _deferred_model(taxing).deferred_tax({}, taxing.lots)  # a plugin without it fails now
    peak = portfolio.equity + portfolio.withheld_held - portfolio.tax_payable
    killed_at: datetime | None = None
    kill_ids: dict[str, str] = {}
    seen: set[str] = set()
    last_close: dict[str, float] = {}
    ready = False
    started = False
    last_bar = (
        {s: feed.last_bar_ts(s) for s in inst_by_sym} if isinstance(feed, _HasLastBar) else {}
    )
    delisted: set[str] = set()
    pending: EquitySnapshot | None = None
    last_ts: datetime | None = None

    for step in feed.steps():
        if pending is not None:
            log.record_equity(pending)
        ts = step.ts
        last_ts = ts
        if charging is not None:
            charging.start_step(ts)
        if taxing is not None:
            _apply_tax(taxing.model.on_period_end(ts), portfolio, log, taxing)
        _apply_funding(step.funding, ts, portfolio, log, taxing)
        for sym in sorted(s for s, lb in last_bar.items() if lb < ts and s not in delisted):
            delisted.add(sym)
            _delist(
                sym,
                ts,
                last_close,
                config.delisted_mark,
                portfolio,
                broker,
                log,
                seen,
                taxing,
                inst_by_sym[sym].kind == InstrumentKind.PERP,
            )
        if has_perp:
            _liquidation_pass(step.bars, ts, "open", portfolio, broker, log, taxing)
        fills = broker.process(step)
        _apply(fills, portfolio, log, taxing)
        if charging is not None:
            charging.fills(fills)
            charging.orders_done({o.id for o in broker.open_orders()}, ts)
        if has_perp:
            _liquidation_pass(step.bars, ts, "range", portfolio, broker, log, taxing)
        if charging is not None:  # a liquidation cancels the symbol's orders: charge them now
            charging.orders_done({o.id for o in broker.open_orders()}, ts)
        for sym, bar in step.bars.items():
            last_close[sym] = bar.close
        portfolio.mark(ts, {sym: bar.close for sym, bar in step.bars.items()})
        ctx = StepContext(
            ts,
            feed,
            portfolio.view(),
            instruments,
            log,
            config.buy_buffer,
            _sale_credit_fn(
                portfolio, broker, inst_by_sym, last_close, config.buy_buffer, withholding, fee_rate
            ),
            signal_insts,
        )
        if killed_at is None:
            for fill in fills:
                _guard("on_fill", ts, strategy.on_fill, fill, ctx)

        k = config.max_drawdown_kill
        if k is not None and killed_at is None:
            equity = (
                portfolio.equity + portfolio.withheld_held - portfolio.tax_payable
            )  # withheld tax is paid
            peak = max(peak, equity)
            if equity <= peak * (1 - k) + _KILL_REL_TOL * peak:
                killed_at = ts
                log.record_message(
                    LogRecord(
                        ts,
                        "kill_switch",
                        (("drawdown", 1 - equity / peak), ("equity", equity), ("peak", peak)),
                    )
                )
                broker.cancel_all("kill_switch")
                _submit_kill(
                    ts, portfolio, broker, log, inst_by_sym, last_close, seen, kill_ids, None,
                    fee_rate,
                )  # fmt: skip
        elif killed_at is not None:
            # A kill order can lapse (ttl_expired, e.g. no bar for the symbol): close again.
            lapsed = _lapsed_kills(portfolio, broker, log, kill_ids)
            if lapsed:
                _submit_kill(
                    ts,
                    portfolio,
                    broker,
                    log,
                    inst_by_sym,
                    last_close,
                    seen,
                    kill_ids,
                    lapsed,
                    fee_rate,
                )

        if killed_at is None:
            if not started:
                started = True
                _guard("on_start", ts, strategy.on_start, ctx)
            if not ready:
                ready = all(
                    len(ctx.history(s, warmup).ts) >= warmup
                    for s in ctx.symbols()
                    if s in last_close and s not in delisted
                )
            if ready:
                raw: object = _guard("on_bar", ts, strategy.on_bar, ctx)
                _submit_intent(
                    raw, ctx, config, broker, log, inst_by_sym, last_close, seen, portfolio,
                    withholding, delisted, charging,
                )  # fmt: skip
        if charging is not None:  # orders a kill, liquidation or delisting just cancelled
            charging.orders_done({o.id for o in broker.open_orders()}, ts)
        pending = portfolio.snapshot()

    if last_ts is None:
        raise EngineError("feed yielded no steps")
    broker.cancel_all("end_of_data")
    if has_perp:
        _apply_funding(feed.trailing_funding(), last_ts, portfolio, log, taxing)
    if config.close_at_end:
        orders = _market_sells(portfolio, "bt-close", last_ts, "close_at_end", inst_by_sym)
        closed = broker.settle_at_close(last_ts, orders)
        _apply(closed, portfolio, log, taxing)
        if charging is not None:
            charging.fills(closed)
    if charging is not None:
        charging.finish(last_ts)
    log.record_equity(portfolio.snapshot())
    deferred = 0.0
    if taxing is not None and not config.close_at_end:
        deferred = _deferred_tax(portfolio, taxing, last_close)
    return EngineResult(
        equity=log.equity(),
        fills=log.fills(),
        orders=log.orders(),
        skipped=log.skipped(),
        messages=log.messages(),
        final_positions=tuple(portfolio.positions().values()),
        killed_at=killed_at,
        liquidated=bool(log.liquidations()),
        funding=log.funding(),
        liquidations=log.liquidations(),
        perp=has_perp,
        taxes=log.taxes(),
        delistings=log.delistings(),
        deferred_tax=deferred,
        transfers=log.transfers(),
        perp_symbols=_perp_symbols(instruments) if mixed else (),
        books_end=_books_end(portfolio) if isinstance(portfolio, MixedPortfolio) else None,
        charges=() if charging is None else tuple(charging.records),
    )


def _perp_symbols(instruments: Sequence[Instrument]) -> tuple[str, ...]:
    return tuple(sorted(i.symbol for i in instruments if i.kind == InstrumentKind.PERP))


def _books_end(portfolio: MixedPortfolio) -> BookBalances:
    perp = portfolio.view_for("perp")
    margin = math.fsum(pv.posted_margin for pv in perp.positions().values())
    return BookBalances(portfolio.view_for("spot").cash, perp.cash, margin)


def _deferred_model(taxing: _Taxing) -> DeferredTaxModel:
    if not isinstance(taxing.model, DeferredTaxModel):
        raise ConfigError("the tax model has no deferred_tax: add it or set close_at_end = true")
    return taxing.model


def _deferred_tax(portfolio: _Account, taxing: _Taxing, last_close: Mapping[str, float]) -> float:
    """Tax due if every open position were closed at its last close (fee 0)."""
    positions: dict[str, tuple[float, float]] = {}
    for sym, pv in portfolio.positions().items():
        price = last_close.get(sym, pv.market_value / pv.qty)
        positions[sym] = (pv.qty, price)
    if not positions:
        return 0.0
    return _deferred_model(taxing).deferred_tax(positions, taxing.lots)


def _apply_funding(
    events: Sequence[FundingEvent],
    applied_ts: datetime,
    portfolio: _Account,
    log: EventLog,
    taxing: _Taxing | None = None,
) -> None:
    for ev in sorted(events, key=lambda e: (e.ts, e.symbol)):
        rec = portfolio.apply_funding(ev, applied_ts)
        if rec is not None:
            log.record_funding(rec)
            _tax_funding(rec, taxing, portfolio, log)


def _sale_credit_fn(
    portfolio: _Account,
    broker: BacktestBroker,
    inst_by_sym: Mapping[str, Instrument],
    last_close: Mapping[str, float],
    buffer: float,
    withholding: _Withholding | None,
    fee_rate: _FeeRate | None = None,
) -> Callable[[str, float], float]:
    """Context.sale_credit: what a MARKET SELL of qty would credit right now (spot only).

    Built from the same reserving view the submission check uses: the free holding is the
    position less open sells, and open market sells are credited first (FIFO skip).
    """

    def credit(symbol: str, qty: float) -> float:
        inst = inst_by_sym.get(symbol)
        ref = last_close.get(symbol)
        if inst is None or ref is None or inst.kind != InstrumentKind.SPOT:
            return 0.0
        if not math.isfinite(qty) or qty <= 0:
            return 0.0
        view = _new_view(portfolio, inst_by_sym, last_close, withholding, fee_rate)
        open_orders = broker.open_orders()
        for o in open_orders:
            view.reserve(o)
        for o in open_orders:
            if (
                o.type == OrderType.MARKET
                and o.side == Side.SELL
                and inst_by_sym[o.symbol].kind == InstrumentKind.SPOT
            ):
                view.credit_sale(o, buffer)
        if qty > view.position(symbol).qty:
            return 0.0
        return _spot_credit(inst, qty, ref, buffer, withholding, view.credited(symbol), fee_rate)

    return credit


def _transfer(
    portfolio: MixedPortfolio, view: _ReservingView, t: Transfer, ts: datetime
) -> TransferRecord:
    """Execute one transfer, refusing what the source book has promised to its open orders."""
    source: Book = "spot" if t.to == "perp" else "perp"
    if t.amount > view.book_available(source) + CASH_ABS_TOL:
        return TransferRecord(ts, t.amount, t.to, "rejected", "insufficient_funds")
    return portfolio.transfer(t.amount, t.to, ts)


def _submit_intent(
    raw: object,
    ctx: Context,
    config: EngineConfig,
    broker: BacktestBroker,
    log: EventLog,
    inst_by_sym: Mapping[str, Instrument],
    last_close: Mapping[str, float],
    seen: set[str],
    portfolio: _Account,
    withholding: _Withholding | None = None,
    delisted: set[str] | None = None,
    charging: "_Charging | None" = None,
) -> None:
    if isinstance(raw, NoAction):
        return
    if not isinstance(raw, Orders | TargetWeights):
        raise StrategyError(f"on_bar returned {type(raw).__name__}, not an Intent")
    mixed = isinstance(portfolio, MixedPortfolio)
    if mixed and isinstance(raw, TargetWeights):
        raise StrategyError("TargetWeights in a mixed spot+perp run: use Orders in mixed books")
    named = raw.weights if isinstance(raw, TargetWeights) else (o.symbol for o in raw.orders)
    for sym in named:
        if ctx.is_signal(sym):
            raise StrategyError(f"{sym!r} is a signal symbol and cannot be traded")
    fee_rate = None if charging is None else charging.fee_rate
    view = _new_view(
        portfolio, inst_by_sym, last_close, withholding, fee_rate
    )  # live: sees transfers
    open_orders = broker.open_orders()
    for o in open_orders:
        view.reserve(o)
    if isinstance(raw, Orders) and raw.transfers:
        if not isinstance(portfolio, MixedPortfolio):
            raise StrategyError("transfers need a mixed spot+perp run (both books)")
        for t in raw.transfers:  # first, in order, so a transfer can fund this step's orders
            rec = _transfer(portfolio, view, t, ctx.now)
            log.record_transfer(rec)
            log.record_message(
                LogRecord(
                    rec.ts,
                    "transfer",
                    (
                        ("amount", rec.amount),
                        ("reason", rec.reason),
                        ("status", rec.status),
                        ("to", rec.to),
                    ),
                )
            )
    if isinstance(raw, TargetWeights):
        # Errors from weights_to_orders are raised after on_bar returned: not guarded.
        assert isinstance(portfolio, Portfolio)  # TargetWeights never reach a mixed account
        orders, skipped = _target_orders(
            raw, ctx, config, open_orders, portfolio, view, withholding,
            None if charging is None else charging.bound,
        )  # fmt: skip
        for sk in skipped:
            log.record_skipped(sk)
        for o in open_orders:
            if o.type == OrderType.MARKET and (view.perp or o.side == Side.SELL):
                view.credit_sale(o, config.buy_buffer)
        credit: float | None = config.buy_buffer
        engine_ids = True
    else:
        orders = raw.orders
        credit = None
        engine_ids = False
        if config.same_step_proceeds and not view.perp:
            for o in open_orders:
                spot = inst_by_sym[o.symbol].kind == InstrumentKind.SPOT
                if spot and o.type == OrderType.MARKET and o.side == Side.SELL:
                    view.credit_sale(o, config.buy_buffer)
            orders = [o for o in orders if o.side == Side.SELL] + [
                o for o in orders if o.side != Side.SELL
            ]
            credit = config.buy_buffer
    _admit(
        orders, ctx.now, broker, log, inst_by_sym, last_close, seen, view, credit, delisted,
        engine_ids, fee_rate,
    )  # fmt: skip


def _target_orders(
    raw: TargetWeights,
    ctx: Context,
    config: EngineConfig,
    open_orders: Sequence[Order],
    portfolio: Portfolio,
    view: _ReservingView,
    withholding: _Withholding | None,
    fee_bound: FeeBound | None = None,
) -> tuple[list[Order], list[SkippedOrder]]:
    """weights_to_orders with the extras this run needs (perp leverage or sale withholding).

    Plain spot runs get exactly the call they always got.
    """
    args = (raw.weights, ctx, config.rebalance_band, config.global_max_leverage)
    if fee_bound is not None:  # a charges run; the calls below stay as they always were
        return weights_to_orders(
            *args,
            open_orders=open_orders,
            cash_buffer=config.buy_buffer,
            margin_leverage=portfolio.margin_leverage if view.perp else 1.0,
            sale_withholding=None if view.perp else withholding,
            fee_bound=fee_bound,
        )
    if view.perp:
        return weights_to_orders(
            *args,
            open_orders=open_orders,
            cash_buffer=config.buy_buffer,
            margin_leverage=portfolio.margin_leverage,
        )
    if withholding is None:
        return weights_to_orders(*args, open_orders=open_orders, cash_buffer=config.buy_buffer)
    return weights_to_orders(
        *args,
        open_orders=open_orders,
        cash_buffer=config.buy_buffer,
        sale_withholding=withholding,
    )


def _admit(
    orders: Sequence[Order],
    ts: datetime,
    broker: BacktestBroker,
    log: EventLog,
    inst_by_sym: Mapping[str, Instrument],
    last_close: Mapping[str, float],
    seen: set[str],
    view: _ReservingView,
    credit_buffer: float | None,
    delisted: set[str] | None = None,
    engine_ids: bool = False,
    fee_rate: _FeeRate | None = None,
) -> None:
    """Validate `orders` in sequence against `view` and submit the accepted ones.

    credit_buffer is None when nothing is credited; otherwise it is the buy buffer and accepted
    sells are credited at that haircut (every sell and every perp order on the TargetWeights
    path, MARKET sells only on the Orders path). `engine_ids` (TargetWeights path) lets engine-made
    `bt-rb-` ids skip the prefix check.
    """
    accepted: list[Order] = []
    for order in orders:
        reason = ""
        engine_made = engine_ids and order.id.startswith(_REBALANCE_PREFIX)
        if order.id in seen or (order.id.startswith(_RESERVED_PREFIX) and not engine_made):
            reason = "duplicate_id"
        elif order.symbol not in inst_by_sym:
            reason = "unknown_symbol"
        elif delisted is not None and order.symbol in delisted:
            reason = "symbol_delisted"
        elif order.symbol not in last_close:
            reason = "no_reference_price"
        seen.add(order.id)
        if not reason:
            ack = validate_order(
                order,
                _fee_inst(inst_by_sym[order.symbol], order, last_close[order.symbol], fee_rate),
                last_close[order.symbol],
                view.for_symbol(order.symbol),
            )
            reason = ack.reason
        if reason:
            log.record_order(_rejected(ts, order, reason))
        else:
            view.reserve(order)
            if credit_buffer is not None and (
                (engine_ids and view.perp)
                or (
                    order.side == Side.SELL
                    and inst_by_sym[order.symbol].kind == InstrumentKind.SPOT
                    and (engine_ids or order.type == OrderType.MARKET)
                )
            ):
                view.credit_sale(order, credit_buffer)
            accepted.append(order)
    broker.submit(accepted)


def _fee_inst(inst: Instrument, order: Order, ref: float, fee_rate: _FeeRate | None) -> Instrument:
    """`inst` with both fee rates set to the charge bound on this order's notional (validation
    reads the instrument's rates); unchanged without charges."""
    if fee_rate is None:
        return inst
    price = order.limit_price or order.stop_price or ref
    rate = fee_rate(inst, order.side, order.qty * price)
    return replace(inst, maker_fee=rate, taker_fee=rate)


def _rejected(ts: datetime, order: Order, reason: str) -> OrderRecord:
    return OrderRecord(ts, order, OrderStatus.REJECTED, reason)
