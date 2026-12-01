"""Run event records and the append-only EventLog."""

import math
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from typing import Final, Literal, cast, get_args

from bt.core.clock import ensure_utc
from bt.core.errors import InvariantError
from bt.core.tax import TaxEvent

# Same-package helpers deliberately shared with types.py.
from bt.core.types import (
    Book,
    Fill,
    Order,
    OrderStatus,
    Side,
    _coerce,  # pyright: ignore[reportPrivateUsage]
    _finite,  # pyright: ignore[reportPrivateUsage]
    _require,  # pyright: ignore[reportPrivateUsage]
)

RejectReason = Literal[
    "unknown_symbol",
    "duplicate_id",
    "unsupported_kind",
    "no_reference_price",
    "below_min_qty",
    "qty_off_step",
    "below_min_notional",
    "price_off_tick",
    "reduce_only_increases",
    "insufficient_holdings",
    "insufficient_cash",
    "insufficient_holdings_at_fill",
    "insufficient_cash_at_fill",
    "insufficient_margin",
    "insufficient_margin_at_fill",
    "unsupported_order_type",
    "symbol_delisted",
]
CancelReason = Literal[
    "ttl_expired", "end_of_data", "kill_switch", "user", "liquidation", "symbol_delisted"
]
SkipReason = Literal[
    "below_band", "zero_qty", "below_min_qty", "below_min_notional", "no_price_history"
]

LogValue = str | int | float | bool | None

_EXPOSURE_REL_TOL: Final = 1e-9


@dataclass(frozen=True, slots=True)
class OrderRecord:
    """One status change of one order.

    Invariants: ts is UTC; status is NEW, FILLED, CANCELED or REJECTED (never PARTIAL);
    reason is "" for NEW/FILLED, a RejectReason for REJECTED, a CancelReason for CANCELED.
    """

    ts: datetime
    order: Order
    status: OrderStatus
    reason: str = ""

    def __post_init__(self) -> None:
        owner = f"OrderRecord {self.order.id}"
        object.__setattr__(self, "ts", ensure_utc(self.ts, "OrderRecord.ts"))
        status = _coerce(OrderStatus, self.status, owner, "status", "order status")
        object.__setattr__(self, "status", status)
        _require(status != OrderStatus.PARTIAL, f"{owner}: partial fills are not supported")
        if status == OrderStatus.REJECTED:
            _require(
                self.reason in get_args(RejectReason),
                f"{owner}: bad reject reason {self.reason!r}",
            )
        elif status == OrderStatus.CANCELED:
            _require(
                self.reason in get_args(CancelReason),
                f"{owner}: bad cancel reason {self.reason!r}",
            )
        else:
            _require(self.reason == "", f"{owner}: reason must be empty for {status.value}")


@dataclass(frozen=True, slots=True)
class SkippedOrder:
    """An order the rebalancer chose not to create; it never reaches the broker.

    Invariants: ts is UTC; qty finite and >= 0; ref_price finite and > 0 (0 only for
    no_price_history, where there is no price yet); reason is a SkipReason.
    """

    ts: datetime
    symbol: str
    side: Side
    qty: float
    ref_price: float
    reason: SkipReason

    def __post_init__(self) -> None:
        owner = f"SkippedOrder {self.symbol}"
        object.__setattr__(self, "ts", ensure_utc(self.ts, "SkippedOrder.ts"))
        object.__setattr__(self, "side", _coerce(Side, self.side, owner, "side", "side"))
        _finite("SkippedOrder", qty=self.qty, ref_price=self.ref_price)
        _require(self.qty >= 0, f"{owner}: qty must be >= 0")
        if self.reason == "no_price_history":
            _require(self.ref_price == 0, f"{owner}: ref_price must be 0 without price history")
        else:
            _require(self.ref_price > 0, f"{owner}: ref_price must be > 0")
        _require(self.reason in get_args(SkipReason), f"{owner}: bad reason {self.reason!r}")


@dataclass(frozen=True, slots=True)
class EquitySnapshot:
    """One per step, after marking at the bar's close.

    Invariants: ts is UTC; all floats finite; gross_exposure, slippage_paid, tax_paid and
    withheld_held and tax_payable >= 0 (fees_paid may be negative for rebates); gross_exposure >=
    |net_exposure| within a relative tolerance.
    """

    ts: datetime
    equity: float
    cash: float
    gross_exposure: float
    net_exposure: float
    realized_pnl: float
    fees_paid: float
    slippage_paid: float
    funding_paid: float = 0.0
    tax_paid: float = 0.0
    withheld_held: float = 0.0
    tax_payable: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "ts", ensure_utc(self.ts, "EquitySnapshot.ts"))
        _finite(
            "EquitySnapshot",
            equity=self.equity,
            cash=self.cash,
            gross_exposure=self.gross_exposure,
            net_exposure=self.net_exposure,
            realized_pnl=self.realized_pnl,
            fees_paid=self.fees_paid,
            slippage_paid=self.slippage_paid,
            funding_paid=self.funding_paid,
            tax_paid=self.tax_paid,
            withheld_held=self.withheld_held,
            tax_payable=self.tax_payable,
        )
        _require(self.gross_exposure >= 0, "EquitySnapshot: gross_exposure must be >= 0")
        _require(self.slippage_paid >= 0, "EquitySnapshot: slippage_paid must be >= 0")
        _require(self.tax_paid >= 0, "EquitySnapshot: tax_paid must be >= 0")
        _require(self.withheld_held >= 0, "EquitySnapshot: withheld_held must be >= 0")
        _require(self.tax_payable >= 0, "EquitySnapshot: tax_payable must be >= 0")
        _require(
            self.gross_exposure
            >= abs(self.net_exposure) - _EXPOSURE_REL_TOL * max(1.0, self.gross_exposure),
            "EquitySnapshot: gross_exposure must be >= |net_exposure|",
        )


@dataclass(frozen=True, slots=True)
class LogRecord:
    """Context.log output.

    Invariants: ts is UTC; message non-empty; fields is a tuple of (str, LogValue) pairs
    with unique keys sorted ascending. Hashable whenever its values are.
    """

    ts: datetime
    message: str
    fields: tuple[tuple[str, LogValue], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "ts", ensure_utc(self.ts, "LogRecord.ts"))
        _require(bool(self.message), "LogRecord.message must be non-empty")
        raw: object = self.fields
        if not isinstance(raw, tuple):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise InvariantError("LogRecord.fields must be a tuple of (key, value) pairs")
        for entry in cast("tuple[object, ...]", raw):
            if not isinstance(entry, tuple) or len(cast("tuple[object, ...]", entry)) != 2:
                raise InvariantError(f"LogRecord: field entry {entry!r} must be a 2-tuple")
        pairs = tuple((k, v) for k, v in self.fields)
        object.__setattr__(self, "fields", pairs)
        for key, value in pairs:
            _require(isinstance(key, str), f"LogRecord: field key {key!r} must be a str")  # pyright: ignore[reportUnnecessaryIsInstance]
            _require(
                value is None or isinstance(value, str | int | float | bool),  # pyright: ignore[reportUnnecessaryIsInstance]
                f"LogRecord: field {key!r} has unsupported value type {type(value).__name__}",
            )
            _require(
                not isinstance(value, float) or math.isfinite(value),
                f"LogRecord: field {key!r} must be finite, got {value!r}",
            )
        keys = [k for k, _ in pairs]
        _require(
            all(a < b for a, b in pairwise(keys)),
            "LogRecord: field keys must be unique and sorted",
        )


@dataclass(frozen=True, slots=True)
class FundingRecord:
    """One funding event that met a non-flat position.

    Invariants: ts and applied_ts are UTC; all floats finite; qty != 0; mark > 0.
    """

    ts: datetime
    applied_ts: datetime
    symbol: str
    rate: float
    qty: float
    mark: float
    amount: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "ts", ensure_utc(self.ts, "FundingRecord.ts"))
        object.__setattr__(
            self, "applied_ts", ensure_utc(self.applied_ts, "FundingRecord.applied_ts")
        )
        _finite("FundingRecord", rate=self.rate, qty=self.qty, mark=self.mark, amount=self.amount)
        _require(self.qty != 0, f"FundingRecord {self.symbol}: qty must be != 0")
        _require(self.mark > 0, f"FundingRecord {self.symbol}: mark must be > 0")


LiquidationPass = Literal["open", "range"]


@dataclass(frozen=True, slots=True)
class LiquidationRecord:
    """One forced close of an isolated position.

    Invariants: ts is UTC; all floats finite; qty != 0; fill_price >= 0; margin_lost >= 0;
    phase is a LiquidationPass.
    """

    ts: datetime
    symbol: str
    qty: float
    avg_entry: float
    liquidation_price: float
    trigger_price: float
    fill_price: float
    margin_lost: float
    phase: LiquidationPass

    def __post_init__(self) -> None:
        owner = f"LiquidationRecord {self.symbol}"
        object.__setattr__(self, "ts", ensure_utc(self.ts, "LiquidationRecord.ts"))
        _finite(
            "LiquidationRecord",
            qty=self.qty,
            avg_entry=self.avg_entry,
            liquidation_price=self.liquidation_price,
            trigger_price=self.trigger_price,
            fill_price=self.fill_price,
            margin_lost=self.margin_lost,
        )
        _require(self.qty != 0, f"{owner}: qty must be != 0")
        _require(self.fill_price >= 0, f"{owner}: fill_price must be >= 0")
        _require(self.margin_lost >= 0, f"{owner}: margin_lost must be >= 0")
        _require(self.phase in get_args(LiquidationPass), f"{owner}: bad phase {self.phase!r}")


DelistMark = Literal["zero", "last"]


@dataclass(frozen=True, slots=True)
class DelistRecord:
    """One held position that was still open when its symbol stopped trading.

    Invariants: ts is UTC; all floats finite; qty != 0 (signed position at delisting);
    last_price > 0; mark is a DelistMark; value_lost >= 0.
    """

    ts: datetime
    symbol: str
    qty: float
    last_price: float
    mark: DelistMark
    value_lost: float

    def __post_init__(self) -> None:
        owner = f"DelistRecord {self.symbol}"
        object.__setattr__(self, "ts", ensure_utc(self.ts, "DelistRecord.ts"))
        _finite(
            "DelistRecord", qty=self.qty, last_price=self.last_price, value_lost=self.value_lost
        )
        _require(self.qty != 0, f"{owner}: qty must be != 0")
        _require(self.last_price > 0, f"{owner}: last_price must be > 0")
        _require(self.mark in get_args(DelistMark), f"{owner}: bad mark {self.mark!r}")
        _require(self.value_lost >= 0, f"{owner}: value_lost must be >= 0")


TransferStatus = Literal["done", "rejected"]
_TRANSFER_REASONS: Final = ("bad_amount", "insufficient_funds")


@dataclass(frozen=True, slots=True)
class TransferRecord:
    """One transfer between the spot and perp books of a mixed run.

    Invariants: ts is UTC; amount is a float (finite when done; any value when rejected for
    bad_amount); to is a Book; a done record has no reason; a rejected one has a known reason.
    """

    ts: datetime
    amount: float
    to: Book
    status: TransferStatus
    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "ts", ensure_utc(self.ts, "TransferRecord.ts"))
        _require(self.to in get_args(Book), f"TransferRecord: bad book {self.to!r}")
        _require(
            self.status in get_args(TransferStatus), f"TransferRecord: bad status {self.status!r}"
        )
        if self.status == "done":
            _require(self.reason == "", "TransferRecord: a done transfer has no reason")
            _finite("TransferRecord", amount=self.amount)
            _require(self.amount > 0, "TransferRecord: a done transfer must have amount > 0")
        else:
            _require(
                self.reason in _TRANSFER_REASONS,
                f"TransferRecord: bad reason {self.reason!r}",
            )


class EventLog:
    """Append-only in-memory record of one run (append order is event order; nothing is removed).

    Invariants: each record_* appends exactly one item; each getter returns a fresh tuple
    in append order; instances share no state.
    """

    def __init__(self) -> None:
        self._orders: list[OrderRecord] = []
        self._fills: list[Fill] = []
        self._skipped: list[SkippedOrder] = []
        self._equity: list[EquitySnapshot] = []
        self._messages: list[LogRecord] = []
        self._funding: list[FundingRecord] = []
        self._liquidations: list[LiquidationRecord] = []
        self._taxes: list[TaxEvent] = []
        self._transfers: list[TransferRecord] = []
        self._delistings: list[DelistRecord] = []

    def record_order(self, record: OrderRecord) -> None:
        self._orders.append(record)

    def record_fill(self, fill: Fill) -> None:
        self._fills.append(fill)

    def record_skipped(self, skipped: SkippedOrder) -> None:
        self._skipped.append(skipped)

    def record_equity(self, snapshot: EquitySnapshot) -> None:
        self._equity.append(snapshot)

    def record_message(self, record: LogRecord) -> None:
        self._messages.append(record)

    def record_funding(self, record: FundingRecord) -> None:
        self._funding.append(record)

    def record_liquidation(self, record: LiquidationRecord) -> None:
        self._liquidations.append(record)

    def record_tax(self, event: TaxEvent) -> None:
        self._taxes.append(event)

    def record_transfer(self, rec: TransferRecord) -> None:
        self._transfers.append(rec)

    def record_delisting(self, rec: DelistRecord) -> None:
        self._delistings.append(rec)

    def orders(self) -> tuple[OrderRecord, ...]:
        return tuple(self._orders)

    def fills(self) -> tuple[Fill, ...]:
        return tuple(self._fills)

    def skipped(self) -> tuple[SkippedOrder, ...]:
        return tuple(self._skipped)

    def equity(self) -> tuple[EquitySnapshot, ...]:
        return tuple(self._equity)

    def messages(self) -> tuple[LogRecord, ...]:
        return tuple(self._messages)

    def funding(self) -> tuple[FundingRecord, ...]:
        return tuple(self._funding)

    def liquidations(self) -> tuple[LiquidationRecord, ...]:
        return tuple(self._liquidations)

    def taxes(self) -> tuple[TaxEvent, ...]:
        return tuple(self._taxes)

    def transfers(self) -> tuple[TransferRecord, ...]:
        return tuple(self._transfers)

    def delistings(self) -> tuple[DelistRecord, ...]:
        return tuple(self._delistings)
