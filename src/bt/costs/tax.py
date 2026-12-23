"""Tax models: `NoTax`, `PerDisposalTax` and the `YearlyNetTax` sensitivity model."""

import copy
import importlib
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Final, cast

from bt.core._renamed import RENAMED_EVENT_KINDS
from bt.core.clock import ensure_utc
from bt.core.errors import ConfigError, InvariantError
from bt.core.margin import split_close
from bt.core.rounding import close_tolerance
from bt.core.tax import (
    MODEL_PERP_SYMBOL,
    LotBook,
    PerpTaxModel,
    TaxEvent,
    TaxModel,
    TaxYear,
)
from bt.core.types import Fill, Instrument, InstrumentKind, Side

__all__ = [
    "TAX_TARGET_PATTERN",
    "LotBook",
    "NoTax",
    "PerDisposalTax",
    "PerpTaxModel",
    "TaxEvent",
    "TaxModel",
    "YearlyNetTax",
    "load_tax_plugin",
]

TAX_TARGET_PATTERN: Final = (
    r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$"
)
_KINDS: Final = frozenset(
    ("disposal", "funding", "withheld", "withholding_released", "business_accrual")
)
_PLUGIN_METHODS: Final = ("on_fill", "on_funding", "on_period_end", "sale_withholding")


class NoTax:
    """Tax model that does nothing.

    Invariants: every method (on_liquidation too) returns [] / 0.0 and never touches the lot
    book.
    """

    def __init__(self) -> None:
        pass

    def on_fill(self, fill: Fill, lots: LotBook, inst: Instrument) -> list[TaxEvent]:
        return []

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
        return 0.0

    def deferred_tax(self, positions: Mapping[str, tuple[float, float]], lots: LotBook) -> float:
        return 0.0


def _rate(name: str, value: float) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or not 0.0 <= value < 1.0:
        raise ConfigError(f"tax {name} must be finite and in [0, 1), got {value!r}")
    return float(value)


def _check_price_fee(price: float, fee: float) -> None:
    if not (math.isfinite(price) and price > 0.0):
        raise InvariantError(f"price must be finite and > 0, got {price!r}")
    if not (math.isfinite(fee) and fee >= 0.0):
        raise InvariantError(f"fee must be finite and >= 0, got {fee!r}")


class PerDisposalTax:
    """Flat tax on spot and perps: rate x (1 + surcharge) on each disposal's positive gain.

    Invariants: rate, surcharge, withholding_rate, perp_withholding_rate finite in [0, 1); gain
    is netted inside one disposal only (no set-off, nothing carried); tax >= 0 per event;
    withholding is held per (tax year, symbol) and released once, at the first period end after
    the tax year ends; held withholding is never negative. Spot: a SELL disposes FIFO lots of
    the caller's LotBook, withholding at withholding_rate. Perp: a private signed FIFO book per
    symbol (all lots one sign); every closing fill is one disposal, a flip closes the whole
    held quantity and opens the rest, funding received is taxed when funding_taxable (paid
    funding is never deductible), a liquidation disposes every lot at the bankruptcy price,
    withholding at perp_withholding_rate on the closed notional; the LotBook is ignored for a
    perp symbol.
    Stateful: one instance per engine run.
    """

    def __init__(
        self,
        rate: float,
        surcharge: float = 0.0,
        withholding_rate: float = 0.0,
        *,
        tax_year: TaxYear | None = None,
        fees_deductible: bool = False,
        perp_withholding_rate: float = 0.0,
        funding_taxable: bool = True,
    ) -> None:
        self._rate = _rate("rate", rate)
        self._surcharge = _rate("surcharge", surcharge)
        self._withholding_rate = _rate("withholding_rate", withholding_rate)
        self._perp_withholding_rate = _rate("perp_withholding_rate", perp_withholding_rate)
        self._tax_year = tax_year or TaxYear()
        self._fees_deductible = bool(fees_deductible)
        self._funding_taxable = bool(funding_taxable)
        self._held: dict[tuple[int, str], float] = {}
        # perp symbol -> FIFO lots [signed qty, fill price], oldest first, all the same sign
        self._perp_lots: dict[str, list[list[float]]] = {}
        self._perp_symbols: set[str] = set()  # symbols seen with a PERP instrument

    def _fork(self) -> "PerDisposalTax | None":
        """A copy whose perp fills leave this model's books untouched (BrokerSim previews tax on
        it); None for a subclass, whose own state a copy would share.

        _perp_symbols is shared: only accepted fills are previewed, so this model adds them too."""
        if type(self) is not PerDisposalTax:
            return None
        twin = copy.copy(self)
        twin._held = dict(self._held)
        twin._perp_lots = {s: [lot[:] for lot in book] for s, book in self._perp_lots.items()}
        return twin

    @property
    def effective_rate(self) -> float:
        return self._rate * (1.0 + self._surcharge)

    @property
    def tax_year(self) -> TaxYear:
        return self._tax_year

    def _hold(
        self, year: int, symbol: str, ts: datetime, gross: float, rate: float
    ) -> list[TaxEvent]:
        held = rate * gross
        if held <= 0.0:
            return []
        key = (year, symbol)
        self._held[key] = self._held.get(key, 0.0) + held
        return [TaxEvent(ts, symbol, "withheld", gross, held, year)]

    def on_fill(self, fill: Fill, lots: LotBook, inst: Instrument) -> list[TaxEvent]:
        _check_price_fee(fill.price, fill.fee)
        if inst.kind is InstrumentKind.PERP:
            return self._perp_fill(fill, inst)
        if fill.side is Side.BUY:
            unit = fill.price + (fill.fee / fill.qty if self._fees_deductible else 0.0)
            lots.add(fill.symbol, fill.qty, unit, fill.ts)
            return []
        gross = fill.qty * fill.price
        gain = lots.remove(fill.symbol, fill.qty, fill.price, fill.ts)
        if self._fees_deductible:
            gain -= fill.fee
        year = self._tax_year.year_of(fill.ts)
        events = [
            TaxEvent(
                fill.ts,
                fill.symbol,
                "disposal",
                gain,
                self.effective_rate * max(gain, 0.0),
                year,
            )
        ]
        return events + self._hold(year, fill.symbol, fill.ts, gross, self._withholding_rate)

    def _perp_fill(self, fill: Fill, inst: Instrument) -> list[TaxEvent]:
        self._perp_symbols.add(fill.symbol)
        book = self._perp_lots.setdefault(fill.symbol, [])
        held = math.fsum(abs(q) for q, _ in book)
        sign = 1.0 if fill.side is Side.BUY else -1.0
        if not book or book[0][0] * sign > 0.0:
            book.append([sign * fill.qty, fill.price])
            return []
        tol = close_tolerance(held, inst.qty_step)
        closing = min(fill.qty, held)
        if held - closing <= tol:
            closing = held  # an almost-full close is a full close
        gain = _consume(book, closing, fill.price, tol)
        opening = fill.qty - closing
        if opening > tol:
            book.append([sign * opening, fill.price])
        if self._fees_deductible:
            gain -= fill.fee * closing / fill.qty
        year = self._tax_year.year_of(fill.ts)
        event = TaxEvent(
            fill.ts, fill.symbol, "disposal", gain, self.effective_rate * max(gain, 0.0), year
        )
        held = self._hold(
            year, fill.symbol, fill.ts, closing * fill.price, self._perp_withholding_rate
        )
        return [event, *held]

    def on_funding(self, symbol: str, ts: datetime, amount: float) -> list[TaxEvent]:
        if not self._funding_taxable or not (math.isfinite(amount) and amount > 0.0):
            return []
        return [
            TaxEvent(
                ts,
                symbol,
                "funding",
                amount,
                self.effective_rate * amount,
                self._tax_year.year_of(ts),
            )
        ]

    def on_liquidation(self, symbol: str, ts: datetime, qty: float, price: float) -> list[TaxEvent]:
        if not (math.isfinite(price) and price >= 0.0):
            raise InvariantError(f"liquidation price must be finite and >= 0, got {price!r}")
        book = self._perp_lots.get(symbol)
        if not book:
            return []
        closing = math.fsum(abs(q) for q, _ in book)
        gain = _consume(book, closing, price, closing)
        year = self._tax_year.year_of(ts)
        event = TaxEvent(ts, symbol, "disposal", gain, self.effective_rate * max(gain, 0.0), year)
        return [
            event,
            *self._hold(year, symbol, ts, closing * price, self._perp_withholding_rate),
        ]

    def on_period_end(self, ts: datetime) -> list[TaxEvent]:
        now = ensure_utc(ts, "on_period_end ts")
        due = sorted(
            k for k, v in self._held.items() if v > 0.0 and self._tax_year.end_of(k[0]) <= now
        )
        events: list[TaxEvent] = []
        for key in due:
            amount = self._held.pop(key)
            events.append(TaxEvent(now, key[1], "withholding_released", amount, -amount, key[0]))
        return events

    def withheld_held(self) -> float:
        return math.fsum(self._held.values())

    def sale_withholding(
        self,
        symbol: str,
        qty: float,
        price: float,
        fee: float,
        lots: LotBook,
        skip_qty: float = 0.0,
    ) -> float:
        _check_price_fee(price, fee)
        gross = qty * price
        if symbol in self._perp_symbols:
            # Perp: gain against the start-of-step book; beyond it the gain is 0 (those lots
            # were opened and closed at the same open).
            gain = _peek_gain(self._perp_lots.get(symbol, []), qty, price, skip_qty)
            if self._fees_deductible:
                gain -= fee
            return self.effective_rate * max(gain, 0.0) + self._perp_withholding_rate * gross
        gain = gross - lots.peek_cost(symbol, qty, skip_qty)
        if self._fees_deductible:
            gain -= fee
        return self.effective_rate * max(gain, 0.0) + self._withholding_rate * gross

    def _spot_deferred(self, symbol: str, qty: float, price: float, lots: LotBook) -> float:
        gain = qty * price - lots.peek_cost(symbol, qty)
        return self.effective_rate * max(gain, 0.0)  # the hypothetical close has fee 0

    def deferred_tax(self, positions: Mapping[str, tuple[float, float]], lots: LotBook) -> float:
        """Per-symbol sum of rate x max(gain, 0) of closing every position; no offset."""
        parts: list[float] = []
        for symbol, (qty, price) in sorted(positions.items()):
            _check_price_fee(price, 0.0)
            if qty == 0.0:
                continue
            if symbol in self._perp_symbols:
                gain = _peek_gain(self._perp_lots.get(symbol, []), abs(qty), price, 0.0)
                parts.append(self.effective_rate * max(gain, 0.0))
            else:
                parts.append(self._spot_deferred(symbol, qty, price, lots))
        return math.fsum(parts)


class YearlyNetTax:
    """Sensitivity model: spot as `PerDisposalTax`, perp P&L netted per tax year.

    Invariants: rate, surcharge, withholding_rate finite in [0, 1), carry_forward_years an
    int >= 0. Spot instruments are taxed exactly as PerDisposalTax (rate, surcharge,
    withholding_rate). For a perp, the net of a tax year is realised P&L of every close and
    liquidation, from the position's average entry as the portfolio credits the wallet, +
    funding received - funding paid - fees (always deducted). Every perp fill, funding record
    and liquidation emits one `business_accrual` TaxEvent (symbol "PERP"), even when nothing
    changes, whose tax is the change in liability(year) = rate x (1 + surcharge) x
    max(net(year) - carry(year), 0); it may be negative inside a year, and the cumulative tax
    of a year is never negative. carry(year) is the sum of unused losses of the
    `carry_forward_years` years before the year; a year's negative net is a loss, its positive
    net consumes losses oldest first, older losses expire. Perp losses never offset spot gains
    and spot losses never offset perp profit. No perp withholding. The carry is derived from
    the per-year nets whenever it is needed. Stateful: one instance per run.
    """

    def __init__(
        self,
        rate: float,
        surcharge: float = 0.0,
        withholding_rate: float = 0.0,
        *,
        carry_forward_years: int,
        tax_year: TaxYear | None = None,
    ) -> None:
        if (
            isinstance(carry_forward_years, bool)
            or not isinstance(carry_forward_years, int)  # pyright: ignore[reportUnnecessaryIsInstance]
            or carry_forward_years < 0
        ):
            raise ConfigError(
                f"YearlyNetTax carry_forward_years must be an int >= 0, got {carry_forward_years!r}"
            )
        self._flat = PerDisposalTax(
            rate, surcharge, withholding_rate, tax_year=tax_year
        )  # validates the three rates
        self._tax_year = tax_year or TaxYear()
        self._carry_years = carry_forward_years
        self._perp_pos: dict[str, list[float]] = {}  # symbol -> [signed qty, average entry]
        self._perp_symbols: set[str] = set()
        self._net: dict[int, float] = {}  # tax year -> perp net
        self._liability: dict[int, float] = {}  # tax year -> liability accrued so far
        self._current_fy: int | None = None  # tax year of the latest perp accrual

    def _fork(self) -> "YearlyNetTax | None":
        """As PerDisposalTax._fork; spot state is shared, perp fills never touch it."""
        if type(self) is not YearlyNetTax:
            return None
        twin = copy.copy(self)
        twin._perp_pos = {s: pos[:] for s, pos in self._perp_pos.items()}
        twin._net = dict(self._net)
        twin._liability = dict(self._liability)
        return twin

    @property
    def effective_rate(self) -> float:
        return self._flat.effective_rate

    @property
    def tax_year(self) -> TaxYear:
        return self._tax_year

    def withheld_held(self) -> float:
        return self._flat.withheld_held()

    def _carry_available(self, fy: int) -> float:
        """Unused losses of the `carry_forward_years` years before `fy`, from the nets."""
        losses: dict[int, float] = {}
        for year in sorted(y for y in self._net if y < fy):
            net = self._net[year]
            if net < 0.0:
                losses[year] = -net
                continue
            need = net
            for loss_year in sorted(losses):
                if need <= 0.0:
                    break
                if loss_year < year - self._carry_years:
                    continue  # expired before this year
                used = min(losses[loss_year], need)
                losses[loss_year] -= used
                need -= used
        return math.fsum(v for y, v in losses.items() if fy - self._carry_years <= y)

    def _accrue(self, ts: datetime, delta_net: float) -> list[TaxEvent]:
        """Add `delta_net` to the net of ts's tax year and emit the change in that year's liability.

        Events must arrive in tax-year order (the engine guarantees it): a later year's liability
        already accrued is not re-accrued when an earlier year changes. A zero change still
        emits an event."""
        fy = self._tax_year.year_of(ts)
        self._current_fy = fy
        net = self._net.get(fy, 0.0) + delta_net
        self._net[fy] = net
        taxable = max(net - self._carry_available(fy), 0.0)
        liability = self.effective_rate * taxable
        delta_tax = liability - self._liability.get(fy, 0.0)
        self._liability[fy] = liability
        return [TaxEvent(ts, MODEL_PERP_SYMBOL, "business_accrual", delta_net, delta_tax, fy)]

    def on_fill(self, fill: Fill, lots: LotBook, inst: Instrument) -> list[TaxEvent]:
        if inst.kind is not InstrumentKind.PERP:
            return self._flat.on_fill(fill, lots, inst)
        _check_price_fee(fill.price, fill.fee)
        self._perp_symbols.add(fill.symbol)
        pos = self._perp_pos.setdefault(fill.symbol, [0.0, 0.0])  # [signed qty, average entry]
        held = pos[0]
        closing, opening = split_close(held, fill.side, fill.qty)
        tol = close_tolerance(held, inst.qty_step)
        if closing > 0.0 and opening <= tol:
            opening = 0.0  # an oversell within tolerance is not a dust flip
        gain = 0.0
        new_qty, new_avg = held, pos[1]
        if closing > 0.0:
            sgn = 1.0 if held > 0.0 else -1.0
            gain = closing * sgn * (fill.price - pos[1])  # average entry, as the portfolio
            if abs(held) - closing <= tol:
                new_qty, new_avg = 0.0, 0.0
            else:
                new_qty = held - sgn * closing
        if opening > 0.0:
            old_abs = abs(new_qty)
            new_avg = (old_abs * new_avg + opening * fill.price) / (old_abs + opening)
            new_qty += opening if fill.side is Side.BUY else -opening
        pos[0], pos[1] = new_qty, new_avg
        return self._accrue(fill.ts, gain - fill.fee)

    def on_funding(self, symbol: str, ts: datetime, amount: float) -> list[TaxEvent]:
        if not math.isfinite(amount):
            return []
        return self._accrue(ts, amount)

    def on_liquidation(self, symbol: str, ts: datetime, qty: float, price: float) -> list[TaxEvent]:
        if not (math.isfinite(price) and price >= 0.0):
            raise InvariantError(f"liquidation price must be finite and >= 0, got {price!r}")
        pos = self._perp_pos.get(symbol)
        if pos is None or pos[0] == 0.0:
            return []
        gain = pos[0] * (price - pos[1])  # the whole position at the bankruptcy price
        pos[0], pos[1] = 0.0, 0.0
        return self._accrue(ts, gain)

    def on_period_end(self, ts: datetime) -> list[TaxEvent]:
        # Perp carry is derived from the per-year nets; only spot withholding needs a release.
        # A new tax year starts: the hypothetical close uses its carry window.
        now_fy = self._tax_year.year_of(ensure_utc(ts, "on_period_end ts"))
        if self._current_fy is not None and now_fy > self._current_fy:
            self._current_fy = now_fy
        return self._flat.on_period_end(ts)

    def sale_withholding(
        self,
        symbol: str,
        qty: float,
        price: float,
        fee: float,
        lots: LotBook,
        skip_qty: float = 0.0,
    ) -> float:
        if symbol in self._perp_symbols:
            _check_price_fee(price, fee)
            return 0.0  # no perp withholding
        return self._flat.sale_withholding(symbol, qty, price, fee, lots, skip_qty)

    def deferred_tax(self, positions: Mapping[str, tuple[float, float]], lots: LotBook) -> float:
        """Spot as PerDisposalTax; perps: liability(net + U, carry) - liability(net, carry), >= 0.

        U is the unrealised gain of every open perp at its price (fee 0); net and carry are the
        current tax year's perp net so far and the losses still available to it."""
        spot = {s: p for s, p in positions.items() if s not in self._perp_symbols}
        spot_tax = self._flat.deferred_tax(spot, lots)
        unrealised: list[float] = []
        for symbol, (qty, price) in sorted(positions.items()):
            pos = self._perp_pos.get(symbol)
            if symbol not in self._perp_symbols or qty == 0.0 or pos is None or pos[0] == 0.0:
                continue
            _check_price_fee(price, 0.0)
            unrealised.append(pos[0] * (price - pos[1]))
        fy = self._current_fy
        if fy is None or not unrealised:
            return spot_tax
        net = self._net.get(fy, 0.0)
        carry = self._carry_available(fy)
        u = math.fsum(unrealised)
        before = max(net - carry, 0.0)
        after = max(net + u - carry, 0.0)
        return spot_tax + self.effective_rate * max(after - before, 0.0)


def _consume(book: list[list[float]], qty: float, price: float, tol: float) -> float:
    """Remove `qty` from the oldest lots of a signed book; return the gain at `price`.

    gain = sum((price - lot price) * q * d), d = +1 for a long lot, -1 for a short one.
    Remainders of a lot of at most `tol` are dropped."""
    gain = 0.0
    need = qty
    while book and need > 0.0:
        lot = book[0]
        d = 1.0 if lot[0] > 0.0 else -1.0
        take = min(abs(lot[0]), need)
        gain += (price - lot[1]) * take * d
        need -= take
        left = abs(lot[0]) - take
        if left <= tol:
            book.pop(0)
        else:
            lot[0] = d * left
    return gain


def _peek_gain(book: Sequence[Sequence[float]], qty: float, price: float, skip: float) -> float:
    """Gain of closing `qty` after skipping `skip` from the front; excess over the lots is 0."""
    gain = 0.0
    to_skip = skip
    need = qty
    for lot_qty, lot_price in book:
        if need <= 0.0:
            break
        avail = abs(lot_qty)
        if to_skip >= avail:
            to_skip -= avail
            continue
        avail -= to_skip
        to_skip = 0.0
        take = min(avail, need)
        gain += (price - lot_price) * take * (1.0 if lot_qty > 0.0 else -1.0)
        need -= take
    return gain


class _CheckedPlugin:
    """Forwards to a plugin tax model and rejects any malformed output, naming the target.

    Invariants: sale_withholding is a finite float >= 0; every event is a TaxEvent with finite
    fields, tax >= 0 for disposal, funding and withheld, tax <= 0 for withholding_released, any
    sign for business_accrual, and tax_year an int (not a bool) or None; a kind from an older
    release is a ConfigError naming the new kind; otherwise ConfigError naming the plugin
    target. Events pass through unchanged; `_label_tax_year` gives an untagged one the year of the
    plugin's optional `tax_year: TaxYear` attribute, else its calendar year in UTC, for the
    record only (the engine matches a withholding shortfall to its release on the plugin's own
    labels, as before).
    """

    def __init__(self, target: str, inner: TaxModel) -> None:
        self._target = target
        self._inner = inner

    def _bad(self, what: str) -> ConfigError:
        return ConfigError(f"tax plugin {self._target!r}: {what}")

    def _call(self, name: str, run: Callable[[], list[TaxEvent]]) -> list[TaxEvent]:
        try:
            raw = cast("object", run())
        except Exception as exc:
            raise self._bad(f"{name} raised {exc!r}") from exc
        return self._events(name, raw)

    def _events(self, name: str, raw: object) -> list[TaxEvent]:
        if not isinstance(raw, list):
            raise self._bad(f"{name} must return a list, got {type(raw).__name__}")
        out: list[TaxEvent] = []
        for item in cast("list[object]", raw):
            if not isinstance(item, TaxEvent):
                raise self._bad(f"{name} returned a non-TaxEvent {item!r}")
            if not (math.isfinite(item.taxable_amount) and math.isfinite(item.tax)):
                raise self._bad(f"{name} returned a non-finite event {item!r}")
            kind = cast("str", item.kind)
            if kind in RENAMED_EVENT_KINDS:
                raise self._bad(
                    f"{name} returned the event kind {kind!r}; "
                    f"it is now {RENAMED_EVENT_KINDS[kind]!r}"
                )
            if kind not in _KINDS:
                raise self._bad(f"{name} returned an unknown event kind {kind!r}")
            if item.kind in ("disposal", "funding", "withheld") and item.tax < 0.0:
                raise self._bad(f"{name} returned a negative {item.kind} tax {item.tax!r}")
            if item.kind == "withholding_released" and item.tax > 0.0:
                raise self._bad(f"{name} returned a positive withholding_released tax {item.tax!r}")
            year = cast("object", item.tax_year)
            if year is not None and (isinstance(year, bool) or not isinstance(year, int)):
                raise self._bad(f"{name} returned a non-int tax year {year!r}")
            out.append(item)
        return out

    @property
    def declared_tax_year(self) -> TaxYear | None:
        """The plugin's own `tax_year` attribute, when it has one."""
        declared = cast("object", getattr(self._inner, "tax_year", None))
        return declared if isinstance(declared, TaxYear) else None

    def year_of(self, ts: datetime) -> int:
        declared = self.declared_tax_year
        return ts.year if declared is None else declared.year_of(ts)  # TaxEvent.ts is UTC

    def on_fill(self, fill: Fill, lots: LotBook, inst: Instrument) -> list[TaxEvent]:
        return self._call("on_fill", lambda: self._inner.on_fill(fill, lots, inst))

    def on_funding(self, symbol: str, ts: datetime, amount: float) -> list[TaxEvent]:
        return self._call("on_funding", lambda: self._inner.on_funding(symbol, ts, amount))

    def on_liquidation(self, symbol: str, ts: datetime, qty: float, price: float) -> list[TaxEvent]:
        inner = cast("object", getattr(self._inner, "on_liquidation", None))
        if not callable(inner):
            raise self._bad("has no callable on_liquidation (required on a perp run)")
        call = cast("Callable[[str, datetime, float, float], list[TaxEvent]]", inner)
        return self._call("on_liquidation", lambda: call(symbol, ts, qty, price))

    def deferred_tax(self, positions: Mapping[str, tuple[float, float]], lots: LotBook) -> float:
        inner = cast("object", getattr(self._inner, "deferred_tax", None))
        if not callable(inner):
            raise self._bad("has no callable deferred_tax (add it or set close_at_end = true)")
        call = cast("Callable[[Mapping[str, tuple[float, float]], LotBook], object]", inner)
        try:
            raw = call(positions, lots)
        except Exception as exc:
            raise self._bad(f"deferred_tax raised {exc!r}") from exc
        if (
            isinstance(raw, bool)
            or not isinstance(raw, int | float)
            or not math.isfinite(raw)
            or raw < 0.0
        ):
            raise self._bad(f"deferred_tax must be a finite number >= 0, got {raw!r}")
        return float(raw)

    def has_deferred_tax(self) -> bool:
        return callable(getattr(self._inner, "deferred_tax", None))

    def has_on_liquidation(self) -> bool:
        return callable(getattr(self._inner, "on_liquidation", None))

    def on_period_end(self, ts: datetime) -> list[TaxEvent]:
        return self._call("on_period_end", lambda: self._inner.on_period_end(ts))

    def sale_withholding(
        self,
        symbol: str,
        qty: float,
        price: float,
        fee: float,
        lots: LotBook,
        skip_qty: float = 0.0,
    ) -> float:
        try:
            raw = cast(
                "object", self._inner.sale_withholding(symbol, qty, price, fee, lots, skip_qty)
            )
        except Exception as exc:
            raise self._bad(f"sale_withholding raised {exc!r}") from exc
        if (
            isinstance(raw, bool)
            or not isinstance(raw, int | float)
            or not math.isfinite(raw)
            or raw < 0.0
        ):
            raise self._bad(f"sale_withholding must be a finite number >= 0, got {raw!r}")
        return float(raw)


def load_tax_plugin(target: str, params: Mapping[str, object]) -> TaxModel:
    """Build a tax model from `package.module:factory`, calling factory(**params).

    Invariants: the module comes from importlib.import_module (sys.path is not changed); every
    failure, and a result without callable on_fill, on_funding, on_period_end and
    sale_withholding, raises ConfigError naming the target. Each call builds a fresh instance,
    wrapped so that malformed runtime output also raises ConfigError naming the target.
    """
    if not re.match(TAX_TARGET_PATTERN, target):
        raise ConfigError(f"tax plugin {target!r}: target must look like 'package.module:factory'")
    module_name, attr = target.split(":")
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise ConfigError(f"tax plugin {target!r}: cannot import {module_name!r}: {exc!r}") from exc
    factory = getattr(module, attr, None)
    if not callable(factory):
        raise ConfigError(f"tax plugin {target!r}: {attr!r} is missing or not callable")
    try:
        model: object = factory(**params)
    except Exception as exc:
        raise ConfigError(f"tax plugin {target!r}: factory raised {exc!r}") from exc
    for name in _PLUGIN_METHODS:
        if not callable(getattr(model, name, None)):
            raise ConfigError(f"tax plugin {target!r}: result has no callable {name}")
    return _CheckedPlugin(target, cast("TaxModel", model))


def _check_perp_plugin(model: TaxModel) -> None:  # pyright: ignore[reportUnusedFunction]
    """ConfigError naming the target when a plugin tax model cannot run on perps.

    A perp run needs a callable on_liquidation; built-in models pass."""
    if isinstance(model, _CheckedPlugin) and not model.has_on_liquidation():
        raise model._bad("has no callable on_liquidation (required on a perp run)")  # pyright: ignore[reportPrivateUsage]


def _declared_tax_year(model: TaxModel) -> TaxYear | None:  # pyright: ignore[reportUnusedFunction]
    """The `tax_year` a plugin model declares, or None (built-in models are read from config)."""
    return model.declared_tax_year if isinstance(model, _CheckedPlugin) else None


def _label_tax_year(model: TaxModel, event: TaxEvent) -> TaxEvent:  # pyright: ignore[reportUnusedFunction]
    """`event` with a tax year for the record: a plugin's untagged event gets its year from the
    plugin's `tax_year` (else the UTC calendar year). Everything else is returned as is."""
    if event.tax_year is None and isinstance(model, _CheckedPlugin):
        return replace(event, tax_year=model.year_of(event.ts))
    return event
