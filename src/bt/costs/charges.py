"""Charge schedules and the charge model: dated charge rows turned into per-fill, per-order and
end-of-day `ChargeLine`s.

A row is one `[[charges]]` table of a pack's `charges.toml`. Amounts are positive costs in the
row's base currency and are never rounded. Which rows apply is decided by the fill's trading day
(`FillContext.day`, given by the caller); nothing here looks at later data than the fills it is
given, and a fill is charged at the non-intraday rate until the day ends (see `on_day_end`).
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from typing import Final, Literal, cast

from bt.core.clock import ensure_utc
from bt.core.errors import ConfigError, InvariantError
from bt.core.types import InstrumentKind, Side

__all__ = [
    "ChargeLedger",
    "ChargeLine",
    "ChargeModel",
    "ChargeOrigin",
    "ChargeQuote",
    "ChargeRow",
    "ChargeSchedule",
    "FillContext",
    "Stage",
    "parse_charge_rows",
]

Stage = Literal["fill", "order", "day", "intraday"]
ChargeOrigin = Literal["pack", "profile", "config"]
RowSide = Literal["buy", "sell", "both"]
RowOn = Literal["notional", "per_order", "per_security_sold_per_day", "charges"]

_KEYS: Final = frozenset(
    {
        "name",
        "applies_to",
        "side",
        "on",
        "rate",
        "amount",
        "of",
        "min",
        "max",
        "intraday",
        "effective_from",
        "effective_to",
        "source",
    }
)
_REQUIRED: Final = ("name", "applies_to", "side", "on", "effective_from")
_KINDS: Final = frozenset(k.value for k in InstrumentKind)
_SIDES: Final = frozenset({"buy", "sell", "both"})
_ONS: Final = frozenset({"notional", "per_order", "per_security_sold_per_day", "charges"})
_OPTION_ONS: Final = frozenset({"premium", "exercise_value"})
_ORIGINS: Final = frozenset({"pack", "profile", "config"})
_ZERO: Final = 1e-9  # a line smaller than this is float residue, not a charge


def _label(index: int, name: object) -> str:
    return f"charges[{index}] ({name})" if isinstance(name, str) and name else f"charges[{index}]"


@dataclass(frozen=True, slots=True)
class ChargeRow:
    """One validated charge row.

    Invariants (checked on construction, `ConfigError` naming the row otherwise): `applies_to`
    is `("*",)` or distinct instrument kinds; exactly one of `rate` (`0 <= rate < 1`) and
    `amount` (`>= 0`), both finite; `notional` and `charges` rows have a rate, `per_order` and
    `per_security_sold_per_day` rows an amount; `of` is non-empty exactly for `charges` rows;
    `min`/`max` (`0 <= min <= max`) only on `notional` rows;
    `intraday` (`None` means any) is only set on `notional` rows; `per_security_sold_per_day`
    rows have side `sell` or `both`; `effective_to >= effective_from`; a `pack` row has a
    `source`. `index` is the row's position in its table and is used in messages.
    """

    index: int
    name: str
    applies_to: tuple[str, ...]
    side: RowSide
    on: RowOn
    effective_from: date
    origin: ChargeOrigin
    rate: float | None = None
    amount: float | None = None
    of: tuple[str, ...] = ()
    min: float | None = None
    max: float | None = None
    intraday: bool | None = None
    effective_to: date | None = None
    source: str | None = None

    def __post_init__(self) -> None:
        lab = _label(self.index, self.name)

        def bad(msg: str) -> ConfigError:
            return ConfigError(f"{lab}: {msg}")

        if not self.name:
            raise bad("name must be a non-empty string")
        if not self.applies_to or (
            self.applies_to != ("*",)
            and (
                len(set(self.applies_to)) != len(self.applies_to)
                or not set(self.applies_to) <= _KINDS
            )
        ):
            raise bad(f"applies_to must be ['*'] or distinct kinds from {sorted(_KINDS)}")
        if self.side not in _SIDES:
            raise bad("side must be buy, sell or both")
        if self.on not in _ONS:
            raise bad(f"on must be one of {sorted(_ONS)}")
        if (self.rate is None) == (self.amount is None):
            raise bad("exactly one of rate and amount is required")
        if self.rate is not None and not (math.isfinite(self.rate) and 0 <= self.rate < 1):
            raise bad(f"rate must satisfy 0 <= rate < 1, got {self.rate}")
        if self.amount is not None and not (math.isfinite(self.amount) and self.amount >= 0):
            raise bad(f"amount must be >= 0, got {self.amount}")
        needs_rate = self.on in ("notional", "charges")
        if needs_rate and self.rate is None:
            raise bad(f"on = {self.on!r} needs a rate")
        if not needs_rate and self.amount is None:
            raise bad(f"on = {self.on!r} needs an amount")
        if (self.on == "charges") != bool(self.of):
            raise bad("of is required with on = 'charges' and forbidden otherwise")
        if self.min is not None or self.max is not None:
            if self.on != "notional":
                raise bad("min and max need on = 'notional'")
            lo, hi = self.min, self.max
            if (lo is not None and not (math.isfinite(lo) and lo >= 0)) or (
                hi is not None and not (math.isfinite(hi) and hi >= 0)
            ):
                raise bad("min and max must be finite and >= 0")
            if lo is not None and hi is not None and lo > hi:
                raise bad(f"min {lo} is above max {hi}")
        if self.intraday is not None and self.on != "notional":
            raise bad("intraday needs on = 'notional' (it is not known at this charge's stage)")
        if self.on == "per_security_sold_per_day" and self.side == "buy":
            raise bad("per_security_sold_per_day charges sells; side must be sell or both")
        if self.effective_to is not None and self.effective_to < self.effective_from:
            raise bad("effective_to is before effective_from")
        if self.origin not in _ORIGINS:
            raise bad(f"origin must be one of {sorted(_ORIGINS)}")
        if self.origin == "pack" and not self.source:
            raise bad("source is required in a pack")

    @property
    def label(self) -> str:
        """`charges[3] (brokerage)`, for messages."""
        return _label(self.index, self.name)


@dataclass(frozen=True, slots=True)
class FillContext:
    """A fill as the charge model sees it. Invariants: `ts` is UTC-aware; `qty` and `price` are
    finite and positive. `day` is the trading day, chosen by the caller."""

    order_id: str
    symbol: str
    kind: InstrumentKind
    side: Side
    qty: float
    price: float
    ts: datetime
    day: date

    def __post_init__(self) -> None:
        ensure_utc(self.ts, "FillContext.ts")
        if not (math.isfinite(self.qty) and self.qty > 0):
            raise InvariantError(f"FillContext {self.order_id}: qty must be > 0, got {self.qty}")
        if not (math.isfinite(self.price) and self.price > 0):
            raise InvariantError(
                f"FillContext {self.order_id}: price must be > 0, got {self.price}"
            )


@dataclass(frozen=True, slots=True)
class ChargeLine:
    """One charge on one fill, order or day. `amount` is in the base currency, positive for a
    cost; true-up lines (`stage="intraday"`) and charges on them may be negative."""

    name: str
    amount: float
    origin: ChargeOrigin
    stage: Stage
    symbol: str
    order_id: str | None
    day: date


# --- parsing ---------------------------------------------------------------------------------


def _seq(v: object) -> Sequence[object] | None:
    if isinstance(v, str | bytes | Mapping) or not isinstance(v, Sequence):
        return None
    return cast("Sequence[object]", v)


def _num(v: object) -> float | None:
    if isinstance(v, bool) or not isinstance(v, int | float):
        return None
    return float(v)


def _parse_row(raw: object, index: int, origin: ChargeOrigin) -> ChargeRow:
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{_label(index, None)}: must be a table")
    d = cast("Mapping[object, object]", raw)
    lab = _label(index, d.get("name"))

    def bad(msg: str) -> ConfigError:
        return ConfigError(f"{lab}: {msg}")

    unknown = sorted(str(k) for k in d if k not in _KEYS)
    if unknown:
        raise bad(f"unknown key(s) {unknown}")
    missing = [k for k in _REQUIRED if k not in d]
    if missing:
        raise bad(f"missing {missing}")

    def text(key: str) -> str:
        v = d[key]
        if not isinstance(v, str):
            raise bad(f"{key} must be a string")
        return v

    def strs(key: str) -> tuple[str, ...]:
        v = _seq(d[key])
        if v is None or not all(isinstance(x, str) for x in v):
            raise bad(f"{key} must be a list of strings")
        return tuple(cast("Sequence[str]", v))

    def number(key: str) -> float | None:
        if key not in d:
            return None
        try:
            v = _num(d[key])
        except OverflowError:  # an int too large for a float
            raise bad(f"{key} is too large to be a number") from None
        if v is None:
            raise bad(f"{key} must be a number")
        return v

    def day(key: str, required: bool) -> date | None:
        if key not in d and not required:
            return None
        v = d[key]
        if type(v) is not date:  # a TOML datetime or time is not a date
            raise bad(f"{key} must be a TOML date (2025-04-01)")
        return v

    on = text("on")
    if on in _OPTION_ONS:
        raise bad(f"on = {on!r} needs options, roadmap 2.6")
    if "of" in d and on != "charges":
        raise bad("of is forbidden unless on = 'charges'")
    side, intraday = text("side"), d.get("intraday", "any")
    if intraday not in ("any", True, False) or (
        not isinstance(intraday, bool) and intraday != "any"
    ):
        raise bad("intraday must be 'any', true or false")
    source = d.get("source")
    if "source" in d and not isinstance(source, str):
        raise bad("source must be a string")
    effective_from = day("effective_from", True)
    assert effective_from is not None  # required above
    return ChargeRow(
        index=index,
        name=text("name"),
        applies_to=strs("applies_to"),
        side=cast("RowSide", side),
        on=cast("RowOn", on),
        effective_from=effective_from,
        origin=origin,
        rate=number("rate"),
        amount=number("amount"),
        of=strs("of") if "of" in d else (),
        min=number("min"),
        max=number("max"),
        intraday=None if intraday == "any" else bool(intraday),
        effective_to=day("effective_to", False),
        source=source if isinstance(source, str) else None,
    )


def parse_charge_rows(raw: object, origin: ChargeOrigin) -> tuple[ChargeRow, ...]:
    """Validate the `[[charges]]` array of a TOML file; `ConfigError` names the bad row."""
    if origin not in _ORIGINS:
        raise ConfigError(f"charges: unknown origin {origin!r}")
    items = _seq(raw)
    if items is None:
        raise ConfigError("charges must be an array of tables")
    rows: list[ChargeRow] = []
    for i, item in enumerate(items):
        try:
            rows.append(_parse_row(item, i, origin))
        except ConfigError:
            raise
        except (TypeError, ValueError) as exc:  # a value the checks above did not anticipate
            raise ConfigError(f"{_label(i, None)}: {exc}") from exc
    return tuple(rows)


# --- schedule --------------------------------------------------------------------------------


def _overlap(a: ChargeRow, b: ChargeRow) -> bool:
    kinds = (
        "*" in a.applies_to or "*" in b.applies_to or bool(set(a.applies_to) & set(b.applies_to))
    )
    sides = "both" in (a.side, b.side) or a.side == b.side
    intra = a.intraday is None or b.intraday is None or a.intraday == b.intraday
    a_end, b_end = a.effective_to or date.max, b.effective_to or date.max
    dates = a.effective_from <= b_end and b.effective_from <= a_end
    return kinds and sides and intra and dates


class ChargeSchedule:
    """The charge rows of one run, in order.

    Invariants: rows with the same name never overlap in kind, side, intraday and dates; every
    name in a `charges` row's `of` is the name of a row that is not itself a `charges` row (one
    level only). Violations are a `ConfigError` naming the rows.
    """

    def __init__(self, rows: Sequence[ChargeRow]) -> None:
        self._rows = tuple(rows)
        for i, a in enumerate(self._rows):
            for b in self._rows[i + 1 :]:
                if a.name == b.name and _overlap(a, b):
                    raise ConfigError(f"{a.label} and {b.label} overlap")
        plain = {r.name for r in self._rows if r.on != "charges"}
        taxes = {r.name for r in self._rows if r.on == "charges"}
        for r in self._rows:
            for n in r.of:
                if n in taxes:
                    raise ConfigError(
                        f"{r.label}: of names {n!r}, which is itself a charges row ({r.origin} row)"
                    )
                if n not in plain:
                    raise ConfigError(
                        f"{r.label}: of names {n!r}, which is not a row ({r.origin} row)"
                    )

    @property
    def rows(self) -> tuple[ChargeRow, ...]:
        return self._rows

    def in_force(self, day: date) -> tuple[ChargeRow, ...]:
        """Rows with `effective_from <= day <= effective_to` (inclusive; open-ended if unset)."""
        return tuple(
            r
            for r in self._rows
            if r.effective_from <= day and (r.effective_to is None or day <= r.effective_to)
        )

    def reserve(self, day: date, kind: InstrumentKind, side: Side, notional: float) -> float:
        """A sizing estimate of the charges of a fresh order of this notional with no other fill
        of its symbol that day: per name, the largest `clamp(rate * notional, min, max)` over the
        name's `notional` rows in force (any, true or false), plus its `per_order` amounts, plus
        its `per_security_sold_per_day` amounts (sells only), each name times
        `1 + the rates of the charges rows in force that name it and hit this kind and side`.

        At least the `fee + charges` that `ChargeLedger.quote` gives that first fill. Not a safety
        bound: a true-up after an opposite-side fill the same day can exceed it, and the cash
        check at that later fill rejects the fill if it cannot pay.
        """
        if not (math.isfinite(notional) and notional >= 0):
            raise InvariantError(f"reserve: notional must be finite and >= 0, got {notional}")
        rows = [r for r in self.in_force(day) if _hit(r, kind, side)]
        per_name: dict[str, float] = {}
        biggest: dict[str, float] = {}
        for r in rows:
            if r.on == "notional" and r.rate is not None:
                amt = _clamp(r.rate * notional, r.min, r.max)
                biggest[r.name] = max(biggest.get(r.name, amt), amt)
            elif r.on == "per_order" and r.amount is not None:
                per_name[r.name] = per_name.get(r.name, 0.0) + r.amount
            elif r.on == "per_security_sold_per_day" and r.amount is not None:
                if side is Side.SELL:
                    per_name[r.name] = per_name.get(r.name, 0.0) + r.amount
        for name, amt in biggest.items():
            per_name[name] = per_name.get(name, 0.0) + amt
        tax_rate = {
            name: sum(r.rate or 0.0 for r in rows if r.on == "charges" and name in r.of)
            for name in per_name
        }
        return sum(amt * (1.0 + tax_rate[name]) for name, amt in per_name.items())


# --- model -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Base:
    """A line plus the kind and side it was charged on, so `charges` rows can match it."""

    line: ChargeLine
    kind: InstrumentKind
    side: Side


def _hit(r: ChargeRow, kind: InstrumentKind, side: Side) -> bool:
    return ("*" in r.applies_to or kind.value in r.applies_to) and r.side in (side.value, "both")


def _line(
    r: ChargeRow, amount: float, stage: Stage, symbol: str, order_id: str | None, day: date
) -> ChargeLine:
    return ChargeLine(r.name, amount, r.origin, stage, symbol, order_id, day)


def _on_charges(rows: Sequence[ChargeRow], bases: Sequence[_Base]) -> list[ChargeLine]:
    """`charges` rows on the lines of one stage, per (symbol, order, day, kind, side, stage)."""
    groups: dict[tuple[object, ...], list[_Base]] = {}
    for b in bases:
        ln = b.line
        groups.setdefault((ln.symbol, ln.order_id, ln.day, b.kind, b.side, ln.stage), []).append(b)
    out: list[ChargeLine] = []
    for r in rows:
        if r.on != "charges" or r.rate is None:
            continue
        for grp in groups.values():
            first = grp[0]
            if not _hit(r, first.kind, first.side):
                continue
            named = [b.line.amount for b in grp if b.line.name in r.of]
            if named:
                ln = first.line
                out.append(_line(r, r.rate * sum(named), ln.stage, ln.symbol, ln.order_id, ln.day))
    return out


def _clamp(v: float, lo: float | None, hi: float | None) -> float:
    if lo is not None:
        v = max(v, lo)
    if hi is not None:
        v = min(v, hi)
    return v


def _order_charges(
    rows: Sequence[ChargeRow], kind: InstrumentKind, side: Side, notional: float, intraday: bool
) -> dict[str, tuple[float, ChargeOrigin]]:
    """Per charge name, an order-day of this notional charged as if it were (not) intraday: the
    `any` rows plus the `true` rows (or the `false` rows), each clamped by its own min/max."""
    out: dict[str, tuple[float, ChargeOrigin]] = {}
    for r in rows:
        if (
            r.on == "notional"
            and r.rate is not None
            and r.intraday in (None, intraday)
            and _hit(r, kind, side)
        ):
            out[r.name] = (_clamp(r.rate * notional, r.min, r.max), r.origin)
    return out


def _notionals(fills: Sequence[FillContext]) -> dict[str, float]:
    """The notional filled per order id."""
    out: dict[str, float] = {}
    for f in fills:
        out[f.order_id] = out.get(f.order_id, 0.0) + f.qty * f.price
    return out


class ChargeModel:
    """Turns fills into `ChargeLine`s in three stages.

    Invariants: pure and stateless; the same inputs give the same lines. Rows are picked by the
    fills' `day` (`per_order` amounts by the order's latest fill day). Fills are charged at the
    non-intraday rate; `on_day_end` posts the intraday adjustment, so no stage uses what is
    learned later. `min`/`max` clamp per order, per charge name, per fill day,
    posted by `on_day_end` so that an order still open is clamped too. The true-up
    recharges each order-day as if it were all intraday, so a name's total is a mix of its two
    charges and never negative.
    """

    def __init__(self, schedule: ChargeSchedule) -> None:
        self._schedule = schedule

    def on_fill(self, f: FillContext) -> list[ChargeLine]:
        """`notional` rows (intraday any or false), then `charges` rows on those lines."""
        rows = self._schedule.in_force(f.day)
        bases = [
            _Base(
                _line(r, r.rate * f.qty * f.price, "fill", f.symbol, f.order_id, f.day),
                f.kind,
                f.side,
            )
            for r in rows
            if r.on == "notional"
            and r.rate is not None
            and r.intraday is not True
            and _hit(r, f.kind, f.side)
        ]
        return [b.line for b in bases] + _on_charges(rows, bases)

    def on_order_done(self, order_id: str, fills: Sequence[FillContext]) -> list[ChargeLine]:
        """`per_order` amounts (dated the latest fill day), then `charges` rows on them. All
        fills must belong to one order, symbol, kind and side. The `min`/`max` clamp is not
        here: it is posted by `on_day_end` for each fill day, so an order still open is clamped
        too."""
        if not fills:
            return []
        first = fills[0]
        for f in fills:
            if (f.order_id, f.symbol, f.kind, f.side) != (
                order_id,
                first.symbol,
                first.kind,
                first.side,
            ):
                raise InvariantError(
                    f"order {order_id}: fills differ in order, symbol, kind or side"
                )
        last = max(f.day for f in fills)
        rows = self._schedule.in_force(last)
        bases = [
            _Base(_line(r, r.amount, "order", first.symbol, order_id, last), first.kind, first.side)
            for r in rows
            if r.on == "per_order" and r.amount is not None and _hit(r, first.kind, first.side)
        ]
        return [b.line for b in bases] + _on_charges(rows, bases)

    def on_day_end(self, day: date, fills: Sequence[FillContext]) -> list[ChargeLine]:
        """Per-security-sold-per-day amounts, the `min`/`max` clamp of every order with fills on
        `day`, the intraday true-up, then `charges` rows on all of these lines.

        Clamp, per order (done or still open), charge name and fill day: `clamp(rate * n) -
        rate * n`, `n` being the order's notional filled on `day`, posted as a `stage="day"` line
        carrying the order id. An order that fills on two days can pay two minimums or two caps.

        True-up, per (symbol, kind) with `q = min(bought, sold)` that day: each side with
        `q > 0` gives each of its orders the share `q / side_qty` of its quantity as intraday.
        Per order and charge name, `delivery` is what the order was charged that day (the `any`
        and `false` rows, clamped by their min/max) and `intraday` is the order recharged as if
        all intraday (the `any` and `true` rows, clamped by their own min/max). Both use only the
        order's fills on `day` (the clamp is per order per fill day), so `delivery` equals what
        `on_fill` and the clamp above charged that order-day. The two halves,
        `-share * delivery` and `share * intraday`, are summed over the side's orders
        into one `stage="intraday"` line per (name, origin, symbol, side); lines of the same
        origin net, those of different origins stay apart. Lines under `_ZERO` are not emitted.
        """
        for f in fills:
            if f.day != day:
                raise InvariantError(f"fill of order {f.order_id} is on {f.day}, not {day}")
        rows = self._schedule.in_force(day)
        per_symbol: dict[tuple[str, InstrumentKind], dict[Side, list[FillContext]]] = {}
        for f in fills:
            sides = per_symbol.setdefault((f.symbol, f.kind), {Side.BUY: [], Side.SELL: []})
            sides[f.side].append(f)
        bases: list[_Base] = []
        for r in rows:
            if r.on != "per_security_sold_per_day" or r.amount is None:
                continue
            for (symbol, kind), sides in per_symbol.items():
                if sides[Side.SELL] and _hit(r, kind, Side.SELL):
                    bases.append(
                        _Base(_line(r, r.amount, "day", symbol, None, day), kind, Side.SELL)
                    )
        for (symbol, kind), sides in per_symbol.items():
            for side, fs in sides.items():
                for oid, notional in _notionals(fs).items():
                    for r in rows:
                        if (
                            r.on == "notional"
                            and r.rate is not None
                            and (r.min is not None or r.max is not None)
                            and r.intraday is not True
                            and _hit(r, kind, side)
                        ):
                            total = r.rate * notional
                            adj = _clamp(total, r.min, r.max) - total
                            if abs(adj) >= _ZERO:
                                line = _line(r, adj, "day", symbol, oid, day)
                                bases.append(_Base(line, kind, side))
        for (symbol, kind), sides in per_symbol.items():
            qty = {s: sum(f.qty for f in fs) for s, fs in sides.items()}
            q = min(qty[Side.BUY], qty[Side.SELL])
            if q <= 0:
                continue
            for side, fs in sides.items():
                share = q / qty[side]
                net: dict[tuple[str, ChargeOrigin], float] = {}
                for notional in _notionals(fs).values():
                    delivery = _order_charges(rows, kind, side, notional, False)
                    intraday = _order_charges(rows, kind, side, notional, True)
                    for name, (amt, origin) in delivery.items():
                        net[(name, origin)] = net.get((name, origin), 0.0) - share * amt
                    for name, (amt, origin) in intraday.items():
                        net[(name, origin)] = net.get((name, origin), 0.0) + share * amt
                for (name, origin), amount in net.items():
                    if abs(amount) >= _ZERO:
                        line = ChargeLine(name, amount, origin, "intraday", symbol, None, day)
                        bases.append(_Base(line, kind, side))
        return [b.line for b in bases] + _on_charges(rows, bases)


# --- ledger ----------------------------------------------------------------------------------

_Key = tuple[str, ChargeOrigin, Stage, str, str | None, date]


def _key(ln: ChargeLine) -> _Key:
    # the intraday lines of both sides share a key (ChargeLine has no side); they net, as in T115
    return (ln.name, ln.origin, ln.stage, ln.symbol, ln.order_id, ln.day)


def _is_fee(ln: ChargeLine) -> bool:
    return ln.stage == "fill" or (ln.stage == "day" and ln.order_id is not None)


@dataclass(frozen=True, slots=True)
class ChargeQuote:
    """What one fill makes due. Invariants: `lines` are the deltas against what the ledger has
    already posted (amounts may be negative); `fee` is the sum of the lines at stage `fill` and
    the `min`/`max` clamp lines (stage `day` with an order id), floored at 0; `charges` is all
    other due lines, so `charges == sum(line.amount for line in lines) - fee` and `charges` may
    be negative. A quote is valid only for the next `commit` of the ledger that made it (a
    quote of another ledger, or an earlier one, is refused)."""

    fill: FillContext
    lines: tuple[ChargeLine, ...]
    fee: float
    charges: float
    _token: object = field(default=None, repr=False, compare=False, kw_only=True)


class ChargeLedger:
    """Prices every charge at the fill that makes it knowable, using `ChargeModel` for all maths.

    Invariants: for each (name, origin, stage, symbol, order, day) the committed lines sum to the
    model's stateless total over the committed fills, up to residues under 1e-9 that are carried
    into the next quote rather than dropped. Fills are time-ordered by `day` and one fill per
    order id (`per_order` is dated by that fill). `quote` changes nothing; `commit` is the only
    mutation and accepts only the quote made against the current state. Not thread-safe.
    """

    def __init__(self, model: ChargeModel) -> None:
        self._model = model
        self._day: date | None = None
        self._fills: dict[str, list[FillContext]] = {}
        self._posted: dict[_Key, float] = {}
        self._orders: set[str] = set()
        self._quotes: list[ChargeQuote] = []
        self._lines: list[ChargeLine] = []
        self._token: object = object()

    def _total(self, day: date, fills: Sequence[FillContext]) -> dict[_Key, ChargeLine]:
        """The model's stateless lines for these fills (one symbol, one day), summed per key."""
        raw = [ln for f in fills for ln in self._model.on_fill(f)]
        raw += self._model.on_day_end(day, fills)
        raw += [ln for f in fills for ln in self._model.on_order_done(f.order_id, [f])]
        out: dict[_Key, ChargeLine] = {}
        for ln in raw:
            k = _key(ln)
            prev = out.get(k)
            out[k] = ln if prev is None else replace(ln, amount=prev.amount + ln.amount)
        return out

    def quote(self, f: FillContext) -> ChargeQuote:
        """The lines `f` makes due. Pure. `InvariantError` if `f.day` is before the ledger's day
        or `f.order_id` already had a fill, or if a due amount, `fee` or `charges` is not finite."""
        if self._day is not None and f.day < self._day:
            raise InvariantError(f"fill of order {f.order_id} on {f.day} is before {self._day}")
        # shortcut: per_order dated by the first fill; one fill per order. Revisit if a
        # partial-fill broker lands.
        if f.order_id in self._orders:
            raise InvariantError(f"order {f.order_id} already had a fill")
        same_day = f.day == self._day
        fs = self._fills.get(f.symbol, []) if same_day else []
        new = self._total(f.day, [*fs, f])
        posted = self._posted if same_day else {}
        due: list[ChargeLine] = []
        for k in [*new, *(k for k in posted if k[3] == f.symbol and k not in new)]:
            ln = new.get(k)
            amount = (ln.amount if ln else 0.0) - posted.get(k, 0.0)
            if abs(amount) < _ZERO:  # residue: stays unposted, so the next quote carries it
                continue
            name, origin, stage, symbol, order_id, day = k
            due.append(ChargeLine(name, amount, origin, stage, symbol, order_id, day))
        fee = sum((ln.amount for ln in due if _is_fee(ln)), 0.0)
        total = sum((ln.amount for ln in due), 0.0)
        fee = max(fee, 0.0)
        if not all(math.isfinite(x) for x in (fee, total - fee, *(ln.amount for ln in due))):
            raise InvariantError(f"charges of order {f.order_id} are not finite")
        return ChargeQuote(f, tuple(due), fee, total - fee, _token=self._token)

    def commit(self, q: ChargeQuote) -> None:
        """Record `q.fill` and post `q.lines`, after the fill was accepted. `InvariantError` if
        the ledger changed since `q` was quoted, or if `q`'s lines, fee or charges are not what
        the ledger quotes for `q.fill` now (an altered quote)."""
        if q._token is not self._token:  # pyright: ignore[reportPrivateUsage]
            raise InvariantError(f"stale charge quote for order {q.fill.order_id}")
        fresh = self.quote(q.fill)
        if (fresh.lines, fresh.fee, fresh.charges) != (q.lines, q.fee, q.charges):
            raise InvariantError(f"charge quote for order {q.fill.order_id} was altered")
        if self._day is None or q.fill.day > self._day:
            self._day, self._fills, self._posted = q.fill.day, {}, {}
        self._fills.setdefault(q.fill.symbol, []).append(q.fill)
        self._orders.add(q.fill.order_id)
        for ln in q.lines:
            self._posted[_key(ln)] = self._posted.get(_key(ln), 0.0) + ln.amount
        self._lines.extend(q.lines)
        self._quotes.append(q)
        self._token = object()  # every earlier quote is now stale

    def lines(self) -> tuple[ChargeLine, ...]:
        """Every committed line, in commit order."""
        return tuple(self._lines)

    def quotes(self) -> tuple[ChargeQuote, ...]:
        """Every committed quote, in commit order."""
        return tuple(self._quotes)
