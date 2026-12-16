"""Charge schedules and the charge model: dated charge rows turned into per-fill, per-order and
end-of-day `ChargeLine`s.

A row is one `[[charges]]` table of a pack's `charges.toml`. Amounts are positive costs in the
row's base currency and are never rounded. Which rows apply is decided by the fill's trading day
(`FillContext.day`, given by the caller); nothing here looks at later data than the fills it is
given, and a fill is charged at the non-intraday rate until the day ends (see `on_day_end`).
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Final, Literal, cast

from bt.core.clock import ensure_utc
from bt.core.errors import ConfigError, InvariantError
from bt.core.types import InstrumentKind, Side

__all__ = [
    "ChargeLine",
    "ChargeModel",
    "ChargeOrigin",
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
        v = _num(d[key])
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
                    raise ConfigError(f"{r.label}: of names {n!r}, which is itself a charges row")
                if n not in plain:
                    raise ConfigError(f"{r.label}: of names {n!r}, which is not a row")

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
    rows: Sequence[ChargeRow],
    kind: InstrumentKind,
    side: Side,
    before: float,
    after: float,
    intraday: bool,
) -> dict[str, tuple[float, ChargeOrigin]]:
    """Per charge name, the marginal charge of an order whose running notional goes from `before`
    to `after`, as if it were (not) intraday: the `any` rows plus the `true` rows (or the `false`
    rows), `clamp(rate * after) - clamp(rate * before)` with each row's own min/max. A running
    notional of zero costs nothing (not the `min`)."""

    def charge(r: ChargeRow, rate: float, cum: float) -> float:
        return _clamp(rate * cum, r.min, r.max) if cum > 0 else 0.0

    out: dict[str, tuple[float, ChargeOrigin]] = {}
    for r in rows:
        if (
            r.on == "notional"
            and r.rate is not None
            and r.intraday in (None, intraday)
            and _hit(r, kind, side)
        ):
            out[r.name] = (charge(r, r.rate, after) - charge(r, r.rate, before), r.origin)
    return out


class ChargeModel:
    """Turns fills into `ChargeLine`s in three stages.

    Invariants: the same calls in the same order give the same lines. The only state is each
    order's notional per day, recorded by `on_fill` (needed to price a multi-day order at the
    margin in `on_day_end`; it grows with the number of orders). Rows are picked by the fills' `day`
    (an order's by its latest fill day). Fills are charged at the non-intraday rate; `on_day_end`
    posts the intraday adjustment, so no stage uses what is learned later. `min`/`max` clamp an
    order's total per charge name. The true-up recharges each order as if it were all intraday,
    so a name's total over a day is a mix of its two charges and never negative.
    """

    def __init__(self, schedule: ChargeSchedule) -> None:
        self._schedule = schedule
        self._notional: dict[str, dict[date, float]] = {}  # order id -> day -> filled notional

    def on_fill(self, f: FillContext) -> list[ChargeLine]:
        """`notional` rows (intraday any or false), then `charges` rows on those lines. Also
        records the fill's notional against its order and day."""
        days = self._notional.setdefault(f.order_id, {})
        days[f.day] = days.get(f.day, 0.0) + f.qty * f.price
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
        """`per_order` amounts, the `min`/`max` adjustment per charge name, then `charges` rows
        on those lines. All fills must belong to one order, symbol, kind and side.

        The clamp uses the row in force on the order's latest fill day, even if the order's
        fills span an `effective_from` boundary; the total it clamps is what the fills were
        charged (each at its own day's rate).
        """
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
        day = max(f.day for f in fills)
        symbol, kind, side = first.symbol, first.kind, first.side
        rows = self._schedule.in_force(day)
        bases: list[_Base] = []
        for r in rows:
            if r.on == "per_order" and r.amount is not None and _hit(r, kind, side):
                bases.append(_Base(_line(r, r.amount, "order", symbol, order_id, day), kind, side))
        totals: dict[str, float] = {}
        for f in fills:
            for r in self._schedule.in_force(f.day):
                if (
                    r.on == "notional"
                    and r.rate is not None
                    and r.intraday is not True
                    and _hit(r, kind, side)
                ):
                    totals[r.name] = totals.get(r.name, 0.0) + r.rate * f.qty * f.price
        for r in rows:
            if (
                r.on == "notional"
                and (r.min is not None or r.max is not None)
                and r.intraday is not True
                and r.name in totals
                and _hit(r, kind, side)
            ):
                total = totals[r.name]
                adj = _clamp(total, r.min, r.max) - total
                if adj != 0.0:
                    bases.append(_Base(_line(r, adj, "order", symbol, order_id, day), kind, side))
        return [b.line for b in bases] + _on_charges(rows, bases)

    def on_day_end(self, day: date, fills: Sequence[FillContext]) -> list[ChargeLine]:
        """Per-security-sold-per-day amounts, the intraday true-up, then `charges` rows on both.

        True-up, per (symbol, kind) with `q = min(bought, sold)` that day: each side with
        `q > 0` gives each of its orders the share `q / side_qty` of its quantity as intraday.
        Per order and charge name, `delivery` is what the order was charged that day (the `any`
        and `false` rows, clamped by their min/max) and `intraday` is the order recharged as if
        all intraday (the `any` and `true` rows, clamped by their own min/max). Both are priced
        at the margin, `clamp(rate * cum_after) - clamp(rate * cum_before)`, where `cum` is the
        order's running notional over all its fills (days before `day` as recorded by `on_fill`;
        a multi-day order is not credited its cap twice) and the day's rates apply. The two
        halves, `-share * delivery` and `share * intraday`, are summed over the side's orders
        into one `stage="intraday"` line per (name, origin, symbol, side); lines of the same
        origin net, those of different origins stay apart. Zero lines are not emitted.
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
            qty = {s: sum(f.qty for f in fs) for s, fs in sides.items()}
            q = min(qty[Side.BUY], qty[Side.SELL])
            if q <= 0:
                continue
            for side, fs in sides.items():
                share = q / qty[side]
                orders: dict[str, float] = {}
                for f in fs:
                    orders[f.order_id] = orders.get(f.order_id, 0.0) + f.qty * f.price
                net: dict[tuple[str, ChargeOrigin], float] = {}
                for oid, notional in orders.items():
                    prior = sum(v for d, v in self._notional.get(oid, {}).items() if d < day)
                    args = (rows, kind, side, prior, prior + notional)
                    delivery = _order_charges(*args, intraday=False)
                    intraday = _order_charges(*args, intraday=True)
                    for name, (amt, origin) in delivery.items():
                        net[(name, origin)] = net.get((name, origin), 0.0) - share * amt
                    for name, (amt, origin) in intraday.items():
                        net[(name, origin)] = net.get((name, origin), 0.0) + share * amt
                for (name, origin), amount in net.items():
                    if amount != 0.0:
                        line = ChargeLine(name, amount, origin, "intraday", symbol, None, day)
                        bases.append(_Base(line, kind, side))
        return [b.line for b in bases] + _on_charges(rows, bases)
