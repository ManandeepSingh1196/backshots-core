"""Tax models: `NoTax` and the spot India VDA model (INTERFACES §18.4)."""

import importlib
import math
import re
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Final, cast

from bt.core.clock import ensure_utc
from bt.core.errors import ConfigError, InvariantError
from bt.core.tax import (
    LotBook,
    TaxEvent,
    TaxModel,
    fiscal_year,
    fiscal_year_end,
)
from bt.core.types import Fill, Instrument, InstrumentKind, Side

__all__ = [
    "TAX_TARGET_PATTERN",
    "IndiaVDA",
    "LotBook",
    "NoTax",
    "TaxEvent",
    "TaxModel",
    "load_tax_plugin",
]

_PERP_MSG = 'perp tax is not modelled; use tax = { model = "none" }'
TAX_TARGET_PATTERN: Final = (
    r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$"
)
_PLUGIN_METHODS: Final = ("on_fill", "on_funding", "on_period_end", "sale_withholding")


class NoTax:
    """Tax model that does nothing.

    Invariants: every method returns [] / 0.0 and never touches the lot book.
    """

    def __init__(self) -> None:
        pass

    def on_fill(self, fill: Fill, lots: LotBook, inst: Instrument) -> list[TaxEvent]:
        return []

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
        return 0.0


def _rate(name: str, value: float) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or not 0.0 <= value < 1.0:
        raise ConfigError(f"IndiaVDA {name} must be finite and in [0, 1), got {value!r}")
    return float(value)


def _check_price_fee(price: float, fee: float) -> None:
    if not (math.isfinite(price) and price > 0.0):
        raise InvariantError(f"price must be finite and > 0, got {price!r}")
    if not (math.isfinite(fee) and fee >= 0.0):
        raise InvariantError(f"fee must be finite and >= 0, got {fee!r}")


class IndiaVDA:
    """Spot India VDA tax: flat rate plus cess on each sale's positive gain, 1% TDS.

    Invariants: rate, cess, tds_rate finite in [0, 1); gain is netted inside one SELL fill
    only (no set-off across fills); tax >= 0 per disposal; TDS is held per (fiscal year,
    symbol) and released once; held TDS is never negative; perp input raises ConfigError.
    Stateful: one instance per engine run.
    """

    def __init__(
        self,
        rate: float = 0.30,
        cess: float = 0.04,
        tds_rate: float = 0.01,
        *,
        fees_deductible: bool = False,
    ) -> None:
        self._rate = _rate("rate", rate)
        self._cess = _rate("cess", cess)
        self._tds_rate = _rate("tds_rate", tds_rate)
        self._fees_deductible = bool(fees_deductible)
        self._held: dict[tuple[int, str], float] = {}

    @property
    def effective_rate(self) -> float:
        return self._rate * (1.0 + self._cess)

    def on_fill(self, fill: Fill, lots: LotBook, inst: Instrument) -> list[TaxEvent]:
        if inst.kind is not InstrumentKind.SPOT:
            raise ConfigError(_PERP_MSG)
        _check_price_fee(fill.price, fill.fee)
        if fill.side is Side.BUY:
            unit = fill.price + (fill.fee / fill.qty if self._fees_deductible else 0.0)
            lots.add(fill.symbol, fill.qty, unit, fill.ts)
            return []
        gross = fill.qty * fill.price
        gain = lots.remove(fill.symbol, fill.qty, fill.price, fill.ts)
        if self._fees_deductible:
            gain -= fill.fee
        fy = fiscal_year(fill.ts)
        events = [
            TaxEvent(
                fill.ts,
                fill.symbol,
                "disposal",
                gain,
                self.effective_rate * max(gain, 0.0),
                fy,
            )
        ]
        tds = self._tds_rate * gross
        if tds > 0.0:
            key = (fy, fill.symbol)
            self._held[key] = self._held.get(key, 0.0) + tds
            events.append(TaxEvent(fill.ts, fill.symbol, "tds_withheld", gross, tds, fy))
        return events

    def on_funding(self, symbol: str, ts: datetime, amount: float) -> list[TaxEvent]:
        raise ConfigError(_PERP_MSG)

    def on_period_end(self, ts: datetime) -> list[TaxEvent]:
        now = ensure_utc(ts, "on_period_end ts")
        due = sorted(k for k, v in self._held.items() if v > 0.0 and fiscal_year_end(k[0]) <= now)
        events: list[TaxEvent] = []
        for key in due:
            amount = self._held.pop(key)
            events.append(TaxEvent(now, key[1], "tds_released", amount, -amount, key[0]))
        return events

    def tds_held(self) -> float:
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
        gain = gross - lots.peek_cost(symbol, qty, skip_qty)
        if self._fees_deductible:
            gain -= fee
        return self.effective_rate * max(gain, 0.0) + self._tds_rate * gross


class _CheckedPlugin:
    """Forwards to a plugin tax model and rejects any malformed output, naming the target.

    Invariants: sale_withholding is a finite float >= 0; every event is a TaxEvent with finite
    fields, tax >= 0 for disposal and tds_withheld, tax <= 0 for tds_released, and fy an int
    (not a bool) or None; otherwise ConfigError naming the plugin target.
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
            if item.kind in ("disposal", "tds_withheld") and item.tax < 0.0:
                raise self._bad(f"{name} returned a negative {item.kind} tax {item.tax!r}")
            if item.kind == "tds_released" and item.tax > 0.0:
                raise self._bad(f"{name} returned a positive tds_released tax {item.tax!r}")
            fy = cast("object", item.fy)
            if fy is not None and (isinstance(fy, bool) or not isinstance(fy, int)):
                raise self._bad(f"{name} returned a non-int period label {fy!r}")
            out.append(item)
        return out

    def on_fill(self, fill: Fill, lots: LotBook, inst: Instrument) -> list[TaxEvent]:
        return self._call("on_fill", lambda: self._inner.on_fill(fill, lots, inst))

    def on_funding(self, symbol: str, ts: datetime, amount: float) -> list[TaxEvent]:
        return self._call("on_funding", lambda: self._inner.on_funding(symbol, ts, amount))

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
