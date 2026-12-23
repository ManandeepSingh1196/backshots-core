"""Instruments from a user TOML file: documented defaults, strict validation, catalog merge."""

import math
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Final, cast

from bt.core.errors import DataError, InvariantError
from bt.core.types import Instrument, InstrumentKind
from bt.data.validate import Market, check_symbol

_COMMON: Final[dict[str, float]] = {"min_qty": 0.0, "min_notional": 0.0}

INSTRUMENT_DEFAULTS: Final[Mapping[Market, Mapping[str, float]]] = MappingProxyType(
    {
        "spot": MappingProxyType(
            {
                **_COMMON,
                "qty_step": 1e-8,
                "price_tick": 1e-8,
                "maker_fee": 0.001,
                "taker_fee": 0.001,
                "max_leverage": 1.0,
                "maint_margin_rate": 0.0,
            }
        ),
        "perp": MappingProxyType(
            {
                **_COMMON,
                "qty_step": 0.001,
                "price_tick": 0.01,
                "maker_fee": 0.0002,
                "taker_fee": 0.0005,
            }
        ),
    }
)

_NUMERIC_KEYS: Final = (
    "min_qty",
    "qty_step",
    "min_notional",
    "price_tick",
    "maker_fee",
    "taker_fee",
    "max_leverage",
    "maint_margin_rate",
)
_IDENTITY_KEYS: Final = ("venue_symbol", "kind", "quote", "base")
_PERP_REQUIRED: Final = ("max_leverage", "maint_margin_rate")
_TOP_KEYS: Final = ("defaults", "instrument")


def _number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DataError(f"{where}: expected a number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise DataError(f"{where}: number must be finite, got {value!r}")
    return out


def _string(value: object, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise DataError(f"{where}: expected a non-empty string, got {value!r}")
    return value


def _table(value: object, where: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise DataError(f"{where}: expected a table")
    return cast(dict[str, object], value)


def _parse_defaults(raw: object) -> dict[str, float]:
    table = _table(raw, "defaults")
    out: dict[str, float] = {}
    for key, value in table.items():
        if key not in _NUMERIC_KEYS:
            raise DataError(f"defaults.{key}: unknown key")
        out[key] = _number(value, f"defaults.{key}")
    return out


def _build(index: int, raw: object, defaults: Mapping[str, float]) -> Instrument:
    name = f"instrument[{index}]"
    entry = _table(raw, name)
    for key in entry:
        if key not in _NUMERIC_KEYS and key not in _IDENTITY_KEYS:
            raise DataError(f"{name}.{key}: unknown key")
    for key in ("venue_symbol", "kind"):
        if key not in entry:
            raise DataError(f"{name}.{key}: required key is missing")
    venue_symbol = _string(entry["venue_symbol"], f"{name}.venue_symbol")
    try:
        check_symbol(venue_symbol)
    except DataError as e:
        raise DataError(f"{name}.venue_symbol: {e}") from e
    kind_raw = _string(entry["kind"], f"{name}.kind")
    if kind_raw not in ("spot", "perp"):
        raise DataError(f"{name}.kind: must be 'spot' or 'perp', got {kind_raw!r}")
    kind: Market = kind_raw
    quote = _string(entry["quote"], f"{name}.quote") if "quote" in entry else "USDT"
    if "base" in entry:
        base = _string(entry["base"], f"{name}.base")
    else:
        if not venue_symbol.endswith(quote) or venue_symbol == quote:
            raise DataError(
                f"{name}.venue_symbol: {venue_symbol!r} does not end with quote {quote!r}; "
                "set quote (or base) explicitly"
            )
        base = venue_symbol[: -len(quote)]
    values: dict[str, float] = dict(INSTRUMENT_DEFAULTS[kind])
    values.update({k: v for k, v in defaults.items() if kind == "perp" or k not in _PERP_REQUIRED})
    for key in _NUMERIC_KEYS:
        if key in entry:
            values[key] = _number(entry[key], f"{name}.{key}")
    if kind == "perp":
        for key in _PERP_REQUIRED:
            if key not in values:
                raise DataError(
                    f"{name} ({venue_symbol} perp): {key} is required "
                    "(set it on the entry or in [defaults])"
                )
    for key in ("maker_fee", "taker_fee"):
        if not -0.01 < values[key] < 0.1:
            raise DataError(f"{name}.{key}: {values[key]!r} outside sane range (-0.01, 0.1)")
    if values["maint_margin_rate"] * values["max_leverage"] >= 1.0:
        raise DataError(
            f"{name} ({venue_symbol} {kind}): maint_margin_rate * max_leverage must be < 1 "
            "(otherwise positions are liquidated on entry)"
        )
    symbol = venue_symbol if kind == "spot" else venue_symbol + "-PERP"
    try:
        return Instrument(
            symbol=symbol,
            venue_symbol=venue_symbol,
            kind=InstrumentKind(kind),
            base=base,
            quote=quote,
            **values,
        )
    except InvariantError as e:
        raise DataError(f"{name} ({venue_symbol} {kind}): {e}") from e


def load_instruments_file(path: Path) -> list[Instrument]:
    """Parse a TOML instruments file into Instruments; DataError on any problem.

    Invariants: every returned Instrument passes its own invariants; precedence per field is
    entry > [defaults] > INSTRUMENT_DEFAULTS; (venue_symbol, kind) is unique.
    """
    try:
        return _read_instruments(path)
    except (ValueError, OverflowError, RecursionError) as e:  # huge integer, too deeply nested
        raise DataError(f"cannot read instruments file {path}: {e}") from e


def _read_instruments(path: Path) -> list[Instrument]:
    try:
        with path.open("rb") as fh:
            doc = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise DataError(f"cannot read instruments file {path}: {e}") from e
    for key in doc:
        if key not in _TOP_KEYS:
            raise DataError(f"{key}: unknown top-level key (expected [defaults], [[instrument]])")
    defaults = _parse_defaults(doc["defaults"]) if "defaults" in doc else {}
    raw_entries = doc.get("instrument", [])
    if not isinstance(raw_entries, list):
        raise DataError("instrument: expected an array of tables ([[instrument]])")
    entries = cast(list[object], raw_entries)
    if not entries:
        raise DataError(f"instruments file {path} has no [[instrument]] entries")
    out: list[Instrument] = []
    seen: dict[tuple[str, str], int] = {}
    for index, raw in enumerate(entries):
        inst = _build(index, raw, defaults)
        key = (inst.venue_symbol, inst.kind.value)
        if key in seen:
            raise DataError(
                f"instrument[{index}]: duplicate of instrument[{seen[key]}] {key[0]} {key[1]}"
            )
        seen[key] = index
        out.append(inst)
    return out


def merge_instruments(
    existing: Sequence[Instrument], new: Sequence[Instrument]
) -> list[Instrument]:
    """Merge by (venue_symbol, kind), new wins; result sorted by (kind, venue_symbol)."""
    merged: dict[tuple[str, str], Instrument] = {}
    for inst in (*existing, *new):
        merged[(inst.venue_symbol, inst.kind.value)] = inst
    return [merged[k] for k in sorted(merged, key=lambda k: (k[1], k[0]))]
