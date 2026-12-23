"""Run configuration: validated TOML schema, dotted overrides, resolution, TOML writer."""

import contextlib
import copy
import math
import re
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from datetime import date, datetime, time
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final, Literal, cast, get_args
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from bt.core._renamed import RENAMED_TAX_KEYS, RENAMED_TAX_MODELS
from bt.core.calendar import ALWAYS_OPEN, Calendar, Parts, SessionCalendar
from bt.core.errors import ConfigError, DataError
from bt.core.tax import TaxYear
from bt.costs.charges import ChargeOrigin, ChargeRow, ChargeSchedule, parse_charge_rows
from bt.costs.tax import TAX_TARGET_PATTERN
from bt.data.catalog import SOURCE_PATTERN
from bt.data.validate import TIMEFRAME_DELTA, Market, Timeframe, check_symbol
from bt.research.gate import GateThresholds
from bt.research.splits import DEFAULT_SPLITS, Regime, walk_forward_folds
from bt.strategy.registry import STRATEGY_NAME_PATTERN, build_params, get_strategy

if TYPE_CHECKING:
    from bt.research.gate_run import GatePlan
    from bt.runs.packs import Pack

ParamValue = JsonValue

_KEY_PART = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_BARE_WORD = re.compile(r"^[A-Za-z0-9_.:/+~-]+$")  # ~ for home paths
_BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")
_MAX_KEY_PARTS: Final = 32  # real keys have at most 4; a very long one overflows the stack


def _number(v: object) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float):
        raise ValueError(f"expected a number, got {v!r}")
    try:
        f = float(v)
    except OverflowError as exc:
        raise ValueError("number out of range") from exc
    if not math.isfinite(f):
        raise ValueError("number must be finite")
    return f


def _integer(v: object) -> int:
    if isinstance(v, bool) or not isinstance(v, int | float):
        raise ValueError(f"expected an integer, got {v!r}")
    if isinstance(v, float) and not (math.isfinite(v) and v.is_integer()):
        raise ValueError(f"expected an integer, got {v!r}")
    return int(v)


def _day(v: object) -> date:
    if isinstance(v, datetime) or not isinstance(v, date | str):
        raise ValueError(f"expected a date, got {v!r}")
    return v if isinstance(v, date) else date.fromisoformat(v)


_Num = Annotated[float, BeforeValidator(_number)]
_Int = Annotated[int, BeforeValidator(_integer)]
_Day = Annotated[date, BeforeValidator(_day)]
_Bool = Annotated[bool, Field(strict=True)]

_MODEL = ConfigDict(frozen=True, extra="forbid")


class RunSection(BaseModel):
    """Run identity and window.

    Invariants: frozen; start <= end (inclusive), both in years 2 to 9998; finite positive amounts.
    """

    model_config = _MODEL

    strategy: str
    strategies: tuple[str, ...] = ()
    start: _Day
    end: _Day
    timeframe: Timeframe = "1d"
    initial_equity: Annotated[_Num, Field(gt=0)] = 10_000.0
    base_currency: Annotated[str, Field(strict=True, min_length=1)] | None = None
    report_currency: str = "USDT"
    report_fx: Annotated[_Num, Field(gt=0)] = 1.0
    close_at_end: _Bool = True
    seed: Annotated[_Int, Field(ge=0)] = 7

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        out = cast("dict[str, object]", handler(self))
        if self.base_currency is None:
            out.pop("base_currency", None)  # preserve hashes of existing configs
        return out

    @model_validator(mode="before")
    @classmethod
    def _reject_inr_keys(cls, data: object) -> object:
        keys = cast("dict[str, object]", data) if isinstance(data, dict) else {}
        old = sorted(k for k in ("initial_equity_inr", "inr_per_usdt") if k in keys)
        if old:
            raise ConfigError(
                f"run.{', run.'.join(old)} removed: use run.initial_equity (quote "
                "currency), run.report_currency and run.report_fx"
            )
        return cast("object", data)

    @field_validator("report_currency")
    @classmethod
    def _check_report_currency(cls, v: str) -> str:
        if not re.fullmatch(r"[A-Z]{3,5}", v):
            raise ValueError("report_currency must match ^[A-Z]{3,5}$")
        return v

    @field_validator("strategy")
    @classmethod
    def _check_strategy(cls, v: str) -> str:
        if not re.fullmatch(STRATEGY_NAME_PATTERN, v):
            raise ValueError(f"strategy must match {STRATEGY_NAME_PATTERN}")
        return v

    @field_validator("timeframe")
    @classmethod
    def _check_timeframe(cls, v: Timeframe) -> Timeframe:
        if v not in TIMEFRAME_DELTA:
            raise ValueError(f"timeframe must be one of {sorted(TIMEFRAME_DELTA)}")
        return v

    @model_validator(mode="after")
    def _check_window(self) -> "RunSection":
        # A spare year each side: the engine and reports step past both ends and shift timezones.
        if self.start.year <= date.min.year or self.end.year >= date.max.year:
            raise ValueError("start and end must be between 0002-01-01 and 9998-12-31")
        if self.start > self.end:
            raise ValueError(f"start {self.start} is after end {self.end}")
        if self.report_currency == "USDT" and self.report_fx != 1.0:
            raise ValueError("report_currency USDT is the quote currency: report_fx must be 1")
        return self


SIGNAL_SUFFIX = "-PERP"


def _check_venue_symbols(v: tuple[str, ...], name: str) -> tuple[str, ...]:
    if len(set(v)) != len(v):
        raise ValueError(f"{name} must be unique")
    for s in v:
        try:
            check_symbol(s)
        except DataError as exc:
            raise ConfigError(f"bad symbol {s!r}: {exc}") from exc
    return v


class UniverseSection(BaseModel):
    """Venue symbols and market.

    Invariants: frozen; symbols non-empty, unique, valid. `spot` and `perp` (venue symbols,
    unique, valid, perp ones without -PERP) are the mixed form: if either is non-empty,
    `symbols` and `kind` must not be given. The mixed form serialises without symbols/kind, the
    classic form without spot/perp, so classic configs keep their hash. `signals` (perp symbols
    written with the -PERP suffix, unique, valid) is allowed only with kind "spot" in the classic
    form; it is omitted from the serialised config while empty, so existing hashes do not change.
    """

    model_config = _MODEL

    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT")
    kind: Market = "spot"
    spot: tuple[str, ...] = ()
    perp: tuple[str, ...] = ()
    signals: tuple[str, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _reject_mixed_with_classic(cls, data: object) -> object:
        keys = cast("dict[str, object]", data) if isinstance(data, dict) else {}
        if (keys.get("spot") or keys.get("perp")) and ("symbols" in keys or "kind" in keys):
            raise ConfigError(
                "universe.spot / universe.perp cannot be combined with universe.symbols / "
                "universe.kind: use one form or the other"
            )
        return cast("object", data)

    @field_validator("symbols")
    @classmethod
    def _check_symbols(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if not v:
            raise ValueError("symbols must be non-empty")
        return _check_venue_symbols(v, "symbols")

    @field_validator("spot")
    @classmethod
    def _check_spot(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        return _check_venue_symbols(v, "spot")

    @field_validator("perp")
    @classmethod
    def _check_perp(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        return _check_venue_symbols(v, "perp")

    @field_validator("signals")
    @classmethod
    def _check_signals(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(v)) != len(v):
            raise ValueError("signals must be unique")
        for s in v:
            if not s.endswith(SIGNAL_SUFFIX):
                raise ConfigError(f"signal {s!r} must carry the {SIGNAL_SUFFIX} suffix")
        _check_venue_symbols(tuple(s.removesuffix(SIGNAL_SUFFIX) for s in v), "signals")
        return v

    @model_validator(mode="after")
    def _check_signals_market(self) -> "UniverseSection":
        if self.signals and (self.kind != "spot" or self.spot or self.perp):
            raise ConfigError('universe.signals is allowed only on a spot run (kind = "spot")')
        return self

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        out = cast("dict[str, object]", handler(self))
        for key in ("symbols", "kind") if (self.spot or self.perp) else ("spot", "perp"):
            out.pop(key, None)
        if not self.signals:
            out.pop("signals", None)
        return out


class FixedBpsSlippage(BaseModel):
    """Fixed-bps slippage. Invariants: frozen; 0 <= bps < 10_000."""

    model_config = _MODEL

    model: Literal["fixed_bps"] = "fixed_bps"
    bps: Annotated[_Num, Field(ge=0, lt=10_000)] = 5.0


class NoTaxConfig(BaseModel):
    """No tax model. Invariants: frozen."""

    model_config = _MODEL

    model: Literal["none"] = "none"


_TAX_YEAR_START = re.compile(r"^(\d{2})-(\d{2})$")


def _tax_year_of(start: str, tz: str) -> TaxYear:
    """The TaxYear of a config's `tax_year_start` ("MM-DD") and `tax_year_tz`; ConfigError."""
    hit = _TAX_YEAR_START.match(start)
    if hit is None:
        raise ConfigError(f'tax_year_start must look like "MM-DD", got {start!r}')
    return TaxYear(int(hit.group(1)), int(hit.group(2)), tz)


class PerDisposalTaxConfig(BaseModel):
    """Flat tax on each disposal's gain, losses ignored, optional withholding on sales.

    Invariants: frozen; rate (required), surcharge, withholding_rate, perp_withholding_rate in
    [0, 1); tax_year_start is a real "MM-DD" date and tax_year_tz an IANA name (else
    ConfigError). Tax = gain x rate x (1 + surcharge). withholding_rate is spot only;
    perp_withholding_rate applies to the notional of each perp close."""

    model_config = _MODEL

    model: Literal["per_disposal"] = "per_disposal"
    rate: Annotated[_Num, Field(ge=0, lt=1)]
    surcharge: Annotated[_Num, Field(ge=0, lt=1)] = 0.0
    funding_taxable: _Bool = True
    withholding_rate: Annotated[_Num, Field(ge=0, lt=1)] = 0.0
    perp_withholding_rate: Annotated[_Num, Field(ge=0, lt=1)] = 0.0
    fees_deductible: _Bool = False
    tax_year_start: str = "01-01"
    tax_year_tz: str = "UTC"

    @model_validator(mode="after")
    def _check_tax_year(self) -> "PerDisposalTaxConfig":
        _tax_year_of(self.tax_year_start, self.tax_year_tz)
        return self

    def tax_year(self) -> TaxYear:
        return _tax_year_of(self.tax_year_start, self.tax_year_tz)


class YearlyNetTaxConfig(BaseModel):
    """Spot as per_disposal; perp P&L netted per tax year with loss carry-forward. A
    sensitivity model (a contested reading, never a default).

    Invariants: frozen; rate and carry_forward_years are required; rate, surcharge,
    withholding_rate in [0, 1); carry_forward_years >= 0; tax year as PerDisposalTaxConfig.
    withholding_rate is spot only."""

    model_config = _MODEL

    model: Literal["yearly_net"] = "yearly_net"
    rate: Annotated[_Num, Field(ge=0, lt=1)]
    surcharge: Annotated[_Num, Field(ge=0, lt=1)] = 0.0
    withholding_rate: Annotated[_Num, Field(ge=0, lt=1)] = 0.0
    carry_forward_years: Annotated[int, Field(ge=0, strict=True)]
    tax_year_start: str = "01-01"
    tax_year_tz: str = "UTC"

    @model_validator(mode="after")
    def _check_tax_year(self) -> "YearlyNetTaxConfig":
        _tax_year_of(self.tax_year_start, self.tax_year_tz)
        return self

    def tax_year(self) -> TaxYear:
        return _tax_year_of(self.tax_year_start, self.tax_year_tz)


def _check_renamed_tax(costs: object) -> None:
    """ConfigError for a tax model or key from before 0.3.0, saying what replaced it."""
    tax = _section(costs, "tax")
    if tax is None:
        return
    model = tax.get("model")
    if isinstance(model, str) and model in RENAMED_TAX_MODELS:
        raise ConfigError(
            f"costs.tax.model {model!r} was renamed to {RENAMED_TAX_MODELS[model]!r} in 0.3.0; "
            "see the CHANGELOG 0.3.0 entry for the settings that reproduce the old defaults"
        )
    for key, new in RENAMED_TAX_KEYS.items():
        if key in tax:
            what = f"was renamed to {new!r}" if new else "was removed"
            raise ConfigError(f"costs.tax.{key} {what} in 0.3.0; see the CHANGELOG 0.3.0 entry")


def _section(raw: object, key: str) -> dict[str, object] | None:
    if not isinstance(raw, dict) or key not in raw:
        return None
    value = cast("dict[str, object]", raw)[key]
    return cast("dict[str, object]", value) if isinstance(value, dict) else None


class PluginTaxConfig(BaseModel):
    """A user tax model built by a factory. Invariants: frozen; target is
    `package.module:factory` (TAX_TARGET_PATTERN); params are plain JSON values."""

    model_config = _MODEL

    model: Literal["plugin"] = "plugin"
    target: str
    params: dict[str, ParamValue] = {}

    @field_validator("target")
    @classmethod
    def _check_target(cls, v: str) -> str:
        if not re.match(TAX_TARGET_PATTERN, v):
            raise ValueError(f"tax target must look like 'package.module:factory', got {v!r}")
        return v

    @field_validator("params", mode="before")
    @classmethod
    def _check_params(cls, v: object) -> object:
        _check_json(v)
        return v


class NoRampConfig(BaseModel):
    """No fiat ramp cost. Invariants: frozen."""

    model_config = _MODEL

    model: Literal["none"] = "none"


class AssumedRampConfig(BaseModel):
    """Assumed fiat<->USDT ramp cost, reports only. Invariants: frozen; 0 <= on_bps, off_bps <
    10_000; label non-empty after strip."""

    model_config = _MODEL

    model: Literal["assumed"] = "assumed"
    on_bps: Annotated[_Num, Field(ge=0, lt=10_000)] = 100.0
    off_bps: Annotated[_Num, Field(ge=0, lt=10_000)] = 100.0
    label: str = "fiat<->USDT ramp: assumed 1% each way, unverified"

    @field_validator("label")
    @classmethod
    def _check_label(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("label must be non-empty")
        return v


def _iso_dates(row: object) -> object:
    """`row` with ISO date strings (a JSON dump re-validated) read as dates, like `run.start`;
    anything else is left for `parse_charge_rows` to refuse."""
    if not isinstance(row, Mapping):
        return row
    out = dict(cast("Mapping[object, object]", row))
    for key in ("effective_from", "effective_to"):
        v = out.get(key)
        if isinstance(v, str):
            with contextlib.suppress(ValueError):
                out[key] = date.fromisoformat(v)
    return out


def _charge_dict(r: ChargeRow) -> dict[str, object]:
    """A row as the config keeps it: canonical key order, tuples, unset keys left out."""
    values: dict[str, object] = {
        "name": r.name,
        "applies_to": r.applies_to,
        "side": r.side,
        "on": r.on,
        "rate": r.rate,
        "amount": r.amount,
        "of": r.of or None,
        "min": r.min,
        "max": r.max,
        "intraday": r.intraday,
        "effective_from": r.effective_from,
        "effective_to": r.effective_to,
        "source": r.source,
    }
    return {k: v for k, v in values.items() if v is not None}


class _FrozenRow(Mapping[str, object]):
    """A read-only, picklable charge row. Invariants: a private copy of its dict, whose values
    are immutable (scalars, dates, tuples)."""

    __slots__ = ("_d",)

    def __init__(self, d: Mapping[str, object]) -> None:
        self._d = dict(d)

    def __getitem__(self, key: str) -> object:
        return self._d[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._d)

    def __len__(self) -> int:
        return len(self._d)

    def __reduce__(self) -> tuple[type["_FrozenRow"], tuple[dict[str, object]]]:
        return (_FrozenRow, (self._d,))

    def __repr__(self) -> str:
        return f"_FrozenRow({self._d!r})"


class CostsSection(BaseModel):
    """Cost models. Invariants: frozen, charge rows included (read-only mappings in canonical
    key order, each valid on its own); rows need fees = "charges"; tax is discriminated on
    `model`. Cross-row checks need the pack's rows, so loading a config does them."""

    model_config = _MODEL

    fees: Literal["venue", "charges"] = "venue"
    charges: tuple[Mapping[str, object], ...] = ()
    slippage: FixedBpsSlippage = FixedBpsSlippage()
    tax: Annotated[
        NoTaxConfig | PerDisposalTaxConfig | YearlyNetTaxConfig | PluginTaxConfig,
        Field(discriminator="model"),
    ] = NoTaxConfig()
    ramp: Annotated[NoRampConfig | AssumedRampConfig, Field(discriminator="model")] = NoRampConfig()

    @model_validator(mode="before")
    @classmethod
    def _renamed(cls, v: object) -> object:
        _check_renamed_tax(v)
        return v

    @field_validator("charges", mode="before")
    @classmethod
    def _check_charges(cls, v: object) -> object:
        if isinstance(v, list | tuple):
            v = [_iso_dates(row) for row in cast("Sequence[object]", v)]
        return tuple(_charge_dict(r) for r in parse_charge_rows(v, "config"))

    @field_validator("charges", mode="after")
    @classmethod
    def _freeze_charges(
        cls, v: tuple[Mapping[str, object], ...]
    ) -> tuple[Mapping[str, object], ...]:
        return tuple(_FrozenRow(r) for r in v)

    @field_serializer("charges")
    def _dump_charges(self, v: tuple[Mapping[str, object], ...]) -> list[dict[str, object]]:
        return [
            {
                k: list(cast("tuple[object, ...]", x)) if isinstance(x, tuple) else x
                for k, x in r.items()
            }
            for r in v
        ]

    @model_validator(mode="after")
    def _check_fees(self) -> "CostsSection":
        if self.charges and self.fees != "charges":
            raise ConfigError("costs.charges rows need costs.fees = 'charges'")
        return self

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        out = cast("dict[str, object]", handler(self))
        if not self.charges:
            out.pop("charges", None)  # keeps hashes of runs without charge rows unchanged
        return out


class EngineSection(BaseModel):
    """Engine knobs. Invariants: frozen; max_drawdown_kill is in (0, 1] or the string "off";
    perp_leverage is >= 1; signal_delay_bars is an int >= 0; perp_wallet >= 0 (RunConfig checks
    it against the universe: in (0, initial_equity) for a mixed run, 0 otherwise); delisted_mark
    is "zero" or "last" (omitted from the serialised form when "zero"); same_step_proceeds is a
    bool, default False (omitted from the serialised form when False)."""

    model_config = _MODEL

    rebalance_band: Annotated[_Num, Field(ge=0)] = 0.02
    order_ttl_bars: Annotated[_Int, Field(ge=1)] = 3
    global_max_leverage: Annotated[_Num, Field(ge=1)] = 2.0
    max_drawdown_kill: float | Literal["off"] = "off"
    gap_buffer: Annotated[_Num, Field(ge=0, lt=1)] = 0.005
    perp_leverage: Annotated[_Num, Field(ge=1)] = 2.0
    signal_delay_bars: Annotated[_Int, Field(ge=0)] = 0
    perp_wallet: Annotated[_Num, Field(ge=0)] = 0.0
    delisted_mark: Literal["zero", "last"] = "zero"
    same_step_proceeds: bool = False

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        out = cast("dict[str, object]", handler(self))
        if self.perp_wallet == 0.0:
            out.pop("perp_wallet", None)  # keeps hashes of runs without a wallet unchanged
        if self.delisted_mark == "zero":
            out.pop("delisted_mark", None)  # same for runs that keep the default
        if not self.same_step_proceeds:
            out.pop("same_step_proceeds", None)  # same
        return out

    @field_validator("max_drawdown_kill", mode="before")
    @classmethod
    def _check_kill(cls, v: object) -> float | str:
        if isinstance(v, str):
            if v != "off":
                raise ValueError('max_drawdown_kill must be a number in (0, 1] or "off"')
            return v
        f = _number(v)
        if not 0.0 < f <= 1.0:
            raise ValueError("max_drawdown_kill must be in (0, 1]")
        return f


def _check_json(v: object, where: str = "params") -> None:
    """Raise ConfigError unless `v` is JSON-like with no null, no date and only finite floats."""
    if v is None:
        raise ConfigError(f"TOML has no null ({where})")
    if isinstance(v, float) and not math.isfinite(v):
        raise ConfigError(f"params must be finite ({where})")
    if isinstance(v, date | time):
        raise ConfigError(f"params may not contain dates or times ({where})")
    if isinstance(v, list | tuple):
        for i, x in enumerate(cast("Sequence[object]", v)):
            _check_json(x, f"{where}[{i}]")
    elif isinstance(v, dict):
        for k, x in cast("dict[str, object]", v).items():
            _check_json(x, f"{where}.{k}")


class RegimeConfig(BaseModel):
    """A named market regime. Invariants: frozen; name non-empty; start <= end (inclusive)."""

    model_config = _MODEL

    name: str
    start: _Day
    end: _Day


class SplitsSection(BaseModel):
    """Data split boundaries. Invariants: frozen; validation starts the day after design_end
    and the holdout the day after validation_end (design_end < validation_end is checked by
    ResearchSection)."""

    model_config = _MODEL

    design_end: _Day = DEFAULT_SPLITS.design_end
    validation_end: _Day = DEFAULT_SPLITS.validation_end


class WalkPlanSection(BaseModel):
    """Walk-forward plan of the gate; walk_end is splits.validation_end.

    Invariants: frozen; train_months and test_months >= 1.
    """

    model_config = _MODEL

    walk_start: _Day = date(2022, 1, 1)
    train_months: Annotated[_Int, Field(ge=1)] = 24
    test_months: Annotated[_Int, Field(ge=1)] = 6


class GateSection(BaseModel):
    """Gate thresholds (GateThresholds defaults). Invariants: frozen; the field rules of
    GateThresholds, which ResearchSection checks with n_regimes = len(regimes)."""

    model_config = _MODEL

    min_oos_sharpe: _Num = 0.8
    max_oos_drawdown: _Num = 0.35
    min_stress_sharpe: _Num = 0.4
    max_btc_correlation: _Num = 0.5
    stability_tolerance: _Num = 0.30
    min_positive_regimes: _Int = 3


def _default_regimes() -> tuple["RegimeConfig", ...]:
    return (
        RegimeConfig(name="2020-21 bull", start=date(2020, 1, 1), end=date(2021, 12, 31)),
        RegimeConfig(name="2022 bear", start=date(2022, 1, 1), end=date(2022, 12, 31)),
        RegimeConfig(name="2023-24 recovery", start=date(2023, 1, 1), end=date(2024, 12, 31)),
        RegimeConfig(
            name="2025 (holdout excluded)", start=date(2025, 1, 1), end=date(2025, 12, 31)
        ),
    )


class ResearchSection(BaseModel):
    """Research settings: splits, regimes, the gate's walk plan and thresholds.

    Invariants: frozen; design_end < validation_end; regimes non-empty with unique non-empty
    names, start <= end, sorted by start and not overlapping; min_positive_regimes <=
    len(regimes); the gate fields obey GateThresholds. Regimes and the walk plan are not
    checked against the splits here; gate_plan and regimes_of do that where they are used.
    """

    model_config = _MODEL

    splits: SplitsSection = SplitsSection()
    regimes: tuple[RegimeConfig, ...] = _default_regimes()
    walk: WalkPlanSection = WalkPlanSection()
    gate: GateSection = GateSection()

    @model_validator(mode="after")
    def _check(self) -> "ResearchSection":
        s = self.splits
        if s.validation_end.year >= date.max.year:  # the holdout starts the day after
            raise ConfigError(
                f"research.splits.validation_end {s.validation_end} must be before 9999-01-01"
            )
        if s.design_end >= s.validation_end:
            raise ConfigError(
                f"research.splits.design_end {s.design_end} must be before "
                f"validation_end {s.validation_end}"
            )
        if not self.regimes:
            raise ConfigError("research.regimes must be non-empty")
        names = [r.name for r in self.regimes]
        if any(not n.strip() for n in names):
            raise ConfigError("research.regimes names must be non-empty")
        if len(set(names)) != len(names):
            raise ConfigError("research.regimes names must be unique")
        for r in self.regimes:
            if r.start > r.end:
                raise ConfigError(f"regime {r.name!r}: start {r.start} is after end {r.end}")
        for a, b in zip(self.regimes, self.regimes[1:], strict=False):
            if b.start < a.start:
                raise ConfigError(f"regimes must be sorted by start: {b.name!r} before {a.name!r}")
            if b.start <= a.end:
                raise ConfigError(f"regimes {a.name!r} and {b.name!r} overlap")
        _thresholds(self)  # GateThresholds rules, incl. min_positive_regimes <= len(regimes)
        return self


def _thresholds(research: "ResearchSection") -> GateThresholds:
    g = research.gate
    return GateThresholds(
        min_oos_sharpe=g.min_oos_sharpe,
        max_oos_drawdown=g.max_oos_drawdown,
        min_stress_sharpe=g.min_stress_sharpe,
        max_btc_correlation=g.max_btc_correlation,
        stability_tolerance=g.stability_tolerance,
        min_positive_regimes=g.min_positive_regimes,
        n_regimes=len(research.regimes),
    )


class DataSection(BaseModel):
    """Where market data comes from. Invariants: frozen; `source` is None (the catalog's only
    source) or matches SOURCE_PATTERN."""

    model_config = _MODEL

    source: str | None = None

    @field_validator("source")
    @classmethod
    def _check_source(cls, v: str | None) -> str | None:
        if v is not None and re.fullmatch(SOURCE_PATTERN, v) is None:
            raise ConfigError(f"bad data.source {v!r}: must match {SOURCE_PATTERN}")
        return v


_WEEKDAYS: Final = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_SESSION = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)-([01]\d|2[0-3]):([0-5]\d)$")


def _parts(raw: Sequence[str], where: str) -> Parts:
    out: list[tuple[time, time]] = []
    for r in raw:
        m = _SESSION.fullmatch(r)
        if m is None:
            raise ConfigError(f"{where}: bad session {r!r}, expected HH:MM-HH:MM")
        h1, m1, h2, m2 = (int(g) for g in m.groups())
        out.append((time(h1, m1), time(h2, m2)))
    return tuple(out)


class CalendarSection(BaseModel):
    """`market.calendar`: weekly sessions in a timezone with holidays and half days.

    Invariants: frozen; tz is an IANA name; `sessions` is non-empty "HH:MM-HH:MM" local parts that
    do not overlap (a close before its open is on the next date); `weekdays` are three-letter names
    (default mon-fri), stored in Monday-first order; holidays are sorted and never also half days;
    half_days replace that day's sessions."""

    model_config = _MODEL

    tz: str
    sessions: tuple[str, ...]
    weekdays: tuple[str, ...] = _WEEKDAYS[:5]
    holidays: tuple[_Day, ...] = ()
    half_days: dict[str, tuple[str, ...]] = {}

    @field_validator("weekdays")
    @classmethod
    def _sort_weekdays(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(
            sorted(v, key=lambda w: _WEEKDAYS.index(w) if w in _WEEKDAYS else 7)
        )  # build() rejects unknown

    @field_validator("holidays")
    @classmethod
    def _sort_holidays(cls, v: tuple[date, ...]) -> tuple[date, ...]:
        return tuple(sorted(set(v)))

    @model_validator(mode="after")
    def _check(self) -> "CalendarSection":
        self.build()
        return self

    def build(self) -> SessionCalendar:
        """The calendar; every invalid value is a ConfigError."""
        try:
            tz = ZoneInfo(self.tz)
        except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
            raise ConfigError(f"market.calendar.tz: unknown timezone {self.tz!r}") from exc
        if not self.sessions:
            raise ConfigError("market.calendar.sessions must not be empty")
        if not self.weekdays or len(set(self.weekdays)) != len(self.weekdays):
            raise ConfigError("market.calendar.weekdays must be non-empty and unique")
        bad = [w for w in self.weekdays if w not in _WEEKDAYS]
        if bad:
            raise ConfigError(f"market.calendar.weekdays: unknown {bad}, use {list(_WEEKDAYS)}")
        parts = _parts(self.sessions, "market.calendar.sessions")
        weekly = {_WEEKDAYS.index(w): parts for w in self.weekdays}
        half: dict[date, Parts] = {}
        for k, v in self.half_days.items():
            try:
                half[date.fromisoformat(k)] = _parts(v, f"market.calendar.half_days.{k}")
            except ValueError as exc:
                raise ConfigError(f"market.calendar.half_days: bad date {k!r}") from exc
        both = sorted(set(self.holidays) & set(half))
        if both:
            raise ConfigError(f"market.calendar: {both[0]} is both a holiday and a half day")
        return SessionCalendar(tz, weekly, frozenset(self.holidays), half)


class MarketSection(BaseModel):
    """Market description. Invariants: frozen; `calendar` None means 24/7 UTC days (AlwaysOpen);
    `pack` and `profile` are refs a config names and are never saved; `pack_id` is set by loading
    a pack, saved and hashed, and is what a saved config keeps instead of the ref."""

    model_config = _MODEL

    calendar: CalendarSection | None = None
    pack: str | None = Field(default=None, exclude=True)
    pack_id: str | None = None
    profile: str | None = Field(default=None, exclude=True)

    @field_validator("pack", "profile")
    @classmethod
    def _ref_is_loaded(cls, v: str | None, info: ValidationInfo) -> str | None:
        if v is not None:
            raise ConfigError(
                f"market.{info.field_name} must be loaded by load_config_layers before validation"
            )
        return v

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        out = cast("dict[str, object]", handler(self))
        for k in ("calendar", "pack_id"):
            if out.get(k) is None:
                out.pop(k, None)  # keeps hashes of runs without them unchanged
        return out


def calendar_of(config: "RunConfig") -> Calendar:
    """The run's calendar: AlwaysOpen without `market.calendar`."""
    cal = config.market.calendar
    return ALWAYS_OPEN if cal is None else cal.build()


class RunConfig(BaseModel):
    """A complete, validated run description.

    Invariants: frozen, extra keys forbidden, picklable; every section is validated. Caveat:
    `params` is a plain dict, so it can still be mutated in place; callers must not mutate it.
    """

    model_config = _MODEL

    run: RunSection
    universe: UniverseSection = UniverseSection()
    params: dict[str, ParamValue] = {}
    costs: CostsSection = CostsSection()
    engine: EngineSection = EngineSection()
    data: DataSection = DataSection()
    research: ResearchSection = ResearchSection()
    market: MarketSection = MarketSection()

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        out = cast("dict[str, object]", handler(self))
        if self.data.source is None:
            out.pop("data", None)  # keeps hashes of runs without a named source unchanged
        if self.market.calendar is None and self.market.pack_id is None:
            out.pop("market", None)  # likewise for runs without a calendar or pack
        return out

    @field_validator("params", mode="before")
    @classmethod
    def _check_params(cls, v: object) -> object:
        _check_json(v)
        return v

    @model_validator(mode="after")
    def _check_perp_wallet(self) -> "RunConfig":
        wallet = self.engine.perp_wallet
        mixed = bool(self.universe.spot) and bool(self.universe.perp)
        if mixed:
            if not 0.0 < wallet < self.run.initial_equity:
                raise ConfigError(
                    f"engine.perp_wallet must be in (0, run.initial_equity="
                    f"{self.run.initial_equity}) for a mixed run, got {wallet}"
                )
        elif wallet != 0.0:
            raise ConfigError(f"engine.perp_wallet must be 0 outside a mixed run, got {wallet}")
        return self


def universe_symbols(config: RunConfig) -> tuple[tuple[Market, str], ...]:
    """Every (market, venue symbol) the run trades, sorted; use this, not kind/symbols."""
    u = config.universe
    pairs: list[tuple[Market, str]] = []
    if u.spot or u.perp:
        pairs.extend(("spot", s) for s in u.spot)
        pairs.extend(("perp", s) for s in u.perp)
    else:
        pairs.extend((u.kind, s) for s in u.symbols)
    return tuple(sorted(pairs))


def gate_thresholds(config: RunConfig) -> GateThresholds:
    """The gate thresholds a config declares; n_regimes is the number of regimes."""
    return _thresholds(config.research)


def gate_plan(config: RunConfig) -> "GatePlan":
    """The gate's walk-forward plan, ending at validation_end.

    Raises ConfigError if the walk starts after validation_end or yields no fold.
    """
    from bt.research.gate_run import GatePlan

    r = config.research
    plan = GatePlan(
        walk_start=r.walk.walk_start,
        walk_end=r.splits.validation_end,
        train_months=r.walk.train_months,
        test_months=r.walk.test_months,
    )
    if plan.walk_start > plan.walk_end:
        raise ConfigError(
            f"research.walk.walk_start {plan.walk_start} is after validation_end {plan.walk_end}; "
            "set research.walk (and research.regimes) for these splits"
        )
    walk_forward_folds(plan.walk_start, plan.walk_end, plan.train_months, plan.test_months)
    return plan


def regimes_of(config: RunConfig) -> tuple[Regime, ...]:
    """The configured regimes; ConfigError if any ends after validation_end."""
    limit = config.research.splits.validation_end
    for r in config.research.regimes:
        if r.end > limit:
            raise ConfigError(
                f"regime {r.name!r} ends {r.end}, after validation_end {limit}; "
                "set research.regimes for these splits"
            )
    return tuple(Regime(r.name, r.start, r.end) for r in config.research.regimes)


def _no_times(v: object) -> None:
    if isinstance(v, datetime | time):
        raise ConfigError(f"only dates are allowed, not times or datetimes: {v!r}")
    if isinstance(v, list):
        for x in cast("list[object]", v):
            _no_times(x)
    elif isinstance(v, dict):
        for x in cast("dict[str, object]", v).values():
            _no_times(x)


def parse_override(raw: str) -> tuple[tuple[str, ...], ParamValue | date]:
    """Parse `a.b=value` into (key path, value); value is TOML, or a bare word as a string."""
    key, sep, value = raw.partition("=")
    if not sep:
        raise ConfigError(f"override {raw!r} has no '='")
    parts = tuple(key.split("."))
    if len(parts) > _MAX_KEY_PARTS:
        raise ConfigError(f"override key has more than {_MAX_KEY_PARTS} parts")
    if not all(_KEY_PART.fullmatch(p) for p in parts):
        raise ConfigError(f"bad override key {key!r}")
    value = value.strip()
    if not value:
        raise ConfigError(f"override {raw!r} has an empty value")
    parsed: object
    try:
        doc = tomllib.loads("v = " + value)
        if set(doc) != {"v"}:
            raise ConfigError(f"bad override value {value!r}")
        parsed = doc["v"]
        _no_times(parsed)
    except tomllib.TOMLDecodeError as exc:
        if not _BARE_WORD.fullmatch(value):
            raise ConfigError(f"bad override value {value!r}: {exc}") from exc
        parsed = value
    except (ValueError, RecursionError) as exc:  # huge integer, too deeply nested
        raise ConfigError(f"bad override value for {key}: {exc}") from exc
    return parts, parsed  # pyright: ignore[reportReturnType]


def _apply(raw: dict[str, object], path: tuple[str, ...], value: object) -> None:
    node = raw
    for i, part in enumerate(path[:-1]):
        child: object = node.setdefault(part, {})
        if not isinstance(child, dict):
            raise ConfigError(
                f"cannot set {'.'.join(path)}: {'.'.join(path[: i + 1])} is not a table"
            )
        node = cast("dict[str, object]", child)
    node[path[-1]] = value


Layer = Literal["default", "pack", "profile", "config", "set"]


def _merge(base: dict[str, object], top: Mapping[str, object]) -> None:
    """Deep-merge `top` into `base`: tables merge, anything else (lists included) replaces."""
    for k, v in top.items():
        cur = base.get(k)
        if isinstance(v, Mapping) and isinstance(cur, dict):
            _merge(cast("dict[str, object]", cur), cast("Mapping[str, object]", v))
        else:
            base[k] = _plain(cast("object", v))


def _plain(v: object) -> object:
    """A deep copy with every Mapping (a MappingProxyType too) turned into a dict."""
    if isinstance(v, Mapping):
        return {k: _plain(x) for k, x in cast("Mapping[str, object]", v).items()}
    return copy.deepcopy(v)


def _paths(raw: object, prefix: tuple[str, ...] = ()) -> set[str]:
    """Dotted paths of every non-table value in `raw` (an empty table has none)."""
    if isinstance(raw, Mapping):
        out: set[str] = set()
        for k, v in cast("Mapping[str, object]", raw).items():
            out |= _paths(v, (*prefix, k))
        return out
    return {".".join(prefix)}


# the [a.b] sub-tables config_to_toml writes; every other value is one leaf
_SUBTABLES: Final = frozenset(
    (("research", "splits"), ("research", "walk"), ("research", "gate"), ("market", "calendar"))
)


def _saved_leaves(config: RunConfig) -> list[str]:
    """Dotted leaf keys of config_to_toml's table: lists and inline tables are one leaf."""
    doc = tomllib.loads(config_to_toml(config))
    out: list[str] = []
    for sec, body in doc.items():
        for k, v in cast("dict[str, object]", body).items():
            if (sec, k) in _SUBTABLES:
                out += [f"{sec}.{k}.{x}" for x in cast("dict[str, object]", v)]
            else:
                out.append(f"{sec}.{k}")
    return out


def _touches(leaf: str, path: str) -> bool:
    return leaf == path or leaf.startswith(path + ".") or path.startswith(leaf + ".")


_LAYER_ORDER: Final[tuple[Layer, ...]] = get_args(Layer)


def _project_sources(sources: Mapping[str, Layer], resolved: RunConfig) -> dict[str, Layer]:  # pyright: ignore[reportUnusedFunction]  (used by engine.backtest)
    """`sources` re-keyed to the leaves config.toml saves once resolve_config has run.

    Params filled in from the strategy's defaults are "default"; a universe.spot/perp list moved
    to universe.symbols/kind keeps its layer (the later one if both were set)."""
    leaves = _saved_leaves(resolved)
    moved: list[Layer] = [sources[k] for k in ("universe.spot", "universe.perp") if k in sources]
    out: dict[str, Layer] = {}
    for leaf in leaves:
        if (
            leaf in ("universe.symbols", "universe.kind")
            and moved
            and "universe.spot" not in leaves
        ):
            out[leaf] = max(moved, key=_LAYER_ORDER.index)
        elif leaf in sources:
            out[leaf] = sources[leaf]
        else:
            out[leaf] = "default"
    return out


def _charge_schedule(
    config: RunConfig,
    pack_rows: Sequence[ChargeRow],
    config_origin: ChargeOrigin = "config",
    *,
    pack_rows_known: bool = True,
) -> ChargeSchedule:
    """The charge rows in force: the pack's, minus every pack row whose name `costs.charges`
    also uses (replaced by name, never merged), then the config's. `ConfigError` for overlaps,
    bad `of` names, or `fees = "charges"` with no rows.

    `pack_rows_known=False` is a saved config, which names its pack by id only: an `of` name no
    known row answers is taken to be a pack row, and having no rows is not an error."""
    own = parse_charge_rows([dict(r) for r in config.costs.charges], config_origin)
    named = {r.name for r in own}
    rows = [*(r for r in pack_rows if r.name not in named), *own]
    if not pack_rows_known:
        # A free per_order placeholder stands in for each unanswered name.
        rows += [
            ChargeRow(
                index=0,
                name=n,
                applies_to=("*",),
                side="both",
                on="per_order",
                effective_from=date.min,
                origin="config",
                amount=0.0,
            )
            for n in sorted({n for r in rows for n in r.of} - {r.name for r in rows})
        ]
    elif config.costs.fees == "charges" and not rows:
        raise ConfigError("costs.fees = 'charges' but there are no charge rows (pack or config)")
    return ChargeSchedule(rows)


def _charge_origin(sources: Mapping[str, Layer] | None) -> ChargeOrigin:
    """ "profile" when the profile layer set `costs.charges`, else "config"."""
    profile = sources is not None and sources.get("costs.charges") == "profile"
    return "profile" if profile else "config"


def _named_ref(
    file_raw: Mapping[str, object], overrides: Sequence[str], key: str
) -> tuple[str, Layer] | None:
    """The `market.<key>` ref the file and overrides name (the last one wins) and who named it."""
    probe = cast("dict[str, object]", _plain(file_raw))
    for o in overrides:
        keys, value = parse_override(o)
        _apply(probe, keys, value)
    market = probe.get("market")
    if not isinstance(market, dict) or key not in market:
        return None
    ref = cast("dict[str, object]", market)[key]
    if not isinstance(ref, str) or not ref:
        raise ConfigError(f"market.{key} must be a non-empty string")
    by_set = any(
        keys == ("market",) or keys[:2] == ("market", key)
        for keys in (parse_override(o)[0] for o in overrides)
    )
    return ref, "set" if by_set else "config"


def _load_layers(
    path: Path | None,
    overrides: Sequence[str],
    pack: Mapping[str, object] | None,
    profile: Mapping[str, object] | None,
) -> tuple[RunConfig, dict[str, Layer], "Pack | None"]:
    try:
        return _merge_layers(path, overrides, pack, profile)
    except RecursionError as exc:  # a very long key or header: parses, then overflows the merge
        where = "config" if path is None else f"config {path}"
        raise ConfigError(f"{where}: tables nested too deeply (file or pack)") from exc


def _merge_layers(
    path: Path | None,
    overrides: Sequence[str],
    pack: Mapping[str, object] | None,
    profile: Mapping[str, object] | None,
) -> tuple[RunConfig, dict[str, Layer], "Pack | None"]:
    file_raw: dict[str, object] = {}
    if path is not None:
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise ConfigError(f"config not found: {path}") from exc
        except (OSError, UnicodeDecodeError) as exc:
            raise ConfigError(f"cannot read config {path}: {exc}") from exc
        try:
            file_raw = tomllib.loads(text)
        except (ValueError, RecursionError) as exc:  # bad TOML, huge integer, deep nesting
            raise ConfigError(f"bad TOML in {path}: {exc}") from exc
    loaded: Pack | None = None
    named = _named_ref(file_raw, overrides, "pack")
    named_profile = _named_ref(file_raw, overrides, "profile")
    if pack is not None and named is not None:
        raise ConfigError("pass either a pack= layer or a market.pack ref, not both")
    if named is not None:
        from bt.runs.packs import load_pack  # packs imports this module

        loaded = load_pack(named[0])
        pack = loaded.layer
    if profile is not None and named_profile is not None:
        raise ConfigError("pass either a profile= layer or a market.profile ref, not both")
    if named_profile is not None:
        from bt.runs.profile import load_profile  # profile is a sibling of this module

        profile = load_profile(Path(named_profile[0]).expanduser())
    raw: dict[str, object] = {}
    touched: list[tuple[Layer, set[str]]] = []
    for layer, table in (("pack", pack), ("profile", profile), ("config", file_raw)):
        if table:
            _merge(raw, table)
            touched.append((cast("Layer", layer), _paths(table)))
    set_paths: set[str] = set()
    for o in overrides:
        keys, value = parse_override(o)
        _apply(raw, keys, value)
        under = ".".join(keys) + "."  # the value replaced whatever tables sat below this key
        set_paths = {p for p in set_paths if not p.startswith(under)}
        touched = [(ly, {p for p in ps if not p.startswith(under)}) for ly, ps in touched]
        set_paths |= _paths(value, keys)
    touched.append(("set", set_paths))
    if loaded is not None and named is not None:
        market = cast("dict[str, object]", raw["market"])
        market.pop("pack")  # the ref is never saved; the pack_id replaces it
        market["pack_id"] = loaded.pack_id
        touched.append((named[1], {"market.pack_id"}))
    if named_profile is not None:
        cast("dict[str, object]", raw["market"]).pop("profile")  # the path is never saved
    try:
        config = RunConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(_describe_errors(exc)) from exc
    sources: dict[str, Layer] = {}
    for leaf in _saved_leaves(config):
        sources[leaf] = "default"
        for layer, paths in touched:
            if any(_touches(leaf, p) for p in paths):
                sources[leaf] = layer
    if config.costs.fees == "charges":  # built once here so a bad row fails at load
        _charge_schedule(
            config,
            () if loaded is None else loaded.charges,
            _charge_origin(sources),
            pack_rows_known=loaded is not None or config.market.pack_id is None,
        )
    return config, sources, loaded


def load_config_layers(
    path: Path | None = None,
    overrides: Sequence[str] = (),
    *,
    pack: Mapping[str, object] | None = None,
    profile: Mapping[str, object] | None = None,
) -> tuple[RunConfig, dict[str, Layer]]:
    """Merge pack, profile, file, overrides (later wins), validate once, and say who set what.

    The sources map each dotted leaf key of the saved config to the last layer that set it,
    else "default"; a list or inline-table value is one leaf. Without `pack`, a `market.pack`
    ref in the file or overrides is loaded as the pack layer and replaced by `market.pack_id`;
    likewise a `market.profile` path is read as the profile layer and dropped.
    A `profile=` mapping is trusted as given: only a profile file is held to PROFILE_KEYS."""
    return _load_layers(path, overrides, pack, profile)[:2]


def load_run_layers(
    path: Path | None = None, overrides: Sequence[str] = ()
) -> tuple[RunConfig, dict[str, Layer], "Pack | None"]:
    """`load_config_layers`, also returning the pack `market.pack` named (for `bt run`'s copy)."""
    return _load_layers(path, overrides, None, None)


def load_config(path: Path | None = None, overrides: Sequence[str] = ()) -> RunConfig:
    """Load a TOML file (or start empty), apply `a.b=v` overrides in order, validate once."""
    return load_config_layers(path, overrides)[0]


_SET_EXAMPLES: Final = {
    "run.strategy": "buy_hold",
    "run.start": "2022-01-01",
    "run.end": "2024-12-31",
}


_UNION_TAGS: Final = frozenset(("none", "per_disposal", "yearly_net", "plugin", "assumed"))


def _untagged(loc: Sequence[int | str]) -> list[str]:
    """An error location without the discriminator tag pydantic adds after `tax` / `ramp`."""
    out: list[str] = []
    for part in loc:
        if out and out[-1] in ("tax", "ramp") and part in _UNION_TAGS:
            continue
        out.append(str(part))
    return out


def _describe_errors(exc: ValidationError) -> str:
    """One line for a failed validation: missing keys with a `--set` example, then the rest."""
    missing: list[str] = []
    other: list[str] = []
    for err in exc.errors():
        key = ".".join(_untagged(err["loc"]))
        if err["type"] == "missing" and key == "run":
            missing += [k for k in _SET_EXAMPLES if k not in missing]
        elif err["type"] == "missing":
            missing.append(key)
        else:
            other.append(f"{key}: {err['msg']}")
    parts: list[str] = []
    if missing:
        hints = ", ".join(f"--set {k}={_SET_EXAMPLES.get(k, 'VALUE')}" for k in missing)
        parts.append(f"missing required key(s) {', '.join(missing)}; set with {hints}")
    parts += other
    return "invalid run config: " + "; ".join(parts)


_PARAMS_ADAPTER: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])


def resolve_config(config: RunConfig) -> RunConfig:
    """Canonical form: params filled from the strategy's defaults, symbols sorted; a universe with
    only one of spot / perp becomes the classic kind + symbols form."""
    cls = get_strategy(config.run.strategy, config.run.strategies)
    dumped = build_params(cls, config.params).model_dump(mode="json")
    _check_json(dumped)
    try:
        params = _PARAMS_ADAPTER.validate_python(dumped)
    except ValidationError as exc:
        raise ConfigError(f"resolved params are not JSON values: {exc}") from exc
    u = config.universe
    if u.spot and u.perp:  # mixed: stays in list form, sorted
        universe = u.model_copy(
            update={"spot": tuple(sorted(u.spot)), "perp": tuple(sorted(u.perp))}
        )
    elif u.spot or u.perp:  # one list: the classic form, so the hash equals the classic config's
        kind: Market = "spot" if u.spot else "perp"
        universe = u.model_copy(
            update={
                "symbols": tuple(sorted(u.spot or u.perp)),
                "kind": kind,
                "spot": (),
                "perp": (),
            }
        )
    else:
        universe = u.model_copy(update={"symbols": tuple(sorted(u.symbols))})
    if u.signals:
        universe = universe.model_copy(update={"signals": tuple(sorted(u.signals))})
    return config.model_copy(update={"params": params, "universe": universe})


_ESCAPES = {
    '"': '\\"',
    "\\": "\\\\",
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
}


def _str(s: str) -> str:
    out: list[str] = []
    for ch in s:
        o = ord(ch)
        if ch in _ESCAPES:
            out.append(_ESCAPES[ch])
        elif 0x20 <= o < 0x7F:
            out.append(ch)
        elif o <= 0xFFFF:
            out.append(f"\\u{o:04X}")
        else:
            out.append(f"\\U{o:08X}")
    return '"' + "".join(out) + '"'


def _key(k: str) -> str:
    return k if _BARE_KEY.fullmatch(k) else _str(k)


def _fmt(v: object, sort_keys: bool = False) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        try:
            return str(v)
        except ValueError as exc:  # a hex literal gets past the parser's digit limit
            raise ConfigError(f"integer too large: {exc}") from exc
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, str):
        return _str(v)
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, list | tuple):
        return "[" + ", ".join(_fmt(x, sort_keys) for x in cast("Sequence[object]", v)) + "]"
    if isinstance(v, dict):
        d = cast("dict[str, object]", v)
        items = sorted(d.items()) if sort_keys else list(d.items())
        if not items:
            return "{}"
        return "{ " + ", ".join(f"{_key(k)} = {_fmt(x, sort_keys)}" for k, x in items) + " }"
    raise ConfigError(f"cannot write {type(v).__name__} to TOML")


def config_to_toml(config: RunConfig) -> str:
    """Deterministic TOML for `config`; every key written, round-trips through RunConfig."""
    data = config.model_dump(mode="python")
    sections: list[str] = []
    names = ["run", "universe", "params", "costs", "engine"]
    if "data" in data:
        names.append("data")
    for name in names:
        body: dict[str, object] = data[name]
        sort = name == "params"
        lines = [f"[{name}]"] + [f"{_key(k)} = {_fmt(v, sort)}" for k, v in body.items()]
        sections.append("\n".join(lines))
    if "market" in data:
        market: dict[str, object] = data["market"]
        if "pack_id" in market:
            sections.append(f"[market]\npack_id = {_fmt(market['pack_id'])}")
        if "calendar" in market:
            cal = cast("dict[str, object]", market["calendar"])
            lines = ["[market.calendar]"] + [f"{_key(k)} = {_fmt(v, True)}" for k, v in cal.items()]
            sections.append("\n".join(lines))
    research: dict[str, object] = data["research"]
    sections.append(f"[research]\nregimes = {_fmt(research['regimes'])}")
    for sub in ("splits", "walk", "gate"):
        body = cast("dict[str, object]", research[sub])
        sections.append(
            "\n".join([f"[research.{sub}]"] + [f"{_key(k)} = {_fmt(v)}" for k, v in body.items()])
        )
    return "\n\n".join(sections) + "\n"
