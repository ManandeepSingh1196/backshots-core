"""Rules-based tax: buckets, a loss offset table and the yearly assessment.

The maths of `docs/multi-market.md` ("Tax"): pure functions over signed gains that the caller
has already worked out. Every number comes from the rules and the profile values given; amounts
are never rounded. A tax year is an integer label chosen by the caller.
"""

import calendar
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Final, Literal, cast

from bt.core.errors import ConfigError, InvariantError
from bt.core.types import InstrumentKind

__all__ = [
    "BucketYear",
    "GainItem",
    "Holding",
    "Netting",
    "OpeningLoss",
    "TaxBucket",
    "TaxOffset",
    "TaxRules",
    "YearAssessment",
    "assess_years",
    "parse_tax_rules",
]

Netting = Literal["per_disposal", "per_tax_year"]

_BUCKET_KEYS: Final = frozenset(
    {
        "name",
        "kinds",
        "intraday",
        "held_more_than",
        "netting",
        "rate",
        "multiplier",
        "exemption",
        "carry_forward_years",
    }
)
_LATER: Final = frozenset({"effective_from", "source", "includes", "withholding"})
_KINDS: Final = frozenset(k.value for k in InstrumentKind)
# A carried loss no bigger than this is float residue: absolute, or relative to the loss as made
# (for an opening loss, to the amount passed in).
_ZERO: Final = 1e-9
_ZERO_REL: Final = 1e-12


@dataclass(frozen=True, slots=True)
class Holding:
    """A holding period. Invariants (`ConfigError` otherwise): exactly one of `months` and
    `days` is set, an int `>= 1`."""

    months: int | None
    days: int | None

    def __post_init__(self) -> None:
        given = [v for v in (self.months, self.days) if v is not None]
        if len(given) != 1 or type(given[0]) is not int or given[0] < 1:
            raise ConfigError("held_more_than needs exactly one of months and days, an int >= 1")

    def exceeded(self, opened: date, closed: date) -> bool:
        """Held strictly longer than this. Months are calendar months; a period that would end
        on a day its last month lacks ends on that month's last day."""
        if self.months is None:
            return (closed - opened).days > cast(int, self.days)
        year, month = divmod(opened.year * 12 + opened.month - 1 + self.months, 12)
        if year > date.max.year:
            return False
        last = calendar.monthrange(year, month + 1)[1]
        return closed > date(year, month + 1, min(opened.day, last))


@dataclass(frozen=True, slots=True)
class TaxBucket:
    """One kind of taxed gain.

    Invariants (`ConfigError` otherwise): `name` is non-empty; `kinds` is `("*",)` or distinct
    instrument kinds; `intraday` `None` means any; `0 <= rate < 1`, `multiplier >= 0` and
    `rate * multiplier < 1`; `exemption >= 0` (a yearly amount); `carry_forward_years` is an
    int `>= 0`, and 0 for a `per_disposal` bucket; all numbers finite.
    """

    name: str
    kinds: tuple[str, ...]
    intraday: bool | None
    held_more_than: Holding | None
    netting: Netting
    rate: float
    multiplier: float
    exemption: float
    carry_forward_years: int

    def __post_init__(self) -> None:
        if not self.name:
            raise ConfigError("name must be a non-empty string")
        if not self.kinds or (
            self.kinds != ("*",)
            and (len(set(self.kinds)) != len(self.kinds) or not set(self.kinds) <= _KINDS)
        ):
            raise ConfigError(f"kinds must be ['*'] or distinct kinds from {sorted(_KINDS)}")
        if self.netting not in ("per_disposal", "per_tax_year"):
            raise ConfigError("netting must be per_disposal or per_tax_year")
        if not 0 <= self.rate < 1:  # also refuses nan
            raise ConfigError(f"rate must satisfy 0 <= rate < 1, got {self.rate}")
        if not (math.isfinite(self.multiplier) and self.multiplier >= 0):
            raise ConfigError(f"multiplier must be >= 0, got {self.multiplier}")
        if self.rate * self.multiplier >= 1:
            raise ConfigError("rate * multiplier must be below 1")
        if not (math.isfinite(self.exemption) and self.exemption >= 0):
            raise ConfigError(f"exemption must be >= 0, got {self.exemption}")
        if type(self.carry_forward_years) is not int or self.carry_forward_years < 0:
            raise ConfigError("carry_forward_years must be an int >= 0")
        if self.netting == "per_disposal" and self.carry_forward_years:
            raise ConfigError("carry_forward_years must be 0 for a per_disposal bucket")


@dataclass(frozen=True, slots=True)
class TaxOffset:
    """Losses of bucket `loss` may reduce gains of bucket `gain`, never the reverse. Checked
    against the buckets by `TaxRules`."""

    loss: str
    gain: str


@dataclass(frozen=True, slots=True)
class TaxRules:
    """Buckets and offsets, both in the order they are applied.

    Invariants (`ConfigError` otherwise): there is at least one bucket and names are distinct;
    each offset names two different existing `per_tax_year` buckets; no offset is repeated.
    """

    buckets: tuple[TaxBucket, ...]
    offsets: tuple[TaxOffset, ...]

    def __post_init__(self) -> None:
        if not self.buckets:
            raise ConfigError("tax.buckets: at least one bucket is required")
        by_name: dict[str, TaxBucket] = {}
        for i, b in enumerate(self.buckets):
            if b.name in by_name:
                raise ConfigError(f"tax.buckets[{i}] ({b.name}): duplicate name")
            by_name[b.name] = b
        for i, o in enumerate(self.offsets):
            lab = f"tax.offsets[{i}] ({o.loss} -> {o.gain})"
            if o.loss == o.gain:
                raise ConfigError(f"{lab}: loss and gain must be different buckets")
            for name in (o.loss, o.gain):
                if name not in by_name:
                    raise ConfigError(f"{lab}: unknown bucket {name!r}")
                if by_name[name].netting == "per_disposal":
                    raise ConfigError(f"{lab}: {name!r} is per_disposal and cannot be offset")
            if o in self.offsets[:i]:
                raise ConfigError(f"{lab}: duplicate offset")

    def bucket_for(
        self, kind: InstrumentKind, opened: date, closed: date, *, intraday: bool
    ) -> TaxBucket:
        """The first bucket in rule order that matches. `ConfigError` if none does,
        `InvariantError` if `closed` is before `opened` or either is a datetime."""
        if isinstance(opened, datetime) or isinstance(closed, datetime):
            raise InvariantError(f"disposal needs dates, not datetimes: {opened!r}, {closed!r}")
        if closed < opened:
            raise InvariantError(f"disposal closed {closed} before it was opened {opened}")
        for b in self.buckets:
            if (
                (b.kinds == ("*",) or kind.value in b.kinds)
                and (b.intraday is None or b.intraday == intraday)
                and (b.held_more_than is None or b.held_more_than.exceeded(opened, closed))
            ):
                return b
        raise ConfigError(
            f"no tax bucket matches kind {kind.value!r} opened {opened} closed {closed} "
            f"(intraday={intraday})"
        )


@dataclass(frozen=True, slots=True)
class GainItem:
    """A signed gain (negative for a loss) of one bucket in one tax year. Checked by
    `assess_years`."""

    year: int
    bucket: str
    amount: float


@dataclass(frozen=True, slots=True)
class OpeningLoss:
    """A loss of `bucket` made in tax year `year`, still unused; `amount` is positive. Checked
    by `assess_years`."""

    bucket: str
    year: int
    amount: float


@dataclass(frozen=True, slots=True)
class BucketYear:
    """One bucket in one tax year.

    Invariants: `gains` and `losses` are the gross sums, both `>= 0`. `offset_used`,
    `carried_used` and `exemption_used` are what reduced this bucket's gain. `taxable` is the
    net gain (`per_disposal`: the gross gains) less those three, `>= 0`, and
    `tax = taxable * rate * multiplier`.
    """

    year: int
    bucket: str
    gains: float
    losses: float
    offset_used: float
    carried_used: float
    exemption_used: float
    taxable: float
    tax: float


@dataclass(frozen=True, slots=True)
class YearAssessment:
    """One tax year. Invariants: `buckets` has every bucket of the rules, in rule order; `tax`
    is their sum; `carried_out` holds the losses still usable next year, by year and then rule
    order, and can be passed back as opening losses."""

    year: int
    buckets: tuple[BucketYear, ...]
    tax: float
    carried_out: tuple[OpeningLoss, ...]


# --- parsing ---------------------------------------------------------------------------------


def _table(v: object, lab: str) -> Mapping[str, object]:
    if not isinstance(v, Mapping):
        raise ConfigError(f"{lab}: must be a table")
    return cast("Mapping[str, object]", v)


def _seq(v: object, lab: str) -> Sequence[object]:
    if isinstance(v, str | bytes) or not isinstance(v, Sequence):
        raise ConfigError(f"{lab}: must be an array")
    return cast("Sequence[object]", v)


def _keys(table: Mapping[str, object], known: frozenset[str], lab: str) -> None:
    for key in table:
        if key in _LATER:
            raise ConfigError(f"{lab}: {key!r} is not supported yet")
        if key not in known:
            raise ConfigError(f"{lab}: unknown key {key!r}")


def _number(v: object, key: str) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float):
        raise ConfigError(f"{key} must be a finite number, got {v!r}")
    try:
        number = float(v)
    except OverflowError:  # an int too large for a float
        raise ConfigError(f"{key} is too large to be a number") from None
    if not math.isfinite(number):
        raise ConfigError(f"{key} must be a finite number, got {v!r}")
    return number


def _value(v: object, key: str, profile: Mapping[str, float]) -> float:
    """A number, or `"profile:<key>"` looked up in the profile."""
    if isinstance(v, str) and v.startswith("profile:"):
        name = v.removeprefix("profile:")
        if name not in profile:
            raise ConfigError(f"{key} needs profile key {name!r}, which is not set")
        v = profile[name]
    return _number(v, key)


def _holding(v: object) -> Holding:
    table = _table(v, "held_more_than")
    _keys(table, frozenset({"months", "days"}), "held_more_than")
    return Holding(cast("int | None", table.get("months")), cast("int | None", table.get("days")))


def _bucket(row: Mapping[str, object], profile: Mapping[str, float]) -> TaxBucket:
    for key in ("name", "netting", "rate"):
        if key not in row:
            raise ConfigError(f"{key} is required")
    name = row["name"]
    if not isinstance(name, str):
        raise ConfigError("name must be a non-empty string")
    kinds = _seq(row.get("kinds", ("*",)), "kinds")
    if not all(isinstance(k, str) for k in kinds):
        raise ConfigError("kinds must be strings")
    intraday = row.get("intraday", "any")
    if not (intraday == "any" or isinstance(intraday, bool)):
        raise ConfigError('intraday must be "any", true or false')
    return TaxBucket(
        name=name,
        kinds=tuple(cast("Sequence[str]", kinds)),
        intraday=intraday if isinstance(intraday, bool) else None,
        held_more_than=_holding(row["held_more_than"]) if "held_more_than" in row else None,
        netting=cast(Netting, row["netting"]),
        rate=_value(row["rate"], "rate", profile),
        multiplier=_number(row.get("multiplier", 1.0), "multiplier"),
        exemption=_value(row.get("exemption", 0), "exemption", profile),
        carry_forward_years=cast(int, row.get("carry_forward_years", 0)),
    )


def parse_tax_rules(raw: Mapping[str, object], profile: Mapping[str, float]) -> TaxRules:
    """Validate `{"buckets": [...], "offsets": [...]}`; `ConfigError` naming the row.

    `rate` and `exemption` may be `"profile:<key>"`, looked up in `profile`.
    """
    _keys(raw, frozenset({"buckets", "offsets"}), "tax")
    buckets: list[TaxBucket] = []
    for i, entry in enumerate(_seq(raw.get("buckets"), "tax.buckets")):
        lab = f"tax.buckets[{i}]"
        row = _table(entry, lab)
        name = row.get("name")
        if isinstance(name, str) and name:
            lab += f" ({name})"
        _keys(row, _BUCKET_KEYS, lab)
        try:
            buckets.append(_bucket(row, profile))
        except ConfigError as e:
            raise ConfigError(f"{lab}: {e}") from e
    offsets: list[TaxOffset] = []
    for i, entry in enumerate(_seq(raw.get("offsets", ()), "tax.offsets")):
        lab = f"tax.offsets[{i}]"
        row = _table(entry, lab)
        _keys(row, frozenset({"loss", "gain"}), lab)
        loss, gain = row.get("loss"), row.get("gain")
        if not (isinstance(loss, str) and isinstance(gain, str)):
            raise ConfigError(f"{lab}: loss and gain must be bucket names")
        offsets.append(TaxOffset(loss, gain))
    return TaxRules(tuple(buckets), tuple(offsets))


# --- assessment ------------------------------------------------------------------------------


def _sum(values: Iterable[float]) -> float:
    try:
        return math.fsum(values)
    except OverflowError:
        raise InvariantError("tax amounts are too large to add up") from None


def assess_years(
    rules: TaxRules,
    items: Sequence[GainItem],
    opening: Sequence[OpeningLoss] = (),
    *,
    through: int | None = None,
) -> tuple[YearAssessment, ...]:
    """Work out every tax year from the first item (without items: the year after the latest
    opening loss) to `through` (by default the last item), years without items included.
    Without items the result is empty unless there are opening losses and `through`.

    In each year: net each `per_tax_year` bucket (`per_disposal` buckets ignore losses); set
    this year's losses against this year's gains in offset-table order; then carried losses,
    oldest year first and then in rule order, against their own bucket and then its offset
    targets; then the exemption. A loss of year Y is usable up to and including year
    `Y + carry_forward_years`; expired opening losses are ignored. `InvariantError` for a
    non-finite amount, an unknown bucket, an opening amount `<= 0`, an opening loss of a
    `per_disposal` bucket or one not from before the first assessed year, or a `through` before
    the last item (without items: before the first assessed year).
    """
    index = {b.name: i for i, b in enumerate(rules.buckets)}
    for entry in (*items, *opening):
        if entry.bucket not in index:
            raise InvariantError(f"unknown tax bucket {entry.bucket!r} in {entry}")
        if not math.isfinite(entry.amount):
            raise InvariantError(f"non-finite amount in {entry}")
    for o in opening:
        if o.amount <= 0:
            raise InvariantError(f"an opening loss amount must be > 0: {o}")
        if rules.buckets[index[o.bucket]].netting == "per_disposal":
            raise InvariantError(
                f"bucket {o.bucket!r} is per_disposal and takes no opening loss: {o}"
            )

    amounts: dict[tuple[int, str], list[float]] = {}
    for item in items:
        amounts.setdefault((item.year, item.bucket), []).append(item.amount)
    if items:
        first = min(item.year for item in items)
        last = max(item.year for item in items)
    elif opening and through is not None:
        first = last = max(o.year for o in opening) + 1
    else:
        return ()
    if through is not None:
        if through < last:
            raise InvariantError(f"through={through} is before the last year to assess, {last}")
        last = through
    if any(o.year >= first for o in opening):
        raise InvariantError(f"an opening loss must be from before the first year, {first}")

    # unused losses, keyed (year made, bucket position) so that sorting gives the order of use
    carried: dict[tuple[int, int], float] = {}
    residue: dict[tuple[int, int], float] = {}
    for year, i in {(o.year, index[o.bucket]) for o in opening}:
        if year + rules.buckets[i].carry_forward_years >= first:
            carried[year, i] = _sum(
                o.amount for o in opening if (o.year, index[o.bucket]) == (year, i)
            )
            residue[year, i] = max(_ZERO, _ZERO_REL * carried[year, i])

    out: list[YearAssessment] = []
    for year in range(first, last + 1):
        gains: dict[str, float] = {}
        losses: dict[str, float] = {}
        gain_left: dict[str, float] = {}
        loss_left: dict[str, float] = {}
        for b in rules.buckets:
            values = amounts.get((year, b.name), [])
            gains[b.name] = _sum(v for v in values if v > 0)
            losses[b.name] = _sum(-v for v in values if v < 0)
            net = _sum(values)
            per_year = b.netting == "per_tax_year"
            gain_left[b.name] = max(net, 0.0) if per_year else gains[b.name]
            loss_left[b.name] = max(-net, 0.0) if per_year else 0.0
        made_now = dict(loss_left)  # before offsets eat into them

        offset_used = dict.fromkeys(index, 0.0)
        for o in rules.offsets:
            used = min(loss_left[o.loss], gain_left[o.gain])
            loss_left[o.loss] -= used
            gain_left[o.gain] -= used
            offset_used[o.gain] += used

        carried_used = dict.fromkeys(index, 0.0)
        for key in sorted(carried):
            name = rules.buckets[key[1]].name
            for target in (name, *(o.gain for o in rules.offsets if o.loss == name)):
                used = min(carried[key], gain_left[target])
                carried[key] -= used
                gain_left[target] -= used
                carried_used[target] += used

        rows: list[BucketYear] = []
        for i, b in enumerate(rules.buckets):
            exempt = min(b.exemption, gain_left[b.name])
            taxable = gain_left[b.name] - exempt
            rows.append(
                BucketYear(
                    year=year,
                    bucket=b.name,
                    gains=gains[b.name],
                    losses=losses[b.name],
                    offset_used=offset_used[b.name],
                    carried_used=carried_used[b.name],
                    exemption_used=exempt,
                    taxable=taxable,
                    tax=taxable * b.rate * b.multiplier,
                )
            )
            carried[year, i] = loss_left[b.name]
            residue[year, i] = max(_ZERO, _ZERO_REL * made_now[b.name])

        carried = {
            (made, i): left
            for (made, i), left in carried.items()
            if left > residue[made, i] and made + rules.buckets[i].carry_forward_years > year
        }
        out.append(
            YearAssessment(
                year=year,
                buckets=tuple(rows),
                tax=_sum(r.tax for r in rows),
                carried_out=tuple(
                    OpeningLoss(rules.buckets[i].name, made, left)
                    for (made, i), left in sorted(carried.items())
                ),
            )
        )
    return tuple(out)
