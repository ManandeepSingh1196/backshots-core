"""Design/validation/holdout boundaries, access guard, walk-forward folds and regimes.

Pure date arithmetic: no I/O, no clock.
"""

import calendar
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Final, Literal

from bt.core.errors import ConfigError, DataSplitError

if TYPE_CHECKING:
    from bt.runs.config import RunConfig

DataAccess = Literal["design", "validation", "holdout"]
ResearchAccess = Literal["design", "validation"]
DESIGN_END: Final = date(2023, 12, 31)
VALIDATION_START: Final = date(2024, 1, 1)
VALIDATION_END: Final = date(2025, 12, 31)
HOLDOUT_START: Final = date(2026, 1, 1)


def _require_date(value: object, name: str) -> None:
    # datetime subclasses date, so isinstance(date) alone would let it through
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ConfigError(f"{name} must be a date, not {type(value).__name__}")


@dataclass(frozen=True, slots=True)
class Splits:
    """Design / validation / holdout boundaries.

    Invariants: frozen; design_end < validation_end; validation starts the day after
    design_end and the holdout the day after validation_end; both are plain dates.
    """

    design_end: date
    validation_end: date

    def __post_init__(self) -> None:
        _require_date(self.design_end, "design_end")
        _require_date(self.validation_end, "validation_end")
        if self.design_end >= self.validation_end:
            raise ConfigError(
                f"design_end {self.design_end} must be before validation_end {self.validation_end}"
            )

    @property
    def validation_start(self) -> date:
        return self.design_end + timedelta(days=1)

    @property
    def holdout_start(self) -> date:
        return self.validation_end + timedelta(days=1)

    @property
    def is_default(self) -> bool:
        return self == DEFAULT_SPLITS

    @classmethod
    def from_config(cls, config: "RunConfig") -> "Splits":
        """The splits a run config declares."""
        s = config.research.splits
        return cls(s.design_end, s.validation_end)


DEFAULT_SPLITS: Final = Splits(DESIGN_END, VALIDATION_END)


def splits_lines(splits: Splits) -> list[str]:
    """Report lines naming the active splits; custom splits add the user-declared warning."""
    kind = "default" if splits.is_default else "custom"
    out = [
        f"splits ({kind}): design to {splits.design_end}, validation to {splits.validation_end}, "
        f"holdout from {splits.holdout_start}"
    ]
    if not splits.is_default:
        out.append(
            "splits declared by the user: the holdout guard protects only these dates, "
            "not the data's own history"
        )
    return out


def dataset_of(day: date, *, splits: Splits = DEFAULT_SPLITS) -> DataAccess:
    """Return the data set a calendar day belongs to."""
    _require_date(day, "day")
    if day <= splits.design_end:
        return "design"
    if day <= splits.validation_end:
        return "validation"
    return "holdout"


def check_window(
    start: date, end: date, access: DataAccess, *, splits: Splits = DEFAULT_SPLITS
) -> None:
    """Raise DataSplitError if `end` is beyond what `access` allows.

    Only `end` is compared: nothing can reach forward of it, and warmup goes backward.
    """
    _require_date(start, "start")
    _require_date(end, "end")
    allowed: dict[str, date | None] = {
        "design": splits.design_end,
        "validation": splits.validation_end,
        "holdout": None,
    }
    if access not in allowed:
        raise ConfigError(f"unknown data access {access!r}")
    if start > end:
        raise ConfigError(f"window start {start} is after end {end}")
    limit = allowed[access]
    if limit is not None and end > limit:
        raise DataSplitError(
            f"window ends {end}, beyond the {access} set (last day {limit}); "
            f"it reaches the {dataset_of(end, splits=splits)} set"
        )


def check_research_access(
    start: date, end: date, access: ResearchAccess, *, splits: Splits = DEFAULT_SPLITS
) -> None:
    """check_window, and DataSplitError on the literal "holdout" whatever the window."""
    literal = str(access)  # the type excludes "holdout"; callers may still pass it
    if literal == "holdout":
        raise DataSplitError("research entry points never run on the holdout set")
    check_window(start, end, access, splits=splits)


@dataclass(frozen=True, slots=True)
class Fold:
    """One walk-forward fold. Invariants: train_end + 1 day == test_start; test follows train."""

    index: int
    train_start: date
    train_end: date  # inclusive
    test_start: date
    test_end: date  # inclusive


def add_months(day: date, months: int) -> date:
    """Add whole months, clamping the day to the target month's length."""
    _require_date(day, "day")
    if isinstance(months, bool):
        raise ConfigError("months must be an int, not bool")
    index = day.year * 12 + (day.month - 1) + months
    year, month0 = divmod(index, 12)
    month = month0 + 1
    if not 1 <= year <= 9999:
        raise ConfigError(f"add_months result out of range: year {year}")
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def walk_forward_folds(
    start: date, end: date, train_months: int = 24, test_months: int = 6
) -> tuple[Fold, ...]:
    """Rolling folds; every date is computed from `start`, never from a previous fold."""
    _require_date(start, "start")
    _require_date(end, "end")
    for name, n in (("train_months", train_months), ("test_months", test_months)):
        if isinstance(n, bool) or n < 1:
            raise ConfigError(f"{name} must be an int >= 1, got {n!r}")
    one = timedelta(days=1)
    folds: list[Fold] = []
    k = 0
    while True:
        test_start = add_months(start, train_months + k * test_months)
        test_end = add_months(start, train_months + (k + 1) * test_months) - one
        if test_end > end:
            break
        folds.append(
            Fold(
                index=k,
                train_start=add_months(start, k * test_months),
                train_end=test_start - one,
                test_start=test_start,
                test_end=test_end,
            )
        )
        k += 1
    if not folds:
        raise ConfigError(
            f"no walk-forward fold fits {start}..{end} "
            f"(train_months={train_months}, test_months={test_months})"
        )
    return tuple(folds)


@dataclass(frozen=True, slots=True)
class Regime:
    """A named market regime. Invariant: start <= end, both inclusive."""

    name: str
    start: date
    end: date


REGIMES: Final[tuple[Regime, ...]] = (
    Regime("2020-21 bull", date(2020, 1, 1), date(2021, 12, 31)),
    Regime("2022 bear", date(2022, 1, 1), date(2022, 12, 31)),
    Regime("2023-24 recovery", date(2023, 1, 1), date(2024, 12, 31)),
    Regime("2025 (holdout excluded)", date(2025, 1, 1), VALIDATION_END),
)
