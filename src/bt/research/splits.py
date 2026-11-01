"""Design/validation/holdout boundaries, access guard, walk-forward folds and regimes.

Pure date arithmetic: no I/O, no clock.
"""

import calendar
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Final, Literal

from bt.core.errors import ConfigError, DataSplitError

DataAccess = Literal["design", "validation", "holdout"]
ResearchAccess = Literal["design", "validation"]
DESIGN_END: Final = date(2023, 12, 31)
VALIDATION_START: Final = date(2024, 1, 1)
VALIDATION_END: Final = date(2025, 12, 31)
HOLDOUT_START: Final = date(2026, 1, 1)

_ALLOWED_END: Final[dict[str, date | None]] = {
    "design": DESIGN_END,
    "validation": VALIDATION_END,
    "holdout": None,
}


def _require_date(value: object, name: str) -> None:
    # datetime subclasses date, so isinstance(date) alone would let it through
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ConfigError(f"{name} must be a date, not {type(value).__name__}")


def dataset_of(day: date) -> DataAccess:
    """Return the data set a calendar day belongs to."""
    _require_date(day, "day")
    if day <= DESIGN_END:
        return "design"
    if day <= VALIDATION_END:
        return "validation"
    return "holdout"


def check_window(start: date, end: date, access: DataAccess) -> None:
    """Raise DataSplitError if `end` is beyond what `access` allows.

    Only `end` is compared: nothing can reach forward of it, and warmup goes backward.
    """
    _require_date(start, "start")
    _require_date(end, "end")
    if access not in _ALLOWED_END:
        raise ConfigError(f"unknown data access {access!r}")
    if start > end:
        raise ConfigError(f"window start {start} is after end {end}")
    limit = _ALLOWED_END[access]
    if limit is not None and end > limit:
        raise DataSplitError(
            f"window ends {end}, beyond the {access} set (last day {limit}); "
            f"it reaches the {dataset_of(end)} set"
        )


def check_research_access(start: date, end: date, access: ResearchAccess) -> None:
    """check_window, and DataSplitError on the literal "holdout" whatever the window."""
    literal = str(access)  # the type excludes "holdout"; callers may still pass it
    if literal == "holdout":
        raise DataSplitError("research entry points never run on the holdout set")
    check_window(start, end, access)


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
