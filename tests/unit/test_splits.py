from datetime import UTC, date, datetime, timedelta
from itertools import pairwise

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bt.core.errors import ConfigError, DataSplitError, ResearchError
from bt.research.splits import (
    DEFAULT_SPLITS,
    REGIMES,
    VALIDATION_END,
    Splits,
    add_months,
    check_research_access,
    check_window,
    dataset_of,
    splits_lines,
    walk_forward_folds,
)

D = date
S = D(2020, 1, 1)


def test_dataset_of_boundaries() -> None:
    assert dataset_of(D(2023, 12, 31)) == "design"
    assert dataset_of(D(2024, 1, 1)) == "validation"
    assert dataset_of(D(2025, 12, 31)) == "validation"
    assert dataset_of(D(2026, 1, 1)) == "holdout"


def test_error_hierarchy() -> None:
    assert issubclass(DataSplitError, ResearchError)


def test_check_window_boundaries() -> None:
    check_window(S, D(2023, 12, 31), "design")
    with pytest.raises(DataSplitError):
        check_window(S, D(2024, 1, 1), "design")
    check_window(S, D(2025, 12, 31), "validation")
    with pytest.raises(DataSplitError):
        check_window(S, D(2026, 1, 1), "validation")
    check_window(S, D(2026, 1, 1), "holdout")


def test_check_window_config_errors() -> None:
    with pytest.raises(ConfigError):
        check_window(D(2021, 1, 2), D(2021, 1, 1), "design")
    with pytest.raises(ConfigError):
        check_window(S, D(2021, 1, 1), "bogus")  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        check_window(datetime(2020, 1, 1, tzinfo=UTC), D(2021, 1, 1), "design")
    with pytest.raises(ConfigError):
        check_window(S, datetime(2021, 1, 1, tzinfo=UTC), "design")


def test_check_research_access_refuses_holdout() -> None:
    with pytest.raises(DataSplitError):
        check_research_access(D(2021, 1, 1), D(2021, 2, 1), "holdout")  # type: ignore[arg-type]
    check_research_access(D(2021, 1, 1), D(2021, 2, 1), "design")
    with pytest.raises(DataSplitError):
        check_research_access(D(2021, 1, 1), D(2024, 2, 1), "design")


def test_add_months() -> None:
    assert add_months(D(2024, 1, 31), 1) == D(2024, 2, 29)
    assert add_months(D(2023, 1, 31), 1) == D(2023, 2, 28)
    assert add_months(D(2023, 11, 15), 2) == D(2024, 1, 15)
    assert add_months(D(2023, 12, 11), 24) == D(2025, 12, 11)
    with pytest.raises(ConfigError):
        add_months(D(2023, 1, 1), True)
    with pytest.raises(ConfigError):
        add_months(datetime(2023, 1, 1, tzinfo=UTC), 1)


def test_folds_standard() -> None:
    folds = walk_forward_folds(D(2022, 1, 1), D(2025, 12, 31))
    got = [(f.train_start, f.train_end, f.test_start, f.test_end) for f in folds]
    assert got == [
        (D(2022, 1, 1), D(2023, 12, 31), D(2024, 1, 1), D(2024, 6, 30)),
        (D(2022, 7, 1), D(2024, 6, 30), D(2024, 7, 1), D(2024, 12, 31)),
        (D(2023, 1, 1), D(2024, 12, 31), D(2025, 1, 1), D(2025, 6, 30)),
        (D(2023, 7, 1), D(2025, 6, 30), D(2025, 7, 1), D(2025, 12, 31)),
    ]
    assert [f.index for f in folds] == [0, 1, 2, 3]


def test_folds_mid_month_start() -> None:
    folds = walk_forward_folds(D(2020, 12, 11), D(2023, 12, 31))
    got = [(f.train_start, f.train_end, f.test_start, f.test_end) for f in folds]
    assert got == [
        (D(2020, 12, 11), D(2022, 12, 10), D(2022, 12, 11), D(2023, 6, 10)),
        (D(2021, 6, 11), D(2023, 6, 10), D(2023, 6, 11), D(2023, 12, 10)),
    ]


def test_folds_clamped_day() -> None:
    folds = walk_forward_folds(D(2023, 1, 31), D(2023, 6, 30), 2, 1)
    assert [(f.test_start, f.test_end) for f in folds] == [
        (D(2023, 3, 31), D(2023, 4, 29)),
        (D(2023, 4, 30), D(2023, 5, 30)),
        (D(2023, 5, 31), D(2023, 6, 29)),
    ]
    assert [f.train_end for f in folds] == [D(2023, 3, 30), D(2023, 4, 29), D(2023, 5, 30)]


def test_folds_errors() -> None:
    with pytest.raises(ConfigError):
        walk_forward_folds(D(2022, 1, 1), D(2023, 6, 30))
    with pytest.raises(ConfigError):
        walk_forward_folds(D(2022, 1, 1), D(2025, 12, 31), 0, 6)
    with pytest.raises(ConfigError):
        walk_forward_folds(D(2022, 1, 1), D(2025, 12, 31), 24, 0)


def test_regimes() -> None:
    assert len(REGIMES) == 4
    assert REGIMES[0].start == D(2020, 1, 1)
    for prev, nxt in pairwise(REGIMES):
        assert nxt.start == prev.end + timedelta(days=1)
    assert REGIMES[0].name == "2020-21 bull"
    assert REGIMES[-1].end == VALIDATION_END
    assert max(r.end for r in REGIMES) == VALIDATION_END


@given(
    start=st.dates(min_value=D(2015, 1, 1), max_value=D(2030, 12, 31)),
    train=st.integers(1, 36),
    test=st.integers(1, 12),
    span=st.integers(0, 60),
)
def test_fold_properties(start: date, train: int, test: int, span: int) -> None:
    end = add_months(start, train + span)
    try:
        folds = walk_forward_folds(start, end, train, test)
    except ConfigError:
        return
    one = timedelta(days=1)
    for f in folds:
        assert f.train_end < f.test_start
        assert f.train_start <= f.train_end
        assert f.test_start <= f.test_end <= end
    for a, b in pairwise(folds):
        assert b.test_start == a.test_end + one


CUSTOM = Splits(D(2020, 12, 31), D(2021, 12, 31))


def test_default_splits_are_todays_constants() -> None:
    assert Splits(D(2023, 12, 31), D(2025, 12, 31)) == DEFAULT_SPLITS
    assert DEFAULT_SPLITS.validation_start == D(2024, 1, 1)
    assert DEFAULT_SPLITS.holdout_start == D(2026, 1, 1)
    assert DEFAULT_SPLITS.is_default
    assert dataset_of(D(2026, 1, 1)) == "holdout"
    assert dataset_of(D(2026, 1, 1), splits=DEFAULT_SPLITS) == "holdout"


@pytest.mark.parametrize(
    ("design_end", "validation_end"),
    [(D(2021, 12, 31), D(2021, 12, 31)), (D(2022, 1, 1), D(2021, 12, 31))],
)
def test_splits_need_design_before_validation(design_end: date, validation_end: date) -> None:
    with pytest.raises(ConfigError):
        Splits(design_end, validation_end)


def test_dataset_of_custom_splits() -> None:
    assert dataset_of(D(2020, 12, 31), splits=CUSTOM) == "design"
    assert dataset_of(D(2021, 1, 1), splits=CUSTOM) == "validation"
    assert dataset_of(D(2021, 12, 31), splits=CUSTOM) == "validation"
    assert dataset_of(D(2022, 1, 1), splits=CUSTOM) == "holdout"
    assert dataset_of(D(2022, 1, 1)) == "design"  # the defaults still apply without splits


def test_check_window_custom_splits_boundaries() -> None:
    check_window(S, D(2020, 12, 31), "design", splits=CUSTOM)
    with pytest.raises(DataSplitError):
        check_window(S, D(2021, 1, 1), "design", splits=CUSTOM)
    check_window(S, D(2021, 12, 31), "validation", splits=CUSTOM)
    with pytest.raises(DataSplitError, match="holdout"):
        check_window(S, D(2022, 1, 1), "validation", splits=CUSTOM)
    check_window(S, D(2022, 1, 1), "holdout", splits=CUSTOM)
    with pytest.raises(DataSplitError):
        check_research_access(S, D(2022, 1, 1), "validation", splits=CUSTOM)
    with pytest.raises(DataSplitError):
        check_research_access(S, D(2021, 12, 31), "holdout", splits=CUSTOM)  # pyright: ignore[reportArgumentType]


def test_splits_lines_default_and_custom() -> None:
    (line,) = splits_lines(DEFAULT_SPLITS)
    assert line == (
        "splits (default): design to 2023-12-31, validation to 2025-12-31, holdout from 2026-01-01"
    )
    custom = splits_lines(CUSTOM)
    assert custom[0].startswith("splits (custom): design to 2020-12-31, validation to 2021-12-31")
    assert "holdout from 2022-01-01" in custom[0]
    assert "declared by the user" in custom[1]
