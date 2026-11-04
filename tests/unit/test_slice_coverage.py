from datetime import date
from pathlib import Path

import pytest

from bt.core.errors import ResearchError
from bt.data.catalog import Catalog
from bt.research.simulate import check_slice_coverage
from bt.runs.config import RunConfig, load_config
from tests.support.make_crosscheck_fixture import CROSSCHECK_DIR  # data 2023-01-01..2024-02-04

BASE = [
    "run.strategy=ma_cross",
    "run.start=2022-01-01",
    'universe.symbols=["BTCUSDT", "ETHUSDT"]',
    "universe.kind=spot",
]


def cfg(end: str, *extra: str) -> RunConfig:
    return load_config(None, [*BASE, f"run.end={end}", *extra])


def fake_range(mp: pytest.MonkeyPatch, first: date, last: date | None) -> None:
    rng = None if last is None else (first, last)

    def date_range(*_a: object, **_k: object) -> tuple[date, date] | None:
        return rng

    mp.setattr(Catalog, "date_range", date_range)


def test_date_range_of_stored_symbols() -> None:
    cat = Catalog(CROSSCHECK_DIR)
    both = cat.date_range("spot", "1d", ["BTCUSDT", "ETHUSDT"])
    assert both == (date(2023, 1, 1), date(2024, 2, 4))
    assert cat.date_range("spot", "1d", ["BTCUSDT"]) is not None
    assert cat.date_range("spot", "1d", ["DOGEUSDT"]) is None
    assert cat.date_range("spot", "1d", []) is None
    assert cat.date_range("perp", "1d", ["BTCUSDT"]) is None


def test_default_splits_message_with_early_data(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_range(monkeypatch, date(2019, 1, 1), date(2020, 12, 31))
    with pytest.raises(ResearchError) as exc:
        check_slice_coverage(cfg("2025-06-30"), "validation", CROSSCHECK_DIR)
    msg = str(exc.value)
    assert "validation slice 2024-01-01..2025-12-31" in msg
    assert "2019-01-01..2020-12-31" in msg
    assert "the splits are the defaults" in msg


def test_data_ending_before_validation_start(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_range(monkeypatch, date(2022, 1, 1), date(2023, 12, 31))  # last < validation start
    with pytest.raises(ResearchError, match="validation slice"):
        check_slice_coverage(cfg("2025-06-30"), "validation", CROSSCHECK_DIR)
    fake_range(monkeypatch, date(2022, 1, 1), date(2024, 1, 1))  # touches the slice
    check_slice_coverage(cfg("2025-06-30"), "validation", CROSSCHECK_DIR)


def test_custom_splits_message_names_the_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_range(monkeypatch, date(2023, 1, 1), date(2024, 2, 4))
    c = cfg(
        "2024-12-31",
        "research.splits.design_end=2024-06-30",
        "research.splits.validation_end=2024-12-31",
    )
    with pytest.raises(ResearchError, match=r"set research\.splits"):
        check_slice_coverage(c, "validation", CROSSCHECK_DIR)


def test_skip_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # no catalog at all: the data errors that follow speak instead
    check_slice_coverage(cfg("2025-06-30"), "validation", tmp_path / "missing")
    # catalog without the universe's data
    fake_range(monkeypatch, date(2019, 1, 1), None)
    check_slice_coverage(cfg("2025-06-30"), "validation", CROSSCHECK_DIR)


def test_design_only_window_under_validation_access_needs_design_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_range(monkeypatch, date(2022, 1, 1), date(2023, 6, 30))  # design data only
    check_slice_coverage(cfg("2023-06-30"), "validation", CROSSCHECK_DIR)
    with pytest.raises(ResearchError, match="validation slice"):
        check_slice_coverage(cfg("2024-06-30"), "validation", CROSSCHECK_DIR)
    fake_range(monkeypatch, date(2024, 2, 1), date(2024, 3, 1))  # no design data
    with pytest.raises(ResearchError, match="design slice"):
        check_slice_coverage(cfg("2023-06-30"), "validation", CROSSCHECK_DIR)
