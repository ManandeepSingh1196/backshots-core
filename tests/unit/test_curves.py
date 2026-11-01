from datetime import UTC, date, datetime, timedelta

import pytest

from bt.core.errors import InvariantError
from bt.research.curves import RegimeRow, regime_table, stitch_curves

TOL = 1e-12


def _days(start: datetime, n: int) -> list[datetime]:
    return [start + timedelta(days=i) for i in range(n)]


T0 = datetime(2021, 1, 1, tzinfo=UTC)


def test_stitch_two_curves() -> None:
    a = (_days(T0, 2), [100.0, 110.0])
    b = (_days(T0 + timedelta(days=10), 3), [50.0, 45.0, 49.5])
    ts, eq = stitch_curves([a, b])
    assert len(ts) == 5
    assert ts == list(a[0]) + list(b[0])
    assert eq == pytest.approx([100, 110, 110, 99, 108.9], abs=TOL)


def test_stitch_three_curves() -> None:
    cs = [
        (_days(T0 + timedelta(days=10 * i), 2), v)
        for i, v in enumerate([[100.0, 120.0], [10.0, 5.0], [1.0, 2.0]])
    ]
    _, eq = stitch_curves(cs)
    assert eq == pytest.approx([100, 120, 120, 60, 60, 120], abs=TOL)


def test_stitch_single_unchanged() -> None:
    c = (_days(T0, 3), [5.0, 6.0, 7.0])
    ts, eq = stitch_curves([c])
    assert ts == list(c[0])
    assert eq == [5.0, 6.0, 7.0]


def test_stitch_errors() -> None:
    a = (_days(T0, 2), [100.0, 110.0])
    overlap = (_days(T0 + timedelta(days=1), 2), [50.0, 45.0])
    with pytest.raises(InvariantError):
        stitch_curves([a, overlap])
    with pytest.raises(InvariantError):
        stitch_curves([a, ([], [])])
    with pytest.raises(InvariantError):
        stitch_curves([])
    with pytest.raises(InvariantError):
        stitch_curves([(_days(T0, 2), [0.0, 1.0])])
    with pytest.raises(InvariantError):
        stitch_curves([(_days(T0, 2), [-1.0, 1.0])])
    with pytest.raises(InvariantError):
        stitch_curves([(_days(T0, 2), [1.0])])
    naive = (_days(datetime(2021, 1, 1, tzinfo=UTC).replace(tzinfo=None), 2), [1.0, 2.0])
    with pytest.raises(InvariantError):
        stitch_curves([naive])


def _d(y: int, m: int, d: int) -> datetime:
    return datetime(y, m, d, tzinfo=UTC)


_DATES = [
    _d(2021, 6, 1),
    _d(2021, 12, 31),
    _d(2022, 1, 1),
    _d(2022, 12, 31),
    _d(2023, 1, 1),
    _d(2024, 12, 31),
    _d(2025, 1, 1),
    _d(2025, 12, 31),
]
_EQ = [100.0, 120.0, 110.0, 90.0, 100.0, 180.0, 170.0, 153.0]


def test_regimes_basic() -> None:
    rows = regime_table(_DATES, _EQ, _EQ)
    assert [r.n_bars for r in rows] == [2, 2, 2, 2]
    assert [r.return_pre_tax for r in rows] == pytest.approx([0.20, -0.25, 1.0, -0.15], abs=TOL)
    assert [r.return_after_tax for r in rows] == pytest.approx([0.20, -0.25, 1.0, -0.15], abs=TOL)
    assert isinstance(rows[0], RegimeRow)
    assert rows[0].start == date(2020, 1, 1)


def test_regimes_after_tax_own_curve() -> None:
    at = [*_EQ[:-1], 144.0]
    rows = regime_table(_DATES, _EQ, at)
    assert rows[3].return_pre_tax == pytest.approx(-0.15, abs=TOL)
    assert rows[3].return_after_tax == pytest.approx(-0.20, abs=TOL)
    assert rows[2].return_after_tax == pytest.approx(1.0, abs=TOL)


def test_regimes_missing_2022() -> None:
    keep = [0, 1, 4, 5, 6, 7]
    ts = [_DATES[i] for i in keep]
    eq = [_EQ[i] for i in keep]
    rows = regime_table(ts, eq, eq)
    assert rows[1].n_bars == 0
    assert rows[1].return_pre_tax != rows[1].return_pre_tax
    assert rows[1].return_after_tax != rows[1].return_after_tax
    assert rows[2].return_pre_tax == pytest.approx(180 / 120 - 1, abs=TOL)


def test_regimes_outside_row_ignored() -> None:
    base = regime_table(_DATES, _EQ, _EQ)
    ext = regime_table([*_DATES, _d(2026, 1, 1)], [*_EQ, 999.0], [*_EQ, 999.0])
    assert base == ext


def test_regimes_errors() -> None:
    with pytest.raises(InvariantError):
        regime_table(_DATES, _EQ[:-1], _EQ)
    with pytest.raises(InvariantError):
        regime_table(_DATES, _EQ, _EQ[:-1])
    with pytest.raises(InvariantError):
        regime_table([datetime(2021, 1, 1, tzinfo=UTC).replace(tzinfo=None)], [1.0], [1.0])


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_regimes_bad_base_raises(bad: float) -> None:
    eq = [*_EQ]
    eq[1] = bad  # base of the 2022 regime
    with pytest.raises(InvariantError):
        regime_table(_DATES, eq, _EQ)
    with pytest.raises(InvariantError):
        regime_table(_DATES, _EQ, eq)
