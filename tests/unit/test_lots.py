from datetime import UTC, datetime, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bt.core.errors import PortfolioError
from bt.portfolio.lots import FifoLotBook

T1 = datetime(2025, 1, 1, tzinfo=UTC)
T2 = T1 + timedelta(days=1)
T3 = T1 + timedelta(days=2)
T4 = T1 + timedelta(days=3)


def _book() -> FifoLotBook:
    b = FifoLotBook()
    b.add("BTC", 1.0, 100.0, T1)
    b.add("BTC", 1.0, 150.0, T2)
    return b


def test_add_peek_pure() -> None:
    b = _book()
    assert b.qty("BTC") == 2.0
    assert b.peek_cost("BTC", 1.5) == pytest.approx(175.0, abs=1e-9)
    assert b.peek_cost("BTC", 0.5, skip_qty=1.0) == pytest.approx(75.0, abs=1e-9)
    assert b.qty("BTC") == 2.0
    assert b.lots("BTC") == ((1.0, 100.0, T1), (1.0, 150.0, T2))


def test_remove_sequence() -> None:
    b = _book()
    assert b.remove("BTC", 1.5, 140.0, T3) == pytest.approx(35.0, abs=1e-9)
    assert b.lots("BTC") == ((0.5, 150.0, T2),)
    assert b.remove("BTC", 0.5, 120.0, T4) == pytest.approx(-15.0, abs=1e-9)
    assert b.qty("BTC") == 0.0
    assert b.lots("BTC") == ()


def test_exact_boundary() -> None:
    b = FifoLotBook()
    b.add("BTC", 1.0, 100.0, T1)
    assert b.remove("BTC", 1.0, 100.0, T2) == pytest.approx(0.0, abs=1e-12)
    assert b.lots("BTC") == ()


def test_oversell() -> None:
    b = FifoLotBook()
    b.add("BTC", 1.0, 100.0, T1)
    with pytest.raises(PortfolioError):
        b.remove("BTC", 1.1, 100.0, T2)
    with pytest.raises(PortfolioError):
        b.peek_cost("BTC", 0.5, skip_qty=0.7)
    assert b.lots("BTC") == ((1.0, 100.0, T1),)
    b.remove("BTC", 1.0 + 1e-12, 100.0, T2)
    assert b.lots("BTC") == ()


def test_empty_history() -> None:
    b = FifoLotBook()
    with pytest.raises(PortfolioError):
        b.remove("XYZ", 1.0, 10.0, T1)
    assert b.qty("XYZ") == 0.0
    assert b.peek_cost("XYZ", 0.0) == 0.0


@pytest.mark.parametrize(
    ("qty", "price"),
    [(0.0, 1.0), (-1.0, 1.0), (float("nan"), 1.0), (1.0, 0.0), (1.0, -1.0), (1.0, float("nan"))],
)
def test_add_rejects_bad(qty: float, price: float) -> None:
    b = FifoLotBook()
    with pytest.raises(PortfolioError):
        b.add("BTC", qty, price, T1)
    assert b.qty("BTC") == 0.0


def test_add_naive_ts() -> None:
    with pytest.raises(PortfolioError):
        FifoLotBook().add("BTC", 1.0, 1.0, datetime(2025, 1, 1))  # noqa: DTZ001


def test_symbols_independent() -> None:
    b = _book()
    b.add("ETH", 2.0, 10.0, T1)
    b.remove("BTC", 2.0, 100.0, T3)
    assert b.lots("ETH") == ((2.0, 10.0, T1),)
    assert b.qty("ETH") == 2.0


_ops = st.lists(
    st.tuples(st.floats(0.01, 10.0), st.floats(1.0, 1000.0), st.floats(0.0, 1.0)),
    min_size=1,
    max_size=20,
)


@settings(max_examples=100, deadline=None)
@given(_ops)
def test_gains_reconcile(ops: list[tuple[float, float, float]]) -> None:
    b = FifoLotBook()
    buys = sells = gains = 0.0
    for i, (q, p, frac) in enumerate(ops):
        b.add("BTC", q, p, T1 + timedelta(hours=i))
        buys += q * p
        sq = frac * b.qty("BTC")
        if sq > 0.0:
            sp = p * (0.5 + frac)
            g = sq * sp - b.peek_cost("BTC", sq)
            got = b.remove("BTC", sq, sp, T1 + timedelta(hours=i, minutes=1))
            assert got == pytest.approx(g, rel=1e-9, abs=1e-9)
            gains += got
            sells += sq * sp
    rest = b.qty("BTC")
    if rest > 0.0:
        gains += b.remove("BTC", rest, 100.0, T4)
        sells += rest * 100.0
    assert b.qty("BTC") == 0.0
    assert gains == pytest.approx(sells - buys, rel=1e-9, abs=1e-6)


def test_dust_snap_does_not_create_quantity() -> None:
    b = FifoLotBook()
    for i in range(4):
        b.add("BTC", 1.0, 100.0, T1 + timedelta(days=i))
    b.remove("BTC", 1.0 - 5e-10, 100.0, T4)
    assert b.lots("BTC") == tuple((1.0, 100.0, T1 + timedelta(days=i)) for i in range(1, 4))
    assert b.qty("BTC") == pytest.approx(3.0, abs=1e-9)


@settings(max_examples=100, deadline=None)
@given(
    st.lists(st.floats(0.01, 10.0), min_size=1, max_size=8),
    st.floats(0.0, 1.0),
    st.floats(0.0, 1.0),
)
def test_remove_conserves_quantity(qtys: list[float], f_skip: float, f_rm: float) -> None:
    b = FifoLotBook()
    for i, q in enumerate(qtys):
        b.add("BTC", q, 100.0 + i, T1 + timedelta(hours=i))
    held = b.qty("BTC")
    skip = f_skip * held
    qty = f_rm * (held - skip)
    cost = b.peek_cost("BTC", qty, skip_qty=skip)
    assert b.qty("BTC") == held
    assert cost >= 0.0
    b.remove("BTC", qty, 100.0, T4)
    assert b.qty("BTC") == pytest.approx(held - qty, abs=2e-9 * max(1.0, held))


def test_write_off_drops_lots_and_returns_cost_basis() -> None:
    b = _book()
    b.add("ETH", 2.0, 10.0, T1)
    assert b.write_off("BTC") == pytest.approx(250.0, abs=1e-9)
    assert b.lots("BTC") == ()
    assert b.qty("BTC") == 0.0
    assert b.lots("ETH") == ((2.0, 10.0, T1),)  # symbols are independent
    assert b.write_off("BTC") == 0.0  # nothing left: a no-op
    assert b.write_off("NONE") == 0.0
