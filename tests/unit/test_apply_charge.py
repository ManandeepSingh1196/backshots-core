"""apply_charge: a charge line debits cash and counts as a fee, positions untouched (T116)."""

import math
from datetime import UTC, datetime, timedelta

import pytest

from bt.core.errors import PortfolioError, TimezoneError
from bt.core.types import Fill, Instrument, InstrumentKind, Side
from bt.portfolio.mixed import MixedPortfolio
from bt.portfolio.portfolio import Portfolio

T0 = datetime(2024, 1, 2, tzinfo=UTC)
T1 = T0 + timedelta(hours=8)
A = 1e-9


def _inst(symbol: str, kind: InstrumentKind) -> Instrument:
    lev = 1.0 if kind == InstrumentKind.SPOT else 20.0
    mmr = 0.0 if kind == InstrumentKind.SPOT else 0.025
    return Instrument(
        symbol, symbol, kind, "BTC", "USDT", 0.0, 0.001, 0.0, 0.01, 0.0, 0.0, lev, mmr
    )


SPOT = _inst("SPOT", InstrumentKind.SPOT)
PERP = _inst("PERP", InstrumentKind.PERP)


def test_debits_cash_and_fees_paid_and_leaves_positions() -> None:
    p = Portfolio(1000.0, [SPOT])
    p.apply_fill(Fill("o", "SPOT", T0, Side.BUY, 2.0, 100.0, 0.5, 0.0, False))
    p.mark(T0, {"SPOT": 100.0})
    # cash 1000 - 200 - 0.5 = 799.5; charge 3.25 -> 796.25; fees 0.5 + 3.25 = 3.75
    p.apply_charge("SPOT", 3.25, T1)
    assert p.cash == pytest.approx(796.25, abs=A)
    assert p.snapshot().fees_paid == pytest.approx(3.75, abs=A)
    assert p.position("SPOT").qty == pytest.approx(2.0, abs=A)
    assert p.equity == pytest.approx(996.25, abs=A)


def test_negative_amount_is_a_credit_and_zero_is_a_noop() -> None:
    p = Portfolio(1000.0, [SPOT])
    p.apply_charge("SPOT", -4.0, T0)
    p.apply_charge("SPOT", 0.0, T0)
    assert p.cash == pytest.approx(1004.0, abs=A)
    p.mark(T0, {})
    assert p.snapshot().fees_paid == pytest.approx(-4.0, abs=A)


def test_may_take_cash_below_zero() -> None:
    p = Portfolio(10.0, [SPOT])
    p.apply_charge("SPOT", 12.0, T0)
    assert p.cash == pytest.approx(-2.0, abs=A)


@pytest.mark.parametrize("amount", [math.nan, math.inf, -math.inf])
def test_refuses_non_finite_amount_and_changes_nothing(amount: float) -> None:
    p = Portfolio(10.0, [SPOT])
    with pytest.raises(PortfolioError):
        p.apply_charge("SPOT", amount, T0)
    assert p.cash == pytest.approx(10.0, abs=A)


def test_refuses_naive_ts_unknown_symbol_and_ts_before_last_event() -> None:
    p = Portfolio(10.0, [SPOT])
    with pytest.raises(TimezoneError):
        p.apply_charge("SPOT", 1.0, datetime(2024, 1, 2))  # noqa: DTZ001
    with pytest.raises(PortfolioError):
        p.apply_charge("NOPE", 1.0, T0)
    p.apply_charge("SPOT", 1.0, T1)
    with pytest.raises(PortfolioError):
        p.apply_charge("SPOT", 1.0, T0)
    assert p.cash == pytest.approx(9.0, abs=A)


def test_perp_wallet_is_debited() -> None:
    p = Portfolio(100.0, [PERP], margin_leverage=5.0)
    p.apply_charge("PERP", 2.5, T0)
    assert p.cash == pytest.approx(97.5, abs=A)


def test_mixed_routes_by_symbol() -> None:
    m = MixedPortfolio(1000.0, 500.0, [SPOT], [PERP], margin_leverage=5.0)
    m.apply_charge("PERP", 7.0, T0)
    m.apply_charge("SPOT", 3.0, T1)
    assert m.book_cash("perp") == pytest.approx(493.0, abs=A)
    assert m.book_cash("spot") == pytest.approx(997.0, abs=A)
    m.mark(T1, {})
    assert m.snapshot().fees_paid == pytest.approx(10.0, abs=A)
    with pytest.raises(PortfolioError):
        m.apply_charge("PERP", 1.0, T0)  # before the shared clock
    with pytest.raises(PortfolioError):
        m.apply_charge("NOPE", 1.0, T1)


def test_mixed_refuses_a_naive_ts_after_an_earlier_event() -> None:
    m = MixedPortfolio(1000.0, 500.0, [SPOT], [PERP], margin_leverage=5.0)
    m.apply_charge("SPOT", 1.0, T1)
    with pytest.raises(TimezoneError):
        m.apply_charge("SPOT", 1.0, datetime(2024, 1, 2))  # noqa: DTZ001
    assert m.book_cash("spot") == pytest.approx(999.0, abs=A)
