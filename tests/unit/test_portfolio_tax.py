from datetime import UTC, datetime
from typing import Literal

import pytest

from bt.core.errors import InvariantError, PortfolioError
from bt.core.tax import TaxEvent
from bt.core.types import Fill, Instrument, InstrumentKind, Side
from bt.portfolio.portfolio import Portfolio

T = datetime(2024, 5, 1, tzinfo=UTC)
Kind = Literal["disposal", "funding", "tds_withheld", "tds_released", "business_accrual"]


def _inst(kind: InstrumentKind = InstrumentKind.SPOT) -> Instrument:
    lev = 1.0 if kind == InstrumentKind.SPOT else 5.0
    return Instrument(
        "AAAUSDT", "AAAUSDT", kind, "AAA", "USDT", 0.0, 0.001, 0.0, 0.01, 0.001, 0.001, lev
    )


def _ev(kind: Kind, tax: float) -> TaxEvent:
    return TaxEvent(T, "AAAUSDT", kind, 1.0, tax, 2024)


def _p() -> Portfolio:
    return Portfolio(1000.0, [_inst()])


def _state(p: Portfolio) -> tuple[float, float]:
    return p.cash, p.tds_held


def test_sequence_disposal_withheld_released() -> None:
    p = _p()
    p.apply_fill(Fill("o", "AAAUSDT", T, Side.BUY, 1.0, 100.0, 0.0, 0.0, False))
    p.mark(T, {"AAAUSDT": 100.0})
    p.apply_tax(_ev("disposal", 10.92))
    assert p.cash == pytest.approx(889.08, abs=1e-9)
    assert p.tds_held == pytest.approx(0.0, abs=1e-9)
    p.apply_tax(_ev("tds_withheld", 2.10))
    assert p.cash == pytest.approx(886.98, abs=1e-9)
    assert p.tds_held == pytest.approx(2.10, abs=1e-9)
    snap = p.snapshot()
    assert snap.tax_paid == pytest.approx(10.92, abs=1e-9)
    assert snap.tds_held == pytest.approx(2.10, abs=1e-9)
    assert p.equity == pytest.approx(p.cash + 100.0, abs=1e-9)
    p.apply_tax(_ev("tds_released", -2.10))
    assert p.cash == pytest.approx(889.08, abs=1e-9)
    assert p.tds_held == pytest.approx(0.0, abs=1e-9)


def test_cash_1000_hand_numbers() -> None:
    p = _p()
    p.apply_tax(_ev("disposal", 10.92))
    assert p.cash == pytest.approx(989.08, abs=1e-9)
    p.apply_tax(_ev("tds_withheld", 2.10))
    assert p.cash == pytest.approx(986.98, abs=1e-9)
    assert p.equity == pytest.approx(986.98, abs=1e-9)
    p.apply_tax(_ev("tds_released", -2.10))
    assert p.cash == pytest.approx(989.08, abs=1e-9)
    assert p.tds_held == pytest.approx(0.0, abs=1e-9)


def test_release_over_held_raises_and_tolerance_clamps() -> None:
    p = _p()
    p.apply_tax(_ev("tds_withheld", 2.10))
    before = _state(p)
    with pytest.raises(PortfolioError):
        p.apply_tax(_ev("tds_released", -2.11))
    assert _state(p) == before
    p.apply_tax(_ev("tds_released", -2.1000001))
    assert p.tds_held >= 0.0
    assert p.tds_held == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    ("kind", "tax"),
    [
        ("disposal", 1000.5),
        ("disposal", -1.0),
        ("tds_withheld", -1.0),
        ("tds_released", 1.0),
        ("tds_released", 0.0),
    ],
)
def test_invalid_atomic(kind: Kind, tax: float) -> None:
    p = _p()
    with pytest.raises(PortfolioError):
        p.apply_tax(_ev(kind, tax))
    assert _state(p) == (1000.0, 0.0)


def test_zero_disposal_noop() -> None:
    p = _p()
    p.apply_tax(_ev("disposal", 0.0))
    p.mark(T, {"AAAUSDT": 1.0})
    assert p.cash == 1000.0
    assert p.snapshot().tax_paid == 0.0


def test_perp_apply_tax_reduces_wallet_cash_not_margin() -> None:
    p = Portfolio(1000.0, [_inst(InstrumentKind.PERP)], margin_leverage=2.0)
    p.apply_fill(Fill("o1", "AAAUSDT", T, Side.BUY, 1.0, 100.0, 0.0, 0.0, False))
    margin = p.position("AAAUSDT").posted_margin
    p.apply_tax(_ev("disposal", 2.0))
    p.apply_tax(_ev("funding", 0.5))
    p.apply_tax(_ev("tds_withheld", 1.0))
    assert p.cash == pytest.approx(1000.0 - 3.5, abs=1e-9)
    assert p.position("AAAUSDT").posted_margin == pytest.approx(margin, abs=1e-12)
    assert p.tds_held == pytest.approx(1.0, abs=1e-12)
    p.mark(T, {"AAAUSDT": 100.0})
    assert p.snapshot().tax_paid == pytest.approx(2.5, abs=1e-12)
    p.apply_tax(_ev("tds_released", -1.0))
    assert p.tds_held == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_tax_rejected_at_construction(bad: float) -> None:
    with pytest.raises(InvariantError):
        _ev("disposal", bad)
    with pytest.raises(InvariantError):
        TaxEvent(T, "AAAUSDT", "disposal", bad, 1.0)


def _paid(p: Portfolio) -> float:
    p.mark(T, {"AAAUSDT": 100.0})
    return p.snapshot().tax_paid


def test_business_accrual_either_sign_moves_cash_and_tax_paid() -> None:
    p = _p()
    p.apply_tax(_ev("business_accrual", 31.20))
    p.apply_tax(_ev("business_accrual", -12.48))
    assert p.cash == pytest.approx(1000.0 - 18.72, abs=1e-9)
    assert _paid(p) == pytest.approx(18.72, abs=1e-9)
    assert p.tds_held == pytest.approx(0.0, abs=1e-9)


def test_business_accrual_over_cash_raises_and_changes_nothing() -> None:
    p = _p()
    with pytest.raises(PortfolioError, match="cash"):
        p.apply_tax(_ev("business_accrual", 1000.01))
    assert (p.cash, p.tds_held, _paid(p)) == (1000.0, 0.0, 0.0)
    p.apply_tax(_ev("business_accrual", 1000.0))  # exactly the cash is fine
    assert p.cash == pytest.approx(0.0, abs=1e-9)
