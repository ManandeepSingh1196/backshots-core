from datetime import UTC, datetime
from typing import Literal

import pytest

from bt.core.errors import InvariantError, PortfolioError
from bt.core.tax import TaxEvent
from bt.core.types import Fill, Instrument, InstrumentKind, Side
from bt.costs.tax import PerDisposalTax
from bt.portfolio.lots import FifoLotBook
from bt.portfolio.portfolio import Portfolio
from tests.support.tax_settings import per_disposal

T = datetime(2024, 5, 1, tzinfo=UTC)
Kind = Literal["disposal", "funding", "withheld", "withholding_released", "business_accrual"]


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
    return p.cash, p.withheld_held


def test_sequence_disposal_withheld_released() -> None:
    p = _p()
    p.apply_fill(Fill("o", "AAAUSDT", T, Side.BUY, 1.0, 100.0, 0.0, 0.0, False))
    p.mark(T, {"AAAUSDT": 100.0})
    p.apply_tax(_ev("disposal", 10.92))
    assert p.cash == pytest.approx(889.08, abs=1e-9)
    assert p.withheld_held == pytest.approx(0.0, abs=1e-9)
    p.apply_tax(_ev("withheld", 2.10))
    assert p.cash == pytest.approx(886.98, abs=1e-9)
    assert p.withheld_held == pytest.approx(2.10, abs=1e-9)
    snap = p.snapshot()
    assert snap.tax_paid == pytest.approx(10.92, abs=1e-9)
    assert snap.withheld_held == pytest.approx(2.10, abs=1e-9)
    assert p.equity == pytest.approx(p.cash + 100.0, abs=1e-9)
    p.apply_tax(_ev("withholding_released", -2.10))
    assert p.cash == pytest.approx(889.08, abs=1e-9)
    assert p.withheld_held == pytest.approx(0.0, abs=1e-9)


def test_cash_1000_hand_numbers() -> None:
    p = _p()
    p.apply_tax(_ev("disposal", 10.92))
    assert p.cash == pytest.approx(989.08, abs=1e-9)
    p.apply_tax(_ev("withheld", 2.10))
    assert p.cash == pytest.approx(986.98, abs=1e-9)
    assert p.equity == pytest.approx(986.98, abs=1e-9)
    p.apply_tax(_ev("withholding_released", -2.10))
    assert p.cash == pytest.approx(989.08, abs=1e-9)
    assert p.withheld_held == pytest.approx(0.0, abs=1e-9)


def test_release_over_held_raises_and_tolerance_clamps() -> None:
    p = _p()
    p.apply_tax(_ev("withheld", 2.10))
    before = _state(p)
    with pytest.raises(PortfolioError):
        p.apply_tax(_ev("withholding_released", -2.11))
    assert _state(p) == before
    p.apply_tax(_ev("withholding_released", -2.1000001))
    assert p.withheld_held >= 0.0
    assert p.withheld_held == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    ("kind", "tax"),
    [
        ("disposal", 1000.5),
        ("disposal", -1.0),
        ("withheld", -1.0),
        ("withholding_released", 1.0),
        ("withholding_released", 0.0),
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
    p.apply_tax(_ev("withheld", 1.0))
    assert p.cash == pytest.approx(1000.0 - 3.5, abs=1e-9)
    assert p.position("AAAUSDT").posted_margin == pytest.approx(margin, abs=1e-12)
    assert p.withheld_held == pytest.approx(1.0, abs=1e-12)
    p.mark(T, {"AAAUSDT": 100.0})
    assert p.snapshot().tax_paid == pytest.approx(2.5, abs=1e-12)
    p.apply_tax(_ev("withholding_released", -1.0))
    assert p.withheld_held == pytest.approx(0.0, abs=1e-12)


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
    assert p.withheld_held == pytest.approx(0.0, abs=1e-9)


def test_business_accrual_over_cash_raises_and_changes_nothing() -> None:
    p = _p()
    with pytest.raises(PortfolioError, match="cash"):
        p.apply_tax(_ev("business_accrual", 1000.01))
    assert (p.cash, p.withheld_held, _paid(p)) == (1000.0, 0.0, 0.0)
    p.apply_tax(_ev("business_accrual", 1000.0))  # exactly the cash is fine
    assert p.cash == pytest.approx(0.0, abs=1e-9)


# --- tax payable (T105): perp tax beyond the available cash waits, then settles ---------------


def _repro() -> tuple[Portfolio, PerDisposalTax, FifoLotBook]:
    inst = _inst(InstrumentKind.PERP)
    p = Portfolio(1100.0, [inst], margin_leverage=10.0)
    model, lots = per_disposal(withholding_rate=0.0), FifoLotBook()
    for oid, side, price in (("b1", Side.BUY, 100.0), ("b2", Side.BUY, 1000.0)):
        _trade(p, model, lots, inst, oid, side, price)
    return p, model, lots


def _trade(
    p: Portfolio,
    model: PerDisposalTax,
    lots: FifoLotBook,
    inst: Instrument,
    oid: str,
    side: Side,
    px: float,
) -> None:
    fill = Fill(oid, "AAAUSDT", T, side, 10.0, px, 0.0, 0.0, False)
    p.apply_fill(fill)
    p.mark(T, {"AAAUSDT": px})
    for event in model.on_fill(fill, lots, inst):
        p.apply_tax(event)


def test_payable_repro_scale_in_then_sell_half() -> None:
    p, model, lots = _repro()
    assert p.available_cash == pytest.approx(0.0, abs=1e-9)
    _trade(p, model, lots, _inst(InstrumentKind.PERP), "s1", Side.SELL, 550.0)
    # average entry 550 -> realised 0; 550 margin released; FIFO gain 4500, tax 1404.
    assert p.tax_payable == pytest.approx(1404.0 - 550.0, abs=1e-9)
    assert p.available_cash == pytest.approx(0.0, abs=1e-9)
    snap = p.snapshot()
    assert snap.tax_paid == pytest.approx(1404.0, abs=1e-9)
    assert snap.tax_payable == pytest.approx(854.0, abs=1e-9)
    assert p.equity == pytest.approx(550.0, abs=1e-9)  # cash 550, remaining 10 @ 550 flat
    assert p.equity - p.tax_payable == pytest.approx(-304.0, abs=1e-9)
    # identity: equity - initial == realised + unrealised - fees - funding - tax_paid + payable
    assert p.equity - 1100.0 == pytest.approx(0.0 - 1404.0 + 854.0, abs=1e-9)


def test_payable_settles_from_released_margin_of_the_next_sale() -> None:
    p, model, lots = _repro()
    inst = _inst(InstrumentKind.PERP)
    _trade(p, model, lots, inst, "s1", Side.SELL, 550.0)
    _trade(p, model, lots, inst, "s2", Side.SELL, 550.0)  # FIFO loss (550-1000) x 10: no tax
    assert p.tax_payable == pytest.approx(854.0 - 550.0, abs=1e-9)
    assert p.available_cash == pytest.approx(0.0, abs=1e-9)
    assert p.snapshot().tax_paid == pytest.approx(1404.0, abs=1e-9)
    assert p.positions() == {}


def test_payable_never_goes_negative_and_available_cash_stays_non_negative() -> None:
    p, model, lots = _repro()
    inst = _inst(InstrumentKind.PERP)
    _trade(p, model, lots, inst, "s1", Side.SELL, 550.0)
    p.apply_tax(TaxEvent(T, "AAAUSDT", "business_accrual", 1.0, -1000.0, 2024))  # a refund
    assert p.tax_payable == 0.0
    assert p.available_cash == pytest.approx(146.0, abs=1e-9)


def test_spot_tax_beyond_cash_still_raises() -> None:
    p = _p()
    with pytest.raises(PortfolioError, match="would leave cash"):
        p.apply_tax(_ev("disposal", 2000.0))
    assert p.tax_payable == 0.0


def _overdrawn() -> Portfolio:
    """Cash 1000, 1 withheld, then a 1000 charge: cash -1 (withheld 1 is not in cash)."""
    p = _p()
    p.apply_tax(_ev("withheld", 1.0))  # cash 999, withheld 1
    p.apply_charge("AAAUSDT", 1000.0, T)  # cash -1
    assert p.cash == pytest.approx(-1.0, abs=1e-9)
    return p


def test_release_and_credits_are_allowed_while_a_charge_has_overdrawn_cash() -> None:
    p = _overdrawn()
    p.apply_tax(_ev("withholding_released", -1.0))  # raises cash to 0
    assert p.cash == pytest.approx(0.0, abs=1e-9)
    assert p.withheld_held == pytest.approx(0.0, abs=1e-9)
    q = _overdrawn()
    q.apply_tax(_ev("disposal", 0.0))  # a zero event changes nothing, and is allowed
    assert q.cash == pytest.approx(-1.0, abs=1e-9)


def test_spot_tax_while_overdrawn_waits_in_tax_payable_and_is_paid_later() -> None:
    # Was: a further debit was refused. A refusal aborted the run for a tax the strategy cannot
    # avoid, so a spot book overdrawn by a charge now defers the tax like a perp book does.
    p = _overdrawn()
    p.apply_tax(_ev("disposal", 0.5))
    assert p.cash == pytest.approx(-1.0, abs=1e-9)  # nothing more could be debited
    assert p.tax_payable == pytest.approx(0.5, abs=1e-9)
    p.apply_charge("AAAUSDT", -3.0, T)  # a credit brings cash to 2: the tax is paid out of it
    p.settle_tax_payable()
    assert p.tax_payable == pytest.approx(0.0, abs=1e-9)
    assert p.cash == pytest.approx(1.5, abs=1e-9)
    # a withholding is not deferred: that debit is still refused
    with pytest.raises(PortfolioError, match="would leave cash"):
        _overdrawn().apply_tax(_ev("withheld", 0.5))


def test_mixed_routes_a_release_while_overdrawn() -> None:
    from bt.portfolio.mixed import MixedPortfolio

    m = MixedPortfolio(1000.0, 500.0, [_inst()], [_perp()], margin_leverage=5.0)
    m.apply_tax(_ev("withheld", 1.0))
    m.apply_charge("AAAUSDT", 1000.0, T)
    m.apply_tax(_ev("withholding_released", -1.0))
    assert m.book_cash("spot") == pytest.approx(0.0, abs=1e-9)
    m.apply_tax(_ev("disposal", 0.5))  # a charged book defers what it cannot pay
    assert m.tax_payable == pytest.approx(0.5, abs=1e-9)


def _perp() -> Instrument:
    return Instrument(
        "AAAUSDT-PERP", "AAAUSDT", InstrumentKind.PERP, "AAA", "USDT",
        0.0, 0.001, 0.0, 0.01, 0.0, 0.0, 20.0, 0.025,
    )  # fmt: skip


def test_capped_perp_tax_while_overdrawn_waits_in_tax_payable() -> None:
    p = Portfolio(100.0, [_perp()], margin_leverage=5.0)
    p.apply_charge("AAAUSDT-PERP", 150.0, T)  # wallet -50
    p.apply_tax(TaxEvent(T, "AAAUSDT-PERP", "disposal", 1.0, 3.0, 2024))
    assert p.cash == pytest.approx(-50.0, abs=1e-9)  # nothing more could be debited
    assert p.tax_payable == pytest.approx(3.0, abs=1e-9)  # it waits
