"""Perp portfolio against hand-computed numbers (see T043)."""

from datetime import UTC, datetime, timedelta

import pytest

from bt.core.errors import PortfolioError
from bt.core.events import FundingRecord, LiquidationRecord
from bt.core.types import Fill, FundingEvent, Instrument, InstrumentKind, Side
from bt.portfolio.portfolio import Portfolio

T0 = datetime(2024, 1, 2, tzinfo=UTC)
T1 = T0 + timedelta(hours=8)
T2 = T0 + timedelta(hours=16)
T3 = T0 + timedelta(hours=24)
A = 1e-9


def perp(symbol: str = "PUSDT", step: float = 0.001, mmr: float = 0.025) -> Instrument:
    return Instrument(
        symbol,
        symbol,
        InstrumentKind.PERP,
        "P",
        "USDT",
        0.0,
        step,
        0.0,
        0.01,
        0.0002,
        0.0005,
        20.0,
        mmr,
    )


def fill(sym: str, side: Side, qty: float, price: float, fee: float, ts: datetime) -> Fill:
    return Fill("o", sym, ts, side, qty, price, fee, 0.0, False)


def mk(*insts: Instrument, lev: float = 2.0, cash: float = 1000.0) -> Portfolio:
    return Portfolio(cash, list(insts) or [perp()], margin_leverage=lev)


def build_short() -> Portfolio:
    """The ticket's running sequence, ending short 2 @ 100."""
    p = mk()
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 100, 0.05, T0))
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 120, 0.06, T0))
    p.apply_fill(fill("PUSDT", Side.SELL, 1, 130, 0.065, T0))
    p.apply_fill(fill("PUSDT", Side.SELL, 3, 100, 0.15, T0))
    p.mark(T0, {"PUSDT": 100.0})
    return p


def test_open_long_and_mark() -> None:
    p = mk()
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 100, 0.05, T0))
    pv = p.position("PUSDT")
    assert p.cash == pytest.approx(999.95, abs=A)
    assert pv.posted_margin == pytest.approx(50, abs=A)
    assert p.available_cash == pytest.approx(949.95, abs=A)
    p.mark(T0, {"PUSDT": 110.0})
    pv = p.position("PUSDT")
    assert p.equity == pytest.approx(1009.95, abs=A)
    assert pv.market_value == pytest.approx(110, abs=A)
    assert pv.unrealized_pnl == pytest.approx(10, abs=A)
    assert p.snapshot().gross_exposure == pytest.approx(110, abs=A)
    assert p.liquidation_price("PUSDT") == pytest.approx(51.28205128, abs=1e-8)


def test_increase_reaverages() -> None:
    p = mk()
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 100, 0.05, T0))
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 120, 0.06, T0))
    pv = p.position("PUSDT")
    assert pv.avg_entry == pytest.approx(110, abs=A)
    assert pv.posted_margin == pytest.approx(110, abs=A)
    assert p.cash == pytest.approx(999.89, abs=A)
    assert p.liquidation_price("PUSDT") == pytest.approx(56.41025641, abs=1e-8)


def test_partial_close_releases_pro_rata() -> None:
    p = mk()
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 100, 0.05, T0))
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 120, 0.06, T0))
    p.apply_fill(fill("PUSDT", Side.SELL, 1, 130, 0.065, T0))
    pv = p.position("PUSDT")
    assert pv.posted_margin == pytest.approx(55, abs=A)
    assert p.cash == pytest.approx(1019.825, abs=A)
    assert pv.qty == pytest.approx(1, abs=A)
    assert pv.avg_entry == pytest.approx(110, abs=A)


def test_flip_to_short() -> None:
    p = mk()
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 100, 0.05, T0))
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 120, 0.06, T0))
    p.apply_fill(fill("PUSDT", Side.SELL, 1, 130, 0.065, T0))
    p.apply_fill(fill("PUSDT", Side.SELL, 3, 100, 0.15, T0))
    pv = p.position("PUSDT")
    assert pv.qty == pytest.approx(-2, abs=A)
    assert pv.posted_margin == pytest.approx(100, abs=A)
    assert pv.avg_entry == pytest.approx(100, abs=A)
    assert p.cash == pytest.approx(1009.675, abs=A)
    assert p.available_cash == pytest.approx(909.675, abs=A)
    p.mark(T0, {"PUSDT": 100.0})
    assert p.snapshot().realized_pnl == pytest.approx(10, abs=A)
    assert p.liquidation_price("PUSDT") == pytest.approx(146.34146341, abs=1e-8)


def test_funding_both_signs() -> None:
    p = build_short()
    rec = p.apply_funding(FundingEvent("PUSDT", T1, 0.001), T1)
    assert isinstance(rec, FundingRecord)
    assert rec.amount == pytest.approx(0.2, abs=A)
    assert rec.qty == pytest.approx(-2, abs=A)
    assert rec.mark == pytest.approx(100, abs=A)
    assert p.cash == pytest.approx(1009.875, abs=A)
    assert p.position("PUSDT").posted_margin == pytest.approx(100, abs=A)
    assert p.snapshot().funding_paid == pytest.approx(-0.2, abs=A)
    rec = p.apply_funding(FundingEvent("PUSDT", T2, -0.001), T2)
    assert rec is not None
    assert rec.amount == pytest.approx(-0.2, abs=A)
    assert p.cash == pytest.approx(1009.675, abs=A)
    assert p.position("PUSDT").posted_margin == pytest.approx(99.8, abs=A)
    assert p.snapshot().funding_paid == pytest.approx(0, abs=A)
    assert p.liquidation_price("PUSDT") == pytest.approx(146.24390244, abs=1e-8)


def test_liquidate_short_and_identity() -> None:
    p = build_short()
    p.apply_funding(FundingEvent("PUSDT", T1, 0.001), T1)
    p.apply_funding(FundingEvent("PUSDT", T2, -0.001), T2)
    avail_before = p.available_cash
    rec = p.liquidate("PUSDT", T0, 146.3, "range")
    assert isinstance(rec, LiquidationRecord)
    assert rec.fill_price == pytest.approx(149.9, abs=A)
    assert rec.margin_lost == pytest.approx(99.8, abs=A)
    assert rec.qty == pytest.approx(-2, abs=A)
    assert rec.phase == "range"
    assert p.cash == pytest.approx(909.875, abs=A)
    assert p.positions() == {}
    assert p.position("PUSDT").posted_margin == 0.0
    assert p.available_cash == pytest.approx(avail_before, abs=1e-6)
    assert p.available_cash == pytest.approx(909.875, abs=A)
    p.mark(T3, {"PUSDT": 100.0})
    snap = p.snapshot()
    assert snap.realized_pnl == pytest.approx(-89.8, abs=A)
    assert snap.fees_paid == pytest.approx(0.325, abs=A)
    assert snap.equity - 1000 == pytest.approx(-90.125, abs=A)
    assert p.cash - 1000 == pytest.approx(-90.125, abs=A)
    assert p.liquidation_price("PUSDT") is None


def test_liquidation_boundary() -> None:
    p = build_short()
    liq = p.liquidation_price("PUSDT")
    assert liq is not None
    with pytest.raises(PortfolioError):
        p.liquidate("PUSDT", T0, liq - 1e-6, "range")
    assert p.position("PUSDT").qty == pytest.approx(-2, abs=A)
    assert p.cash == pytest.approx(1009.675, abs=A)
    rec = p.liquidate("PUSDT", T0, liq, "open")
    assert rec.trigger_price == liq
    # Long side: equality liquidates, just above does not.
    q = mk()
    q.apply_fill(fill("PUSDT", Side.BUY, 1, 100, 0.0, T0))
    lq = q.liquidation_price("PUSDT")
    assert lq is not None
    with pytest.raises(PortfolioError):
        q.liquidate("PUSDT", T0, lq + 1e-6, "range")
    q.liquidate("PUSDT", T0, lq, "range")
    assert q.positions() == {}


def test_liquidate_errors() -> None:
    p = mk()
    with pytest.raises(PortfolioError):
        p.liquidate("PUSDT", T0, 1.0, "range")  # flat
    with pytest.raises(PortfolioError):
        p.liquidate("NOPE", T0, 1.0, "range")
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 100, 0.0, T1))
    with pytest.raises(PortfolioError):
        p.liquidate("PUSDT", T0, 1.0, "range")  # before last event
    assert p.position("PUSDT").qty == 1


def test_isolation() -> None:
    p = mk(perp("AUSDT"), perp("BUSDT"))
    p.apply_fill(fill("AUSDT", Side.BUY, 1, 100, 0.0, T0))
    p.apply_fill(fill("BUSDT", Side.SELL, 2, 50, 0.0, T0))
    p.mark(T0, {"AUSDT": 90.0, "BUSDT": 55.0})
    before = p.position("BUSDT")
    p.liquidate("AUSDT", T0, 10.0, "open")
    assert p.position("BUSDT") == before
    assert p.position("AUSDT").qty == 0
    assert list(p.positions()) == ["BUSDT"]


def test_margin_exhausted() -> None:
    p = mk(perp(mmr=0.005), lev=100.0)
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 100, 0.0, T0))
    p.mark(T0, {"PUSDT": 100.0})
    assert p.position("PUSDT").posted_margin == pytest.approx(1, abs=A)
    # rate 0.02 on mark 100: payment 2
    rec = p.apply_funding(FundingEvent("PUSDT", T1, 0.02), T1)
    assert rec is not None
    assert rec.amount == pytest.approx(-2, abs=A)
    assert p.cash == pytest.approx(998, abs=A)
    assert p.position("PUSDT").posted_margin == 0.0
    liq = p.liquidation_price("PUSDT")
    assert liq == pytest.approx(100 / 0.995, abs=1e-9)
    r = p.liquidate("PUSDT", T1, 100.0, "open")
    assert r.fill_price == pytest.approx(100, abs=A)
    assert r.margin_lost == 0.0
    assert p.cash == pytest.approx(998, abs=A)


def test_funding_edge_cases() -> None:
    p = mk(
        perp(),
        Instrument(
            "SSDT", "SSDT", InstrumentKind.PERP, "S", "USDT", 0, 0.001, 0, 0.01, 0, 0, 20.0, 0.025
        ),
    )
    assert p.apply_funding(FundingEvent("PUSDT", T1, 0.001), T1) is None  # flat
    with pytest.raises(PortfolioError):  # clock moved by the flat event
        p.apply_funding(FundingEvent("PUSDT", T0, 0.001), T1)
    with pytest.raises(PortfolioError):
        p.apply_funding(FundingEvent("NOPE", T1, 0.001), T1)
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 100, 0.0, T1))
    p.apply_funding(FundingEvent("PUSDT", T2, 0.001), T2)
    cash = p.cash
    with pytest.raises(PortfolioError):
        p.apply_funding(FundingEvent("SSDT", T1, 0.001), T2)
    assert p.cash == cash
    # Zero rate: record returned, nothing moves.
    rec = p.apply_funding(FundingEvent("PUSDT", T2, 0.0), T2)
    assert rec is not None
    assert rec.amount == 0.0
    assert p.cash == cash


def test_spot_symbol_funding_rejected() -> None:
    spot = Instrument(
        "XUSDT", "XUSDT", InstrumentKind.SPOT, "X", "USDT", 0, 0.001, 0, 0.01, 0.001, 0.001
    )
    p = Portfolio(1000.0, [spot])
    with pytest.raises(PortfolioError):
        p.apply_funding(FundingEvent("XUSDT", T1, 0.001), T1)
    assert p.liquidation_price("XUSDT") is None
    with pytest.raises(PortfolioError):
        p.liquidate("XUSDT", T1, 1.0, "range")


def test_trailing_funding_does_not_block_closeout() -> None:
    p = mk()
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 100, 0.0, T0))
    p.mark(T1, {"PUSDT": 100.0})
    p.apply_funding(FundingEvent("PUSDT", T1 + timedelta(hours=4), 0.001), T1)
    p.apply_fill(fill("PUSDT", Side.SELL, 1, 100, 0.0, T1))
    assert p.positions() == {}
    assert p.ts == T1


def test_margin_refusal_and_closing_exemption() -> None:
    p = mk(cash=100.0)
    with pytest.raises(PortfolioError):
        p.apply_fill(fill("PUSDT", Side.BUY, 2.1, 100, 0.0, T0))
    assert p.cash == 100.0
    assert p.positions() == {}
    assert p.available_cash == 100.0
    # Opening uses all available; closing with a fee > available is accepted.
    p.apply_fill(fill("PUSDT", Side.BUY, 2, 100, 0.0, T0))
    assert p.available_cash == pytest.approx(0, abs=A)
    p.apply_fill(fill("PUSDT", Side.SELL, 1, 100, 60.0, T0))
    assert p.cash == pytest.approx(40, abs=A)
    assert p.available_cash == pytest.approx(-10, abs=A)
    assert p.position("PUSDT").qty == pytest.approx(1, abs=A)


def test_dust_close() -> None:
    p = mk()
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 100, 0.0, T0))
    p.apply_fill(fill("PUSDT", Side.SELL, 1 - 1e-12, 100, 0.0, T0))
    assert p.positions() == {}
    assert p.position("PUSDT").posted_margin == 0.0
    assert p.available_cash == pytest.approx(p.cash, abs=A)
    p.apply_fill(fill("PUSDT", Side.SELL, 1, 100, 0.0, T0))
    p.apply_fill(fill("PUSDT", Side.BUY, 1 - 1e-12, 100, 0.0, T0))
    assert p.positions() == {}


def test_views_and_ordering() -> None:
    p = mk(perp("BUSDT"), perp("AUSDT"))
    p.apply_fill(fill("BUSDT", Side.BUY, 1, 100, 0.0, T0))
    p.apply_fill(fill("AUSDT", Side.SELL, 1, 100, 0.0, T0))
    assert list(p.positions()) == ["AUSDT", "BUSDT"]
    v = p.view()
    assert v.margin_leverage == 2.0
    assert v.position("AUSDT").posted_margin == pytest.approx(50, abs=A)
    assert v.available_cash == pytest.approx(900, abs=A)
    for name in ("apply_fill", "mark", "apply_funding", "liquidate", "liquidation_price"):
        assert not hasattr(v, name)


def test_ctor_errors() -> None:
    spot = Instrument(
        "XUSDT", "XUSDT", InstrumentKind.SPOT, "X", "USDT", 0, 0.001, 0, 0.01, 0.001, 0.001
    )
    with pytest.raises(PortfolioError, match="kind"):
        Portfolio(1000.0, [spot, perp()], margin_leverage=2.0)
    with pytest.raises(PortfolioError):
        Portfolio(1000.0, [perp(mmr=0.5)], margin_leverage=2.0)
    with pytest.raises(PortfolioError):
        Portfolio(1000.0, [perp(mmr=0.6)], margin_leverage=2.0)
    Portfolio(1000.0, [perp(mmr=0.49)], margin_leverage=2.0)


def test_reducing_fill_allowed_with_negative_wallet() -> None:
    p = mk(cash=100.0)
    p.apply_fill(fill("PUSDT", Side.BUY, 2, 100, 0.0, T0))
    p.mark(T0, {"PUSDT": 1000.0})
    rec = p.apply_funding(FundingEvent("PUSDT", T1, 0.0505), T1)
    assert rec is not None
    assert rec.amount == pytest.approx(-101, abs=A)
    assert p.cash == pytest.approx(-1, abs=A)
    assert p.position("PUSDT").posted_margin == 0.0
    assert p.equity == pytest.approx(1799, abs=A)
    p.apply_fill(fill("PUSDT", Side.SELL, 0.001, 1000, 0.0, T1))
    assert p.position("PUSDT").qty == pytest.approx(1.999, abs=A)
    assert p.cash == pytest.approx(-1 + 0.001 * 900, abs=A)


def test_opening_fill_refused_for_negative_wallet() -> None:
    p = mk(cash=100.0)
    with pytest.raises(PortfolioError, match="wallet"):
        p.apply_fill(fill("PUSDT", Side.BUY, 0.1, 100, 101.0, T0))
    assert p.cash == 100.0
    assert p.positions() == {}


def test_oversell_within_tolerance_closes_flat() -> None:
    p = mk()
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 100, 0.0, T0))
    p.apply_fill(fill("PUSDT", Side.SELL, 1 + 1e-12, 100, 0.0, T0))
    assert p.positions() == {}
    assert p.position("PUSDT").posted_margin == 0.0
    q = mk()
    q.apply_fill(fill("PUSDT", Side.SELL, 1, 100, 0.0, T0))
    q.apply_fill(fill("PUSDT", Side.BUY, 1 + 1e-12, 100, 0.0, T0))
    assert q.positions() == {}
    assert q.position("PUSDT").qty == 0.0
    assert q.position("PUSDT").posted_margin == 0.0
    assert q.available_cash == q.cash


@pytest.mark.parametrize(("qty", "fee", "match"), [(4, 0.0, "margin"), (3, 101.0, "wallet")])
def test_refused_flip_leaves_state_unchanged(qty: float, fee: float, match: str) -> None:
    p = mk(cash=100.0)
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 100, 0.0, T0))
    before = (p.cash, p.available_cash, p.position("PUSDT"), p.equity)
    with pytest.raises(PortfolioError, match=match):
        p.apply_fill(fill("PUSDT", Side.SELL, qty, 100, fee, T0))
    assert (p.cash, p.available_cash, p.position("PUSDT"), p.equity) == before


def test_opened_at_perp_lifecycle_and_flip() -> None:
    p = mk()
    t = [T0 + timedelta(hours=i) for i in range(1, 8)]
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 100, 0.0, t[0]))
    assert p.position("PUSDT").opened_at == t[0]
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 100, 0.0, t[1]))  # add
    assert p.position("PUSDT").opened_at == t[0]
    p.apply_fill(fill("PUSDT", Side.SELL, 1, 100, 0.0, t[2]))  # partial close
    assert p.position("PUSDT").opened_at == t[0]
    p.apply_fill(fill("PUSDT", Side.SELL, 1, 100, 0.0, t[3]))  # flat
    assert p.position("PUSDT").opened_at is None
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 100, 0.0, t[4]))  # re-open
    assert p.position("PUSDT").opened_at == t[4]
    p.apply_fill(fill("PUSDT", Side.SELL, 3, 100, 0.0, t[5]))  # flip long 1 -> short 2
    pv = p.position("PUSDT")
    assert pv.qty == pytest.approx(-2, abs=A)
    assert pv.opened_at == t[5]


def test_opened_at_cleared_by_liquidation() -> None:
    p = mk()
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 100, 0.0, T0))
    p.mark(T0, {"PUSDT": 100.0})
    liq = p.liquidation_price("PUSDT")
    assert liq is not None
    p.liquidate("PUSDT", T1, liq - 1, "open")
    assert p.position("PUSDT").opened_at is None


def test_write_off_perp_loses_exactly_the_posted_margin() -> None:
    p = mk()
    p.apply_fill(fill("PUSDT", Side.BUY, 1, 100, 0.0, T0))  # posts 50
    p.mark(T0, {"PUSDT": 130.0})
    lost = p.write_off("PUSDT", T1)
    assert lost == pytest.approx(50.0, abs=A)
    assert p.cash == pytest.approx(950.0, abs=A)
    assert p.equity == pytest.approx(950.0, abs=A)
    assert p.position("PUSDT").qty == 0.0
    assert p.position("PUSDT").opened_at is None
    assert p.available_cash == pytest.approx(950.0, abs=A)
    p.mark(T1, {"PUSDT": 130.0})
    assert p.snapshot().realized_pnl == pytest.approx(-50.0, abs=A)
    with pytest.raises(PortfolioError):
        p.write_off("PUSDT", T2)  # flat now
