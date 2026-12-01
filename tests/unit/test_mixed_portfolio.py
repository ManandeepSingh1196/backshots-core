"""MixedPortfolio against hand-computed numbers (T103)."""

import math
from datetime import UTC, datetime, timedelta

import pytest

from bt.core.errors import InvariantError, PortfolioError, TimezoneError
from bt.core.events import EventLog, TransferRecord
from bt.core.tax import TaxEvent
from bt.core.types import Fill, FundingEvent, Instrument, InstrumentKind, Side
from bt.portfolio.mixed import MixedPortfolio

T0 = datetime(2024, 1, 2, tzinfo=UTC)
T1 = T0 + timedelta(hours=8)
T2 = T0 + timedelta(hours=16)
A = 1e-9


def spot_inst(symbol: str = "BTCUSDT") -> Instrument:
    return Instrument(
        symbol, symbol, InstrumentKind.SPOT, "BTC", "USDT", 0.0, 0.001, 0.0, 0.01, 0.0, 0.0
    )


def perp_inst(symbol: str = "BTCUSDT-PERP") -> Instrument:
    return Instrument(
        symbol,
        "BTCUSDT",
        InstrumentKind.PERP,
        "BTC",
        "USDT",
        0.0,
        0.001,
        0.0,
        0.01,
        0.0,
        0.0,
        20.0,
        0.025,
    )


def fill(
    sym: str, side: Side, qty: float, price: float, ts: datetime = T0, fee: float = 0.0
) -> Fill:
    return Fill("o", sym, ts, side, qty, price, fee, 0.0, False)


def make() -> MixedPortfolio:
    return MixedPortfolio(1000.0, 1000.0, [spot_inst()], [perp_inst()], margin_leverage=2.0)


def opened() -> MixedPortfolio:
    p = make()
    p.apply_fill(fill("BTCUSDT", Side.BUY, 1.0, 100.0))
    p.apply_fill(fill("BTCUSDT-PERP", Side.SELL, 1.0, 100.0))
    return p


def test_hand_worked_two_books() -> None:
    p = opened()
    assert p.book_cash("spot") == pytest.approx(900.0, abs=A)
    assert p.position("BTCUSDT-PERP").posted_margin == pytest.approx(50.0, abs=A)
    assert p.book_cash("perp") == pytest.approx(950.0, abs=A)
    p.mark(T1, {"BTCUSDT": 150.0, "BTCUSDT-PERP": 150.0})
    assert p.view_for("spot").equity == pytest.approx(1050.0, abs=A)
    assert p.view_for("perp").equity == pytest.approx(950.0, abs=A)
    assert p.equity == pytest.approx(2000.0, abs=A)
    p.mark(T2, {"BTCUSDT": 80.0, "BTCUSDT-PERP": 80.0})
    assert p.view_for("spot").equity == pytest.approx(980.0, abs=A)
    assert p.view_for("perp").equity == pytest.approx(1020.0, abs=A)
    assert p.equity == pytest.approx(2000.0, abs=A)


def test_combined_cash_and_available_cash() -> None:
    p = opened()
    assert p.cash == pytest.approx(1900.0, abs=A)  # 900 spot + 1000 wallet
    with pytest.raises(PortfolioError):
        _ = p.available_cash
    with pytest.raises(PortfolioError):
        _ = p.view().available_cash


def test_snapshot_sums_and_positions_merge() -> None:
    p = opened()
    p.mark(T1, {"BTCUSDT": 150.0, "BTCUSDT-PERP": 150.0})
    s = p.snapshot()
    assert s.equity == pytest.approx(2000.0, abs=A)
    assert s.cash == pytest.approx(1900.0, abs=A)
    assert s.gross_exposure == pytest.approx(150.0 + 150.0, abs=A)
    assert s.net_exposure == pytest.approx(150.0 - 150.0, abs=A)
    assert list(p.positions()) == ["BTCUSDT", "BTCUSDT-PERP"]


def test_snapshot_needs_a_mark() -> None:
    with pytest.raises(PortfolioError):
        make().snapshot()


def test_transfer_accepted_and_rejected() -> None:
    p = opened()
    rec = p.transfer(500.0, "perp", T1)
    assert rec == TransferRecord(T1, 500.0, "perp", "done")
    assert p.book_cash("spot") == pytest.approx(400.0, abs=A)
    assert p.view_for("perp").cash == pytest.approx(1500.0, abs=A)
    p.mark(T1, {"BTCUSDT": 100.0, "BTCUSDT-PERP": 100.0})
    assert p.equity == pytest.approx(2000.0, abs=A)
    rej = p.transfer(1000.0, "perp", T1)
    assert rej.status == "rejected"
    assert rej.reason == "insufficient_funds"
    assert p.book_cash("spot") == pytest.approx(400.0, abs=A)
    assert p.view_for("perp").cash == pytest.approx(1500.0, abs=A)


def test_transfer_to_spot_limited_by_perp_available_cash() -> None:
    p = opened()  # perp wallet 1000, posted 50 -> available 950
    assert p.transfer(951.0, "spot", T1).reason == "insufficient_funds"
    assert p.transfer(950.0, "spot", T1).status == "done"
    assert p.book_cash("perp") == pytest.approx(0.0, abs=A)
    assert p.book_cash("spot") == pytest.approx(1850.0, abs=A)


def test_transfer_exact_balance_and_tolerance() -> None:
    p = make()
    assert p.transfer(1000.0 + 5e-7, "perp", T1).status == "done"  # inside the 1e-6 tolerance
    assert p.transfer(1.0, "perp", T1).reason == "insufficient_funds"


@pytest.mark.parametrize("amount", [0.0, -5.0, math.nan, math.inf, -math.inf])
def test_transfer_bad_amount(amount: float) -> None:
    p = make()
    rec = p.transfer(amount, "perp", T1)
    assert rec.status == "rejected"
    assert rec.reason == "bad_amount"
    assert p.book_cash("spot") == pytest.approx(1000.0, abs=A)
    assert p.book_cash("perp") == pytest.approx(1000.0, abs=A)


def test_transfer_naive_ts_and_unknown_book() -> None:
    p = make()
    with pytest.raises(TimezoneError):
        p.transfer(1.0, "perp", datetime(2024, 1, 1))  # noqa: DTZ001
    with pytest.raises(PortfolioError):
        p.transfer(1.0, "margin", T1)  # pyright: ignore[reportArgumentType]


def test_tax_dispatch() -> None:
    p = opened()
    p.apply_tax(TaxEvent(T1, "BTCUSDT-PERP", "disposal", 20.0, 6.24))
    assert p.view_for("perp").cash == pytest.approx(1000.0 - 6.24, abs=A)
    assert p.view_for("spot").cash == pytest.approx(900.0, abs=A)
    p.apply_tax(TaxEvent(T1, "BTCUSDT", "withheld", 100.0, 1.0))
    assert p.view_for("spot").cash == pytest.approx(899.0, abs=A)
    assert p.view_for("perp").cash == pytest.approx(1000.0 - 6.24, abs=A)
    assert p.withheld_held == pytest.approx(1.0, abs=A)


def test_funding_tax_goes_to_perp_book() -> None:
    p = opened()
    p.apply_tax(TaxEvent(T1, "BTCUSDT-PERP", "funding", 1.0, 0.3))
    assert p.view_for("perp").cash == pytest.approx(999.7, abs=A)
    assert p.view_for("spot").cash == pytest.approx(900.0, abs=A)


def test_tax_unknown_symbol_rejected() -> None:
    p = opened()
    with pytest.raises(PortfolioError):
        p.apply_tax(TaxEvent(T1, "NOPE", "disposal", 1.0, 0.3))


def test_funding_and_liquidation_dispatch() -> None:
    p = opened()
    p.mark(T1, {"BTCUSDT": 100.0, "BTCUSDT-PERP": 100.0})
    rec = p.apply_funding(FundingEvent("BTCUSDT-PERP", T1, 0.001), T1)
    assert rec is not None
    assert rec.amount == pytest.approx(0.1, abs=A)  # short receives
    with pytest.raises(PortfolioError):
        p.apply_funding(FundingEvent("BTCUSDT", T1, 0.001), T1)
    assert p.liquidation_price("BTCUSDT") is None
    liq = p.liquidation_price("BTCUSDT-PERP")
    assert liq is not None
    assert liq > 100.0
    p.mark(T2, {"BTCUSDT": 100.0, "BTCUSDT-PERP": liq + 1.0})
    p.liquidate("BTCUSDT-PERP", T2, liq + 1.0, "range")
    assert p.position("BTCUSDT-PERP").qty == 0.0
    assert p.position("BTCUSDT").qty == pytest.approx(1.0, abs=A)
    with pytest.raises(PortfolioError):
        p.liquidate("BTCUSDT", T2, 1.0, "range")


def test_unknown_symbols_and_overlap() -> None:
    p = make()
    with pytest.raises(PortfolioError):
        p.position("NOPE")
    with pytest.raises(PortfolioError):
        p.apply_fill(fill("NOPE", Side.BUY, 1.0, 1.0))
    with pytest.raises(PortfolioError):
        p.mark(T1, {"NOPE": 1.0})
    with pytest.raises(PortfolioError):
        MixedPortfolio(1.0, 1.0, [spot_inst()], [spot_inst()], margin_leverage=2.0)
    with pytest.raises(PortfolioError):
        MixedPortfolio(1.0, 1.0, [perp_inst()], [perp_inst("X-PERP")], margin_leverage=2.0)


def test_mark_is_atomic_and_clock_is_shared() -> None:
    p = opened()
    p.mark(T1, {"BTCUSDT": 100.0, "BTCUSDT-PERP": 100.0})
    with pytest.raises(PortfolioError):
        p.mark(T2, {"BTCUSDT": 120.0, "BTCUSDT-PERP": -1.0})
    assert p.ts == T1
    assert p.view_for("spot").equity == pytest.approx(1000.0, abs=A)  # spot not re-marked
    p.mark(T2, {})
    with pytest.raises(PortfolioError):  # a spot fill before the last mark is refused
        p.apply_fill(fill("BTCUSDT", Side.SELL, 0.5, 100.0, T1))


def test_overspend_in_one_book_does_not_touch_the_other() -> None:
    p = make()
    with pytest.raises(PortfolioError):
        p.apply_fill(fill("BTCUSDT", Side.BUY, 11.0, 100.0))  # 1100 > spot cash 1000
    assert p.book_cash("spot") == pytest.approx(1000.0, abs=A)
    assert p.book_cash("perp") == pytest.approx(1000.0, abs=A)


def test_transfers_never_automatic() -> None:
    p = make()
    with pytest.raises(PortfolioError):  # 2200 margin needed, perp wallet only 1000
        p.apply_fill(fill("BTCUSDT-PERP", Side.SELL, 11.0, 200.0))
    assert p.book_cash("spot") == pytest.approx(1000.0, abs=A)


def test_event_log_records_transfers() -> None:
    log = EventLog()
    rec = make().transfer(10.0, "perp", T1)
    log.record_transfer(rec)
    assert log.transfers() == (rec,)
    assert EventLog().transfers() == ()


def test_transfer_record_invariants() -> None:
    with pytest.raises(TimezoneError):
        TransferRecord(datetime(2024, 1, 1), 1.0, "perp", "done")  # noqa: DTZ001
    with pytest.raises(InvariantError):
        TransferRecord(T0, 1.0, "perp", "rejected", "whatever")
    with pytest.raises(InvariantError):
        TransferRecord(T0, 1.0, "perp", "done", "oops")
    with pytest.raises(InvariantError):
        TransferRecord(T0, math.nan, "perp", "done")


def test_back_dated_transfer_refused_and_done_transfer_advances_clock() -> None:
    p = make()
    p.mark(T1, {"BTCUSDT": 100.0, "BTCUSDT-PERP": 100.0})
    with pytest.raises(PortfolioError):
        p.transfer(10.0, "perp", T0)
    assert p.book_cash("spot") == pytest.approx(1000.0, abs=A)
    assert p.transfer(10.0, "perp", T2).status == "done"
    with pytest.raises(PortfolioError):  # a fill before the transfer is now back-dated
        p.apply_fill(fill("BTCUSDT", Side.BUY, 0.1, 100.0, T1))


def test_transfer_into_a_book_settles_its_tax_payable_first() -> None:
    p = make()
    p.mark(T0, {"BTCUSDT": 100.0, "BTCUSDT-PERP": 100.0})
    # perp wallet 1000, no positions: a 1304 disposal tax debits 1000 and leaves 304 payable
    p.apply_tax(TaxEvent(T0, "BTCUSDT-PERP", "disposal", 4000.0, 1304.0, 2023))
    assert p.tax_payable == pytest.approx(304.0, abs=1e-9)
    assert p.book_cash("perp") == pytest.approx(0.0, abs=1e-9)
    rec = p.transfer(500.0, "perp", T1)
    assert rec.status == "done"
    assert p.tax_payable == pytest.approx(0.0, abs=1e-9)
    assert p.book_cash("perp") == pytest.approx(196.0, abs=1e-9)  # 500 - 304


def test_write_off_hits_only_the_owning_book() -> None:
    p = opened()
    p.mark(T1, {"BTCUSDT": 150.0, "BTCUSDT-PERP": 150.0})
    lost = p.write_off("BTCUSDT", T1)
    assert lost == pytest.approx(150.0, abs=A)  # spot: qty x last mark
    assert p.position("BTCUSDT").qty == pytest.approx(0.0, abs=A)
    assert p.position("BTCUSDT-PERP").qty == pytest.approx(-1.0, abs=A)  # perp untouched
    assert p.view_for("perp").equity == pytest.approx(950.0, abs=A)
    assert p.book_cash("spot") == pytest.approx(900.0, abs=A)  # cash untouched on spot


def test_write_off_perp_loses_its_margin_only() -> None:
    p = opened()
    p.mark(T1, {"BTCUSDT": 100.0, "BTCUSDT-PERP": 100.0})
    lost = p.write_off("BTCUSDT-PERP", T1)
    assert lost == pytest.approx(50.0, abs=A)
    assert p.book_cash("perp") == pytest.approx(950.0, abs=A)  # wallet 1000 - 50 margin lost
    assert p.position("BTCUSDT").qty == pytest.approx(1.0, abs=A)


def test_business_accrual_goes_to_the_perp_book() -> None:
    p = opened()
    p.mark(T1, {"BTCUSDT": 100.0, "BTCUSDT-PERP": 100.0})
    p.apply_tax(TaxEvent(T1, "PERP", "business_accrual", 10.0, 3.0, 2023))
    assert p.view_for("spot").equity == pytest.approx(1000.0, abs=A)
    assert p.view_for("perp").equity == pytest.approx(1000.0 - 3.0, abs=A)
