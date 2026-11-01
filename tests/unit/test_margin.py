import math
import pickle
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest

from bt.core.errors import InvariantError, PortfolioError, TimezoneError
from bt.core.events import EventLog, FundingRecord, LiquidationRecord
from bt.core.margin import (
    bankruptcy_price,
    close_credit,
    funding_amount,
    initial_margin,
    liquidation_price,
    split_close,
)
from bt.core.rounding import QTY_REL_TOL, close_tolerance
from bt.core.types import Instrument, InstrumentKind, PositionView, Side
from bt.execution import rules
from bt.portfolio.portfolio import Portfolio

T = datetime(2024, 1, 1, tzinfo=UTC)
MMR = 0.025
TOL = 1e-9


def test_liquidation_long_hand_computed() -> None:
    p = liquidation_price(1.0, 100.0, 50.0, MMR)
    assert p == pytest.approx(51.28205128, abs=1e-8)
    assert 50.0 + 1.0 * (p - 100.0) == pytest.approx(p * MMR, abs=TOL)


def test_liquidation_short_hand_computed() -> None:
    p = liquidation_price(-1.0, 100.0, 50.0, MMR)
    assert p == pytest.approx(146.34146341, abs=1e-8)
    assert 50.0 - (p - 100.0) == pytest.approx(p * MMR, abs=TOL)


def test_liquidation_and_bankruptcy_long_10() -> None:
    assert liquidation_price(10.0, 100.1, 500.5, MMR) == pytest.approx(51.33333333, abs=1e-8)
    assert bankruptcy_price(10.0, 100.1, 500.5) == pytest.approx(50.05, abs=TOL)
    assert liquidation_price(10.0, 100.1, 499.5, MMR) == pytest.approx(51.43589744, abs=1e-8)
    assert bankruptcy_price(10.0, 100.1, 499.5) == pytest.approx(50.15, abs=TOL)


def test_liquidation_and_bankruptcy_short_10() -> None:
    assert liquidation_price(-10.0, 99.9, 499.5, MMR) == pytest.approx(146.19512195, abs=1e-8)
    assert bankruptcy_price(-10.0, 99.9, 499.5) == pytest.approx(149.85, abs=TOL)


def test_leverage_one_long_never_negative() -> None:
    assert liquidation_price(1.0, 100.0, 100.0, MMR) == pytest.approx(0.0, abs=TOL)
    assert bankruptcy_price(1.0, 100.0, 100.0) == pytest.approx(0.0, abs=TOL)
    assert bankruptcy_price(1.0, 100.0, 150.0) == 0.0
    assert liquidation_price(1.0, 100.0, 150.0, MMR) < 0


@pytest.mark.parametrize(
    ("held", "side", "qty", "want"),
    [
        (5.0, Side.SELL, 3.0, (3.0, 0.0)),
        (5.0, Side.SELL, 8.0, (5.0, 3.0)),
        (5.0, Side.BUY, 2.0, (0.0, 2.0)),
        (-5.0, Side.BUY, 5.0, (5.0, 0.0)),
        (0.0, Side.BUY, 2.0, (0.0, 2.0)),
        (0.0, Side.SELL, 2.0, (0.0, 2.0)),
    ],
)
def test_split_close(held: float, side: Side, qty: float, want: tuple[float, float]) -> None:
    got = split_close(held, side, qty)
    assert got == want
    assert abs((got[0] + got[1]) - qty) <= math.ulp(qty)


def test_split_close_sum_exact_awkward_floats() -> None:
    for held, qty in ((0.1, 0.3), (1e-3, 7.123456789), (0.3, 1.1), (1e-9, 3.3)):
        c, o = split_close(held, Side.SELL, qty)
        assert abs((c + o) - qty) <= math.ulp(qty)
        assert c >= 0
        assert o >= 0


def test_funding_amount() -> None:
    assert funding_amount(10.0, 105.0, 0.0001) == pytest.approx(-0.105, abs=TOL)
    assert funding_amount(-5.0, 105.0, 0.0001) == pytest.approx(0.0525, abs=TOL)
    assert funding_amount(10.0, 105.0, -0.0001) == pytest.approx(0.105, abs=TOL)


def test_close_credit() -> None:
    assert close_credit(10, 100, 500, 5, 120, 0.0005, 0.001) == pytest.approx(349.1003, abs=TOL)
    assert close_credit(-10, 100, 500, 5, 90, 0.0005, 0.001) == pytest.approx(299.324775, abs=TOL)


def test_close_credit_may_be_negative() -> None:
    assert close_credit(10.0, 100.0, 10.0, 10.0, 50.0, 0.0, 0.0) < 0


def test_initial_margin() -> None:
    assert initial_margin(1000.0, 2.0) == pytest.approx(500.0, abs=TOL)


def test_close_tolerance() -> None:
    assert close_tolerance(10.0, 0.001) == pytest.approx(1e-8 + math.ulp(10.0), abs=1e-20)
    assert close_tolerance(1e9, 0.001) == pytest.approx(0.0005, abs=1e-18)


def test_qty_rel_tol_shared() -> None:
    assert rules.QTY_REL_TOL is QTY_REL_TOL


NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize("bad", [NAN, INF, -INF, True])
def test_bad_values_raise(bad: float) -> None:
    calls = [
        lambda: initial_margin(bad, 2.0),
        lambda: initial_margin(100.0, bad),
        lambda: liquidation_price(bad, 100.0, 50.0, MMR),
        lambda: liquidation_price(1.0, bad, 50.0, MMR),
        lambda: liquidation_price(1.0, 100.0, bad, MMR),
        lambda: liquidation_price(1.0, 100.0, 50.0, bad),
        lambda: bankruptcy_price(bad, 100.0, 50.0),
        lambda: bankruptcy_price(1.0, bad, 50.0),
        lambda: bankruptcy_price(1.0, 100.0, bad),
        lambda: split_close(bad, Side.BUY, 1.0),
        lambda: split_close(1.0, Side.BUY, bad),
        lambda: funding_amount(bad, 100.0, 0.0001),
        lambda: funding_amount(1.0, bad, 0.0001),
        lambda: funding_amount(1.0, 100.0, bad),
        lambda: close_credit(bad, 100, 50, 1, 100, 0.0, 0.0),
        lambda: close_credit(1, bad, 50, 1, 100, 0.0, 0.0),
        lambda: close_credit(1, 100, bad, 1, 100, 0.0, 0.0),
        lambda: close_credit(1, 100, 50, bad, 100, 0.0, 0.0),
        lambda: close_credit(1, 100, 50, 1, bad, 0.0, 0.0),
        lambda: close_credit(1, 100, 50, 1, 100, bad, 0.0),
        lambda: close_credit(1, 100, 50, 1, 100, 0.0, bad),
        lambda: close_tolerance(bad, 0.001),
        lambda: close_tolerance(1.0, bad),
    ]
    for call in calls:
        with pytest.raises(InvariantError):
            call()


@pytest.mark.parametrize(
    "call",
    [
        lambda: initial_margin(-1.0, 2.0),
        lambda: initial_margin(100.0, 0.5),
        lambda: liquidation_price(0.0, 100.0, 50.0, MMR),
        lambda: liquidation_price(1.0, 0.0, 50.0, MMR),
        lambda: liquidation_price(1.0, 100.0, -1.0, MMR),
        lambda: liquidation_price(1.0, 100.0, 50.0, -0.1),
        lambda: liquidation_price(1.0, 100.0, 50.0, 1.0),
        lambda: bankruptcy_price(0.0, 100.0, 50.0),
        lambda: bankruptcy_price(1.0, -5.0, 50.0),
        lambda: bankruptcy_price(1.0, 100.0, -1.0),
        lambda: split_close(1.0, Side.BUY, 0.0),
        lambda: split_close(1.0, Side.BUY, -1.0),
        lambda: funding_amount(0.0, 100.0, 0.0001),
        lambda: funding_amount(1.0, 0.0, 0.0001),
        lambda: close_credit(0, 100, 50, 1, 100, 0.0, 0.0),
        lambda: close_credit(1, 0, 50, 1, 100, 0.0, 0.0),
        lambda: close_credit(1, 100, -1, 1, 100, 0.0, 0.0),
        lambda: close_credit(1, 100, 50, 0, 100, 0.0, 0.0),
        lambda: close_credit(1, 100, 50, 2, 100, 0.0, 0.0),
        lambda: close_credit(1, 100, 50, 1, 0, 0.0, 0.0),
        lambda: close_credit(1, 100, 50, 1, 100, -0.1, 0.0),
        lambda: close_credit(1, 100, 50, 1, 100, 0.0, -0.1),
        lambda: close_tolerance(1.0, 0.0),
    ],
)
def test_wrong_signs_raise(call: Callable[[], object]) -> None:
    with pytest.raises(InvariantError):
        call()


def _funding(**kw: object) -> FundingRecord:
    base: dict[str, Any] = dict(
        ts=T, applied_ts=T, symbol="BTCUSDT", rate=0.0001, qty=1.0, mark=100.0, amount=-0.01
    )
    base.update(kw)
    return FundingRecord(**base)


def _liq(**kw: object) -> LiquidationRecord:
    base: dict[str, Any] = dict(
        ts=T,
        symbol="BTCUSDT",
        qty=1.0,
        avg_entry=100.0,
        liquidation_price=51.0,
        trigger_price=50.0,
        fill_price=50.0,
        margin_lost=50.0,
        phase="open",
    )
    base.update(kw)
    return LiquidationRecord(**base)


@pytest.mark.parametrize("rec", [_funding(), _liq()])
def test_records_pickle_and_hash(rec: FundingRecord | LiquidationRecord) -> None:
    assert pickle.loads(pickle.dumps(rec, protocol=5)) == rec
    assert hash(rec) == hash(pickle.loads(pickle.dumps(rec)))


def test_records_reject_naive_ts() -> None:
    naive = datetime(2024, 1, 1)  # noqa: DTZ001
    with pytest.raises(TimezoneError):
        _funding(ts=naive)
    with pytest.raises(TimezoneError):
        _funding(applied_ts=naive)
    with pytest.raises(TimezoneError):
        _liq(ts=naive)


@pytest.mark.parametrize(
    "make",
    [
        lambda: _funding(qty=0.0),
        lambda: _funding(mark=0.0),
        lambda: _funding(mark=NAN),
        lambda: _funding(rate=INF),
        lambda: _funding(amount=NAN),
        lambda: _liq(qty=0.0),
        lambda: _liq(fill_price=-1.0),
        lambda: _liq(margin_lost=-1.0),
        lambda: _liq(phase="close"),
        lambda: _liq(trigger_price=NAN),
    ],
)
def test_records_reject_bad_values(make: Callable[[], object]) -> None:
    with pytest.raises(InvariantError):
        make()


def test_event_log_funding_and_liquidations() -> None:
    log = EventLog()
    f, liq = _funding(), _liq()
    log.record_funding(f)
    log.record_liquidation(liq)
    assert log.funding() == (f,)
    assert log.liquidations() == (liq,)
    assert EventLog().funding() == ()


def test_position_view_positional_five_args() -> None:
    pv = PositionView("BTCUSDT", 1.0, 100.0, 100.0, 0.0)
    assert pv.posted_margin == 0.0
    with pytest.raises(InvariantError):
        PositionView("BTCUSDT", 1.0, 100.0, 100.0, 0.0, -1.0)
    with pytest.raises(InvariantError):
        PositionView("BTCUSDT", 1.0, 100.0, 100.0, 0.0, NAN)


def _spot() -> Instrument:
    return Instrument(
        "BTCUSDT",
        "BTCUSDT",
        InstrumentKind.SPOT,
        "BTC",
        "USDT",
        0.001,
        0.001,
        5.0,
        0.01,
        0.001,
        0.001,
    )


def test_portfolio_view_margin_leverage() -> None:
    assert Portfolio(1000.0, [_spot()]).view().margin_leverage == 1.0
    assert Portfolio(1000.0, [_spot()], margin_leverage=2.0).view().margin_leverage == 2.0


@pytest.mark.parametrize("bad", [NAN, INF, True, 0.5, 0.0, -2.0])
def test_portfolio_rejects_bad_margin_leverage(bad: float) -> None:
    with pytest.raises(PortfolioError):
        Portfolio(1000.0, [_spot()], margin_leverage=bad)


def test_split_close_regression_terminates_within_ulp() -> None:
    c, o = split_close(20.52, Side.SELL, 59.621)  # used to hang in a nudge loop
    assert c == 20.52
    assert o == pytest.approx(59.621 - 20.52, abs=1e-12)
    assert abs((c + o) - 59.621) <= math.ulp(59.621)


@pytest.mark.parametrize("bad", ["100", 10**400, None])
def test_non_numbers_and_overflow_raise(bad: object) -> None:
    with pytest.raises(InvariantError):
        initial_margin(bad, 2.0)  # pyright: ignore[reportArgumentType]


def test_close_tolerance_message_names_itself() -> None:
    with pytest.raises(InvariantError, match="close_tolerance"):
        close_tolerance(NAN, 0.001)
