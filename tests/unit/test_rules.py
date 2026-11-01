import math
from collections.abc import Mapping
from datetime import datetime
from typing import get_args

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bt.core.errors import ExecutionError
from bt.core.events import RejectReason
from bt.core.types import (
    Instrument,
    InstrumentKind,
    Order,
    OrderStatus,
    OrderType,
    PositionView,
    Side,
)
from bt.execution.rules import round_price, round_qty_down, validate_order


def _inst(
    symbol: str, min_qty: float, step: float, kind: InstrumentKind = InstrumentKind.SPOT
) -> Instrument:
    return Instrument(symbol, symbol, kind, "X", "USDT", min_qty, step, 5.0, 0.01, 0.001, 0.001)


AAA = _inst("AAAUSDT", 0.001, 0.001)
BBB = _inst("BBBUSDT", 0.1, 0.1)
PERP = Instrument(
    "P", "P", InstrumentKind.PERP, "X", "USDT", 0.001, 0.001, 5.0, 0.01, 0.0002, 0.0005, 2.0, 0.005
)


class FakeView:
    def __init__(
        self, cash: float = 1000.0, held: Mapping[str, float] | None = None, leverage: float = 1.0
    ) -> None:
        self._leverage = leverage
        self._cash = cash
        self._held = {"AAAUSDT": 2.0} if held is None else dict(held)

    @property
    def ts(self) -> datetime | None:
        return None

    @property
    def cash(self) -> float:
        return self._cash

    @property
    def available_cash(self) -> float:
        return self._cash

    @property
    def equity(self) -> float:
        return self._cash

    @property
    def margin_leverage(self) -> float:
        return self._leverage

    def position(self, symbol: str) -> PositionView:
        q = self._held.get(symbol, 0.0)
        return PositionView(symbol, q, 0.0, 0.0, 0.0)

    def positions(self) -> Mapping[str, PositionView]:
        return {s: self.position(s) for s in sorted(self._held)}


def _mk(
    side: Side,
    qty: float,
    *,
    symbol: str = "AAAUSDT",
    type: OrderType = OrderType.MARKET,
    limit: float | None = None,
    stop: float | None = None,
    reduce_only: bool = False,
) -> Order:
    return Order("o1", symbol, side, qty, type, limit, stop, reduce_only)


def _reason(
    order: Order,
    inst: Instrument = AAA,
    ref: float = 100.0,
    view: FakeView | None = None,
) -> str:
    ack = validate_order(order, inst, ref, view or FakeView())
    assert ack.order_id == order.id
    if ack.status is OrderStatus.NEW:
        assert ack.reason == ""
        return "new"
    assert ack.status is OrderStatus.REJECTED
    assert ack.reason in get_args(RejectReason)
    return ack.reason


@pytest.mark.parametrize(
    ("qty", "inst", "expected"),
    [
        (0.0029999, AAA, 0.002),
        (0.003, AAA, 0.003),
        (0.3, BBB, 0.3),
        (7.95, BBB, 7.9),
        (0.0, AAA, 0.0),
        (1e-12, AAA, 0.0),
    ],
)
def test_round_qty_down(qty: float, inst: Instrument, expected: float) -> None:
    assert round_qty_down(qty, inst) == expected


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_round_qty_down_errors(bad: float) -> None:
    with pytest.raises(ExecutionError):
        round_qty_down(bad, AAA)


def test_round_qty_down_too_large() -> None:
    with pytest.raises(ExecutionError):
        round_qty_down(1e30, AAA)


def test_round_price() -> None:
    assert round_price(100.004, AAA, Side.BUY) == 100.01
    assert round_price(100.004, AAA, Side.SELL) == 100.0
    assert round_price(100.01, AAA, Side.BUY) == 100.01
    assert round_price(100.01, AAA, Side.SELL) == 100.01
    assert round_price(19.8, BBB, Side.SELL) == 19.8
    assert round_price(19.8, BBB, Side.BUY) == 19.8


def test_round_price_errors() -> None:
    with pytest.raises(ExecutionError):
        round_price(0.004, AAA, Side.SELL)
    for bad in (-1.0, 0.0, float("nan")):
        with pytest.raises(ExecutionError):
            round_price(bad, AAA, Side.BUY)


def test_min_notional_boundary() -> None:
    assert _reason(_mk(Side.BUY, 0.05)) == "new"
    assert _reason(_mk(Side.BUY, 0.049)) == "below_min_notional"


def test_min_qty_boundary_and_order() -> None:
    assert _reason(_mk(Side.BUY, 0.001), ref=5000.0) == "new"
    assert _reason(_mk(Side.BUY, 0.0005)) == "below_min_qty"


def test_step() -> None:
    assert _reason(_mk(Side.BUY, 0.0015)) == "qty_off_step"
    assert _reason(_mk(Side.BUY, 0.3, symbol="BBBUSDT"), BBB, 20.0) == "new"


def test_sell_accumulated_float_qty_on_grid() -> None:
    q = 0.1 + 0.1 + 0.1
    assert q != 0.3
    view = FakeView(held={"BBBUSDT": 0.3})
    assert _reason(_mk(Side.SELL, q, symbol="BBBUSDT"), BBB, 20.0, view) == "new"


def test_price_tick_and_limit_notional() -> None:
    assert _reason(_mk(Side.BUY, 1.0, type=OrderType.LIMIT, limit=100.005)) == "price_off_tick"
    assert _reason(_mk(Side.BUY, 1.0, type=OrderType.LIMIT, limit=100.01)) == "new"
    assert _reason(_mk(Side.SELL, 1.0, type=OrderType.STOP, stop=99.999)) == "price_off_tick"
    assert _reason(_mk(Side.BUY, 1.0, type=OrderType.LIMIT, limit=4.99)) == "below_min_notional"


def test_cash() -> None:
    assert _reason(_mk(Side.BUY, 9.99)) == "new"
    assert _reason(_mk(Side.BUY, 9.991)) == "insufficient_cash"
    assert _reason(_mk(Side.BUY, 10.0), view=FakeView(cash=1001.0)) == "new"


def test_holdings() -> None:
    assert _reason(_mk(Side.SELL, 2.0)) == "new"
    assert _reason(_mk(Side.SELL, 2.001)) == "insufficient_holdings"
    assert _reason(_mk(Side.SELL, 0.5), view=FakeView(held={})) == "insufficient_holdings"


def test_reduce_only() -> None:
    assert _reason(_mk(Side.BUY, 0.05, reduce_only=True)) == "reduce_only_increases"
    assert _reason(_mk(Side.SELL, 1.0, reduce_only=True)) == "new"


def _perp(order: Order, avail: float, held: float = 0.0) -> str:
    view = FakeView(cash=avail, held={"P": held}, leverage=2.0)
    return _reason(order, PERP, 100.0, view)


def _pm(side: Side, qty: float, *, reduce_only: bool = False) -> Order:
    return _mk(side, qty, symbol="P", reduce_only=reduce_only)


@pytest.mark.parametrize("side", [Side.BUY, Side.SELL])
def test_perp_open_margin_boundary(side: Side) -> None:
    assert _perp(_pm(side, 1.0), 50.05) == "new"
    assert _perp(_pm(side, 1.0), 50.04) == "insufficient_margin"


def test_perp_close_needs_no_margin() -> None:
    assert _perp(_pm(Side.SELL, 1.0), 0.0, held=1.0) == "new"
    assert _perp(_pm(Side.BUY, 1.0), 0.0, held=-1.0) == "new"


def test_perp_flip_margin_on_opening_part() -> None:
    assert _perp(_pm(Side.SELL, 3.0), 100.15, held=1.0) == "new"
    assert _perp(_pm(Side.SELL, 3.0), 100.14, held=1.0) == "insufficient_margin"


def test_perp_reduce_only() -> None:
    assert _perp(_pm(Side.BUY, 1.0, reduce_only=True), 0.0, held=-1.0) == "new"
    r = "reduce_only_increases"
    assert _perp(_pm(Side.BUY, 2.0, reduce_only=True), 1e6, held=-1.0) == r
    assert _perp(_pm(Side.BUY, 1.0, reduce_only=True), 1e6) == r
    assert _perp(_pm(Side.SELL, 1.0, reduce_only=True), 1e6) == r
    assert _perp(_pm(Side.BUY, 1.0, reduce_only=True), 1e6, held=1.0) == r


def test_perp_reduce_only_exempt_from_min_notional() -> None:
    assert _perp(_pm(Side.SELL, 0.04, reduce_only=True), 0.0, held=1.0) == "new"
    assert _perp(_pm(Side.SELL, 0.04), 1e6, held=1.0) == "below_min_notional"


@pytest.mark.parametrize(
    "kw",
    [
        {"type": OrderType.LIMIT, "limit": 100.0},
        {"type": OrderType.STOP, "stop": 100.0},
        {"type": OrderType.LIMIT, "limit": 100.005},
    ],
)
def test_perp_limit_stop_unsupported_first(kw: dict[str, object]) -> None:
    for qty in (1.0, 0.0005, 0.0015):
        o = _mk(Side.BUY, qty, symbol="P", **kw)  # pyright: ignore[reportArgumentType]
        assert _perp(o, 0.0) == "unsupported_order_type"


def test_perp_dust_full_close_not_refused() -> None:
    held = 0.8999999999999999
    assert held < 0.9
    for ro in (False, True):
        assert _perp(_pm(Side.SELL, 0.9, reduce_only=ro), 0.0, held=held) == "new"
    assert _perp(_pm(Side.BUY, 0.9, reduce_only=True), 0.0, held=-held) == "new"


def test_perp_qty_rules() -> None:
    assert _perp(_pm(Side.BUY, 0.0005), 1e6) == "below_min_qty"
    assert _perp(_pm(Side.BUY, 0.0015), 1e6) == "qty_off_step"


def test_spot_oversell_tolerance_ulp_error() -> None:
    held = 1e6
    qty = math.nextafter(math.nextafter(held, math.inf), math.inf)
    assert qty > held
    view = FakeView(held={"AAAUSDT": held})
    assert _reason(_mk(Side.SELL, qty), view=view) == "new"


def test_spot_oversell_tolerance_summed_floats() -> None:
    held = 0.0
    for _ in range(1000):
        held += 1000.001
    sell = round(held / 0.001) * 0.001
    view = FakeView(held={"AAAUSDT": held})
    assert _reason(_mk(Side.SELL, sell), view=view) == "new"


def test_spot_oversell_one_step_and_half_step_cap() -> None:
    view = FakeView(held={"AAAUSDT": 1.0})
    assert _reason(_mk(Side.SELL, 1.001), view=view) == "insufficient_holdings"
    big = FakeView(held={"BBBUSDT": 1e12})
    assert _reason(_mk(Side.SELL, 1e12 + 0.1, symbol="BBBUSDT"), BBB, 20.0, big) == (
        "insufficient_holdings"
    )


def test_programmer_errors() -> None:
    with pytest.raises(ExecutionError):
        validate_order(_mk(Side.BUY, 1.0, symbol="BBBUSDT"), AAA, 100.0, FakeView())
    for ref in (0.0, float("nan"), -1.0):
        with pytest.raises(ExecutionError):
            validate_order(_mk(Side.BUY, 1.0), AAA, ref, FakeView())


@given(q=st.floats(min_value=0.0, max_value=1e6), inst=st.sampled_from([AAA, BBB]))
def test_round_qty_down_properties(q: float, inst: Instrument) -> None:
    r = round_qty_down(q, inst)
    assert 0 <= q - r < inst.qty_step + 1e-9
    assert round_qty_down(r, inst) == r


def test_round_qty_down_numpy_scalar() -> None:
    import numpy as np

    r = round_qty_down(np.float64(1.2345), AAA)  # pyright: ignore[reportArgumentType]
    assert r == pytest.approx(1.234, abs=1e-12)
    assert type(r) is float


def test_round_qty_down_huge_chains_invariant_error() -> None:
    from bt.core.errors import InvariantError

    with pytest.raises(ExecutionError) as ei:
        round_qty_down(1e300, _inst("HUGE", 1e-8, 1e-8))
    assert isinstance(ei.value.__cause__, InvariantError)
