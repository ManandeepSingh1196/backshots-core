"""Fill.charges in the account and trades table, and fee_bound sizing (ticket T118).

Expected numbers are hand-computed; the working is in each docstring.
"""

import math
from datetime import UTC, datetime

import pytest

from bt.core.errors import EngineError, ExecutionError, InvariantError, PortfolioError
from bt.core.types import Fill, Instrument, InstrumentKind, Order, OrderStatus, OrderType, Side
from bt.engine.rebalance import weights_to_orders
from bt.execution.rules import FeeBound, validate_order
from bt.portfolio.portfolio import Portfolio
from tests.unit.test_rebalance import FakeCtx

TS = datetime(2024, 1, 1, tzinfo=UTC)
ABS = 1e-9


def inst(
    sym: str = "A", kind: InstrumentKind = InstrumentKind.SPOT, step: float = 0.001
) -> Instrument:
    return Instrument(sym, sym, kind, sym, "USDT", step, step, 1.0, 0.01, 0.001, 0.001, 1.0, 0.0)


def flat16(i: Instrument, side: Side, n: float) -> float:
    return 16.0


def qtys(
    weights: dict[str, float], ctx: FakeCtx, bound: FeeBound, **kw: object
) -> dict[str, float]:
    orders, _ = weights_to_orders(weights, ctx, 0.0, 1.0, fee_bound=bound, **kw)  # type: ignore[arg-type]
    return {o.symbol: o.qty for o in orders}


def fill(side: Side, qty: float, price: float, fee: float, charges: float) -> Fill:
    return Fill("o", "A", TS, side, qty, price, fee, 0.0, False, charges)


# --- account ---------------------------------------------------------------------------------


def test_fill_charges_default_zero_and_finite() -> None:
    assert Fill("o", "A", TS, Side.BUY, 1, 1, 0.0, 0.0, False).charges == pytest.approx(
        0.0, abs=ABS
    )
    assert fill(Side.BUY, 1, 1, 0.0, -2.0).charges == pytest.approx(-2.0, abs=ABS)
    with pytest.raises(InvariantError):
        fill(Side.BUY, 1, 1, 0.0, math.nan)


def test_spot_pays_fee_plus_charges() -> None:
    """1000 - (10*10 + 1 + 2) = 897; sell 10 @ 10 with charges -3: 897 + 100 - (1 - 3) = 999."""
    pf = Portfolio(1000.0, [inst()])
    pf.apply_fill(fill(Side.BUY, 10, 10, 1.0, 2.0))
    assert pf.cash == pytest.approx(897.0, abs=ABS)
    pf.apply_fill(fill(Side.SELL, 10, 10, 1.0, -3.0))
    assert pf.cash == pytest.approx(999.0, abs=ABS)
    pf.mark(TS, {})
    assert pf.snapshot().fees_paid == pytest.approx(1.0, abs=ABS)  # (1 + 2) + (1 - 3)


def test_perp_pays_fee_plus_charges() -> None:
    """Wallet 2000 - (1 + 2) = 1997; close 10 @ 110 (pnl 100): 1997 + 100 - 3 = 2094."""
    pf = Portfolio(2000.0, [inst(kind=InstrumentKind.PERP)])
    pf.apply_fill(fill(Side.BUY, 10, 100, 1.0, 2.0))
    assert pf.cash == pytest.approx(1997.0, abs=ABS)
    pf.apply_fill(fill(Side.SELL, 10, 110, 1.0, 2.0))
    assert pf.cash == pytest.approx(2094.0, abs=ABS)
    pf.mark(TS, {})
    assert pf.snapshot().fees_paid == pytest.approx(6.0, abs=ABS)


# --- validate_order --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cash", "status"), [(116.0, OrderStatus.NEW), (115.9, OrderStatus.REJECTED)]
)
def test_validate_spot_buy_with_bound(cash: float, status: OrderStatus) -> None:
    """Buy 1 @ 100 with a flat 16 bound needs 116 (boundary inclusive)."""
    order = Order("o", "A", Side.BUY, 1.0, OrderType.MARKET)
    view = Portfolio(cash, [inst()]).view()
    assert validate_order(order, inst(), 100.0, view, fee_bound=flat16).status == status


# --- sizing ----------------------------------------------------------------------------------


def test_old_minus_eight_case_sizes_to_what_fits() -> None:
    """Cash 144, rate 0.125, per order 16, price 1: n + 0.125 n + 16 <= 144 gives n <= 113.78,
    qty 113; cash after = 144 - 113 - 14.125 - 16 = 0.875."""
    ctx = FakeCtx(equity=144.0, cash=144.0, refs={"A": 1.0}, insts={"A": inst(step=1.0)})

    def bound(i: Instrument, side: Side, n: float) -> float:
        return 0.125 * n + 16.0

    assert qtys({"A": 1.0}, ctx, bound) == {"A": pytest.approx(113.0, abs=ABS)}
    pf = Portfolio(144.0, [inst()])
    pf.apply_fill(fill(Side.BUY, 113, 1, 0.125 * 113, 16.0))
    assert pf.cash == pytest.approx(0.875, abs=ABS)


def test_buy_bound_uses_buffered_notional() -> None:
    """n = 101 q and n + 0.01 n <= 1000: q <= 1000 / 102.01 = 9.8029, floored 9.802."""
    ctx = FakeCtx(refs={"A": 100.0}, insts={"A": inst()})
    got = qtys({"A": 1.0}, ctx, lambda i, s, n: 0.01 * n, cash_buffer=0.01)
    assert got == {"A": pytest.approx(9.802, abs=ABS)}


def test_two_buys_share_one_scale() -> None:
    """500 k + 500 k + 2 * 16 <= 1000: k = 0.968, so 4.84 A @ 100 and 9.68 B @ 50."""
    got = qtys({"A": 0.5, "B": 0.5}, FakeCtx(insts={"A": inst(), "B": inst("B")}), flat16)
    assert got["A"] == pytest.approx(4.84, abs=0.001001)
    assert got["B"] == pytest.approx(9.68, abs=0.001001)
    assert 100 * got["A"] + 50 * got["B"] + 32 <= 1000 + 1e-6


def test_no_cash_no_buy() -> None:
    orders, skipped = weights_to_orders({"A": 1.0}, FakeCtx(cash=0.0), 0.0, 1.0, fee_bound=flat16)
    assert orders == []
    assert [s.symbol for s in skipped] == ["A"]


def test_new_sell_proceeds_are_net_of_bound() -> None:
    """Sell 10 B @ 50 funds 500 - 16 = 484; 100 q + 16 <= 484 gives q = 4.68."""
    ctx = FakeCtx(equity=500.0, cash=0.0, held={"B": 10.0}, insts={"A": inst(), "B": inst("B")})
    assert qtys({"A": 1.0}, ctx, flat16) == {
        "A": pytest.approx(4.68, abs=ABS),
        "B": pytest.approx(10.0, abs=ABS),
    }


def test_open_orders_reserve_and_credit_with_bound() -> None:
    """Open buy 2 B @ 50 reserves 116: 100 q + 16 <= 884 gives 8.68. An open market sell of
    10 B @ 50 credits 484 to cash 0: 100 q + 16 <= 484 gives 4.68."""
    insts = {"A": inst(), "B": inst("B")}
    buy = Order("x", "B", Side.BUY, 2.0, OrderType.MARKET)
    got = qtys({"A": 0.9, "B": 0.1}, FakeCtx(insts=insts), flat16, open_orders=[buy])
    assert got == {"A": pytest.approx(8.68, abs=ABS)}
    sell = Order("y", "B", Side.SELL, 10.0, OrderType.MARKET)
    ctx = FakeCtx(equity=500.0, cash=0.0, held={"B": 10.0}, insts=insts)
    got = qtys({"A": 1.0}, ctx, flat16, open_orders=[sell])
    assert got == {"A": pytest.approx(4.68, abs=ABS)}


def test_bound_is_refused_for_perps() -> None:
    p = inst(kind=InstrumentKind.PERP)
    order = Order("o", "A", Side.BUY, 1.0, OrderType.MARKET)
    with pytest.raises(ExecutionError):
        validate_order(order, p, 100.0, Portfolio(1000.0, [p]).view(), fee_bound=flat16)
    with pytest.raises(EngineError):
        qtys({"A": 1.0}, FakeCtx(refs={"A": 100.0}, insts={"A": p}), flat16)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -1.0])
def test_bad_bound_is_refused(bad: float) -> None:
    order = Order("o", "A", Side.BUY, 1.0, OrderType.MARKET)
    with pytest.raises(ExecutionError):
        validate_order(
            order, inst(), 100.0, Portfolio(1000.0, [inst()]).view(), fee_bound=lambda i, s, n: bad
        )
    with pytest.raises(ExecutionError):
        qtys({"A": 1.0}, FakeCtx(refs={"A": 100.0}, insts={"A": inst()}), lambda i, s, n: bad)


def test_haircut_lowers_sale_proceeds_but_not_their_charge() -> None:
    """Sell B 1 @ 100, buffer 0.1, bound 1.71 n: the charge is on 100, not 90, so the sale nets
    90 - 171 = -81 and leaves 100 - 81 = 19: q * 1.1 <= 19 gives 17 A. The sale at 100 leaves
    100 + 100 - 171 = 29, which covers them. The same for an open market sell."""
    insts = {"A": inst(step=1.0), "B": inst("B", step=1.0)}

    def bound(i: Instrument, side: Side, n: float) -> float:
        return 1.71 * n if i.symbol == "B" else 0.0

    refs: dict[str, float | None] = {"A": 1.0, "B": 100.0}
    ctx = FakeCtx(equity=200.0, cash=100.0, held={"B": 1.0}, refs=refs, insts=insts)
    got = qtys({"A": 1.0}, ctx, bound, cash_buffer=0.1)
    assert got == {"A": pytest.approx(17.0, abs=ABS), "B": pytest.approx(1.0, abs=ABS)}
    sell = Order("y", "B", Side.SELL, 1.0, OrderType.MARKET)
    got = qtys({"A": 0.5}, ctx, bound, cash_buffer=0.1, open_orders=[sell])
    assert got == {"A": pytest.approx(17.0, abs=ABS)}


@pytest.mark.parametrize("equity", [0.0, -1.0])
def test_bound_is_refused_for_perps_without_equity(equity: float) -> None:
    ctx = FakeCtx(equity=equity, insts={"A": inst(kind=InstrumentKind.PERP)}, refs={"A": 100.0})
    with pytest.raises(EngineError):
        qtys({}, ctx, flat16)
    assert weights_to_orders({}, ctx, 0.0, 1.0) == ([], [])


def test_sale_that_lowers_cash_below_zero_is_refused() -> None:
    """Cash 1 - 1 = 0 after the buy; selling 1 @ 1 with charges 2 would leave -1. With charges
    1 it leaves 0, and a sale that raises cash is taken."""
    pf = Portfolio(1.0, [inst()])
    pf.apply_fill(fill(Side.BUY, 1, 1, 0.0, 0.0))
    with pytest.raises(PortfolioError):
        pf.apply_fill(fill(Side.SELL, 1, 1, 0.0, 2.0))
    assert pf.cash == pytest.approx(0.0, abs=ABS)
    assert pf.position("A").qty == pytest.approx(1.0, abs=ABS)
    pf.mark(TS, {})
    assert pf.snapshot().fees_paid == pytest.approx(0.0, abs=ABS)
    pf.apply_fill(fill(Side.SELL, 1, 1, 0.0, 1.0))
    assert pf.cash == pytest.approx(0.0, abs=ABS)
