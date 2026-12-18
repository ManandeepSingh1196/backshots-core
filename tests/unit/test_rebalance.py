from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime

import numpy as np
import pytest

from bt.core.errors import EngineError, InvariantError, StrategyError
from bt.core.events import SkippedOrder
from bt.core.types import (
    Book,
    FundingEvent,
    Instrument,
    InstrumentKind,
    Order,
    OrderType,
    PositionView,
    Side,
)
from bt.costs.tax import PerDisposalTax
from bt.engine.rebalance import REBALANCE_TAG, rebalance_order_id, weights_to_orders
from bt.portfolio.lots import FifoLotBook
from bt.strategy.context import HistoryView, OpenInterestView
from tests.support.tax_settings import per_disposal

TS = datetime(2024, 1, 2, tzinfo=UTC)


def _inst(
    sym: str,
    step: float = 0.001,
    min_qty: float = 0.001,
    kind: InstrumentKind = InstrumentKind.SPOT,
) -> Instrument:
    return Instrument(sym, sym, kind, sym, "USDT", min_qty, step, 5.0, 0.01, 0.001, 0.001, 1.0, 0.0)


@dataclass
class _Hist:
    close: np.ndarray


@dataclass
class FakeCtx:
    equity: float = 1000.0
    cash: float = 1000.0
    buy_buffer: float = 0.0
    held: Mapping[str, float] = field(default_factory=dict[str, float])
    refs: Mapping[str, float | None] = field(default_factory=lambda: {"A": 100.0, "B": 50.0})
    insts: Mapping[str, Instrument] = field(
        default_factory=lambda: {"A": _inst("A"), "B": _inst("B")}
    )
    now: datetime = TS
    posted: Mapping[str, float] = field(default_factory=dict[str, float])
    entry: Mapping[str, float] = field(default_factory=dict[str, float])

    def history(self, symbol: str, n: int) -> HistoryView:
        r = self.refs.get(symbol)
        arr = np.array([] if r is None else [r], dtype=np.float64)
        return _Hist(arr)  # pyright: ignore[reportReturnType]

    def book_cash(self, book: Book) -> float:
        return self.cash

    def funding_history(self, symbol: str, n: int) -> Sequence[FundingEvent]:
        return ()

    def open_interest(self, symbol: str, n: int) -> OpenInterestView:
        raise NotImplementedError

    def is_signal(self, symbol: str) -> bool:
        return False

    def sale_credit(self, symbol: str, qty: float) -> float:
        return 0.0

    def position(self, symbol: str) -> PositionView:
        return PositionView(
            symbol,
            self.held.get(symbol, 0.0),
            self.entry.get(symbol, 0.0),
            0.0,
            0.0,
            self.posted.get(symbol, 0.0),
        )

    def instrument(self, symbol: str) -> Instrument:
        return self.insts[symbol]

    def symbols(self) -> Sequence[str]:
        return tuple(self.insts)

    def log(self, msg: str, **fields: object) -> None:
        pass


BUF = 0.006


def run(
    weights: Mapping[str, float],
    ctx: FakeCtx | None = None,
    band: float = 0.02,
    cap: float = 2.0,
    open_orders: Sequence[Order] = (),
    buf: float = BUF,
) -> tuple[list[Order], list[SkippedOrder]]:
    return weights_to_orders(
        weights, ctx or FakeCtx(), band, cap, open_orders=open_orders, cash_buffer=buf
    )


def simple(orders: list[Order]) -> list[tuple[str, str, float]]:
    return [(o.symbol, o.side.value, o.qty) for o in orders]


def check(orders: list[Order], expected: list[tuple[str, Side, float]]) -> None:
    assert [(o.symbol, o.side, o.qty) for o in orders] == [
        (s, sd, pytest.approx(q, abs=1e-9)) for s, sd, q in expected
    ]


def mkt(side: Side, sym: str, qty: float, oid: str = "x1") -> Order:
    return Order(oid, sym, side, qty)


def test_plain() -> None:
    orders, skipped = run({"A": 0.5})
    check(orders, [("A", Side.BUY, 5.0)])
    assert skipped == []
    assert orders[0].type == OrderType.MARKET
    assert orders[0].tag == REBALANCE_TAG


def test_near_one_scaled() -> None:
    orders, _ = run({"A": 1.0})
    check(orders, [("A", Side.BUY, 9.93)])
    k = 1000 / (1000 * 1.001 * 1.006)
    assert k == pytest.approx(0.9930427425, abs=1e-9)


def test_buffer_proves_itself() -> None:
    def fill(qty: float, open_: float) -> float:
        # next open with 10 bps slippage, then 10 bps fee
        return qty * open_ * 1.001 * 1.001

    assert fill(9.93, 100.5) == pytest.approx(999.961928, abs=1e-4)
    assert fill(9.93, 100.5) <= 1000
    assert fill(9.93, 100.6) == pytest.approx(1000.956915, abs=1e-4)
    assert fill(9.93, 100.6) > 1000
    orders, _ = run({"A": 1.0}, buf=0.0)
    check(orders, [("A", Side.BUY, 9.99)])
    assert fill(9.99, 100.5) == pytest.approx(1006.003994, abs=1e-4)
    assert fill(9.99, 100.5) > 1000


def test_rotation() -> None:
    orders, _ = run({"B": 1.0}, FakeCtx(cash=0.0, held={"A": 10.0}))
    check(orders, [("A", Side.SELL, 10.0), ("B", Side.BUY, 19.721)])


def test_band_exact_trades() -> None:
    orders, skipped = run({"A": 0.12}, FakeCtx(cash=900.0, held={"A": 1.0}))
    check(orders, [("A", Side.BUY, 0.2)])
    assert skipped == []


def test_band_below() -> None:
    assert run({"A": 0.1199}, FakeCtx(cash=900.0, held={"A": 1.0})) == ([], [])


def test_band_applies_to_exits() -> None:
    assert run({}, FakeCtx(cash=985.0, held={"A": 0.15})) == ([], [])


def test_skip_below_min_notional_buy() -> None:
    orders, skipped = run({"A": 0.104}, FakeCtx(cash=900.0, held={"A": 1.0}), band=0.0)
    assert orders == []
    assert skipped == [SkippedOrder(TS, "A", Side.BUY, 0.04, 100.0, "below_min_notional")]


def test_skip_below_min_notional_sell() -> None:
    ctx = FakeCtx(equity=100.0, cash=100.0, held={"A": 0.04})
    orders, skipped = run({}, ctx, band=0.0)
    assert orders == []
    assert skipped == [SkippedOrder(TS, "A", Side.SELL, 0.04, 100.0, "below_min_notional")]


def test_skip_zero_qty() -> None:
    ctx = FakeCtx(insts={"A": _inst("A", step=1.0, min_qty=1.0), "B": _inst("B")})
    orders, skipped = run({"A": 0.05}, ctx)
    assert orders == []
    assert skipped == [SkippedOrder(TS, "A", Side.BUY, 0.0, 100.0, "zero_qty")]


def test_skip_below_min_qty() -> None:
    ctx = FakeCtx(
        equity=100.0,
        cash=100.0,
        insts={"A": _inst("A", step=0.01, min_qty=0.1), "B": _inst("B")},
    )
    _, skipped = run({"A": 0.05}, ctx)
    assert skipped == [SkippedOrder(TS, "A", Side.BUY, 0.05, 100.0, "below_min_qty")]


def test_exactly_min_notional() -> None:
    orders, skipped = run({"B": 0.005}, band=0.0)
    check(orders, [("B", Side.BUY, 0.1)])
    assert skipped == []


def test_gross_cap_fits() -> None:
    orders, _ = run({"A": 3, "B": 1}, FakeCtx(cash=3000.0))
    check(orders, [("A", Side.BUY, 15.0), ("B", Side.BUY, 10.0)])


def test_gross_cap_scaled_by_cash() -> None:
    orders, _ = run({"A": 3, "B": 1})
    check(orders, [("A", Side.BUY, 7.447), ("B", Side.BUY, 4.965)])


def test_gross_exactly_cap_not_scaled() -> None:
    orders, _ = run({"A": 1.5, "B": 0.5}, FakeCtx(cash=3000.0))
    check(orders, [("A", Side.BUY, 15.0), ("B", Side.BUY, 10.0)])


def test_open_buy_netted() -> None:
    orders, _ = run({"A": 0.5}, open_orders=[mkt(Side.BUY, "A", 2.0)])
    check(orders, [("A", Side.BUY, 3.0)])


def test_open_buy_reserve_shrinks_budget() -> None:
    orders, _ = run({"A": 1.0}, open_orders=[mkt(Side.BUY, "A", 2.0)])
    check(orders, [("A", Side.BUY, 7.93)])


def test_open_sell_nets_to_target() -> None:
    ctx = FakeCtx(cash=500.0, held={"A": 5.0})
    assert run({"A": 0.2}, ctx, open_orders=[mkt(Side.SELL, "A", 3.0)]) == ([], [])


def test_sell_capped_at_holdings() -> None:
    ctx = FakeCtx(cash=700.0, held={"A": 3.0})
    orders, _ = run({}, ctx, open_orders=[mkt(Side.BUY, "A", 5.0)])
    check(orders, [("A", Side.SELL, 3.0)])


def test_open_limit_buy_reserved_no_skip() -> None:
    lim = Order("l1", "A", Side.BUY, 2.0, OrderType.LIMIT, limit_price=90.0)
    orders, skipped = run({"B": 0.5}, open_orders=[lim])
    check(orders, [("B", Side.BUY, 10.0)])
    assert skipped == []


def test_open_market_sell_credited() -> None:
    ctx = FakeCtx(cash=0.0, held={"A": 10.0})
    orders, _ = run({"B": 1.0}, ctx, open_orders=[mkt(Side.SELL, "A", 10.0)])
    check(orders, [("B", Side.BUY, 19.721)])


def test_open_limit_sell_not_credited() -> None:
    ctx = FakeCtx(cash=0.0, held={"A": 10.0})
    lim = Order("l1", "A", Side.SELL, 10.0, OrderType.LIMIT, limit_price=101.0)
    orders, skipped = run({"B": 1.0}, ctx, open_orders=[lim])
    assert orders == []
    assert skipped == [SkippedOrder(TS, "B", Side.BUY, 0.0, 50.0, "zero_qty")]


def test_full_exit_unrounded() -> None:
    held = 0.30000000000000004
    ctx = FakeCtx(
        equity=100.0,
        cash=70.0,
        insts={"A": _inst("A", step=0.1), "B": _inst("B")},
        held={"A": held},
    )
    orders, _ = run({}, ctx)
    assert orders[0].qty == held


def test_partial_sell_rounds_down() -> None:
    orders, _ = run({"A": 0.5}, FakeCtx(cash=0.0, held={"A": 10.0}))
    check(orders, [("A", Side.SELL, 5.0)])


@pytest.mark.parametrize(
    "weights", [{"A": -0.1}, {"A": None}, {"A": float("nan")}, {"A": float("inf")}, {"A": True}]
)
def test_bad_weights(weights: dict[str, object]) -> None:
    with pytest.raises(StrategyError, match="'A'"):
        run(weights)  # pyright: ignore[reportArgumentType]


def test_unknown_weight_symbol() -> None:
    with pytest.raises(StrategyError, match="'Z'"):
        run({"Z": 0.1})


def test_np_bool_weight_rejected() -> None:
    with pytest.raises(StrategyError):
        run({"A": np.bool_(True)})  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("band", [-0.1, float("nan"), None, True])
def test_bad_band(band: object) -> None:
    with pytest.raises(EngineError):
        run({"A": 0.5}, band=band)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("cap", [0, float("inf"), True])
def test_bad_cap(cap: object) -> None:
    with pytest.raises(EngineError):
        run({"A": 0.5}, cap=cap)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("buf", [-0.1, 1.0, float("nan")])
def test_bad_buffer(buf: float) -> None:
    with pytest.raises(EngineError):
        run({"A": 0.5}, buf=buf)


def test_mixed_kinds_rejected() -> None:
    # Replaces the M2 test_perp_rejected: perps are now supported (T047), so only a mix of
    # spot and perp instruments is an error.
    ctx = FakeCtx(insts={"A": _inst("A", kind=InstrumentKind.PERP), "B": _inst("B")})
    with pytest.raises(EngineError):
        run({"B": 0.5}, ctx)


def test_no_history() -> None:
    ctx = FakeCtx(refs={"A": None, "B": 50.0})
    # a symbol that has no bar yet is skipped (a late listing), not an error
    orders, skipped = run({"A": 0.5}, ctx)
    assert orders == []
    assert [(s.symbol, s.reason, s.ref_price, s.qty) for s in skipped] == [
        ("A", "no_price_history", 0.0, 0.0)
    ]
    assert run({"B": 0.0}, ctx) == ([], [])
    assert run({}, ctx) == ([], [])


def test_zero_equity() -> None:
    assert run({"A": 0.5}, FakeCtx(equity=0.0, cash=0.0)) == ([], [])


def test_numpy_inputs_and_plain_floats() -> None:
    orders, _ = run({"A": np.float32(0.5), "B": np.int64(0)})  # pyright: ignore[reportArgumentType]
    check(orders, [("A", Side.BUY, 5.0)])
    ctx = FakeCtx(
        refs={"A": np.float64(100.0), "B": np.float64(50.0)},  # pyright: ignore[reportArgumentType]
        held={"A": np.float64(0.04)},  # pyright: ignore[reportArgumentType]
    )
    orders2, skipped = run({"B": np.int64(1)}, ctx, band=0.0)  # pyright: ignore[reportArgumentType]
    for o in orders + orders2:
        assert type(o.qty) is float
    assert skipped
    for s in skipped:
        assert type(s.ref_price) is float
        assert type(s.qty) is float


def test_deterministic_and_ids() -> None:
    a = run({"A": 0.3, "B": 0.3})
    b = run({"B": 0.3, "A": 0.3})
    assert a == b
    assert rebalance_order_id("BTCUSDT", TS) == "bt-rb-BTCUSDT-202401020000"
    assert all(o.tag == "rebalance" for o in a[0])


def test_gross_cap_counterexample_dust_stays() -> None:
    """Cap 0.5: B buys to the capped target while sub-minimum dust in C stays."""
    insts = {s: _inst(s) for s in "ABC"}
    ctx = FakeCtx(
        equity=10.001,
        cash=10.0,
        held={"C": 0.001},
        refs={"A": 1.0, "B": 1.0, "C": 1.0},
        insts=insts,
    )
    orders, skipped = run({"B": 1.0}, ctx, band=0.0, cap=0.5, buf=0.0)
    check(orders, [("B", Side.BUY, 5.0)])
    assert skipped == [SkippedOrder(TS, "C", Side.SELL, 0.001, 1.0, "below_min_notional")]


def test_unknown_open_order_symbol() -> None:
    with pytest.raises(EngineError):
        run({"A": 0.5}, open_orders=[mkt(Side.BUY, "Z", 1.0)])


@pytest.mark.parametrize("big", [10**400, -(10**400)])
def test_overflowing_ints(big: int) -> None:
    with pytest.raises(StrategyError):
        run({"A": big})
    with pytest.raises(EngineError):
        run({"A": 0.5}, band=big)


def test_gross_sum_overflow() -> None:
    with pytest.raises(StrategyError):
        run({"A": 1e308, "B": 1e308})


# ---- perps ----


def _perp(
    sym: str, step: float = 0.01, rate: float = 0.0, kind: InstrumentKind = InstrumentKind.PERP
) -> Instrument:
    return Instrument(sym, sym, kind, sym, "USDT", 0.01, step, 5.0, 0.01, rate, rate, 20.0, 0.025)


def pctx(
    held: Mapping[str, float] | None = None,
    *,
    posted: Mapping[str, float] | None = None,
    equity: float = 1000.0,
    cash: float | None = None,
    refs: Mapping[str, float | None] | None = None,
    steps: tuple[float, float] = (0.01, 0.01),
    rate: float = 0.0,
) -> FakeCtx:
    held = held or {}
    posted = posted or {}
    return FakeCtx(
        equity=equity,
        cash=equity if cash is None else cash,
        held=held,
        refs=refs or {"A": 100.0, "B": 50.0},
        insts={"A": _perp("A", steps[0], rate), "B": _perp("B", steps[1], rate)},
        posted=posted,
        entry=dict.fromkeys(held, 100.0) | ({"B": 50.0} if "B" in held else {}),
    )


def prun(
    weights: Mapping[str, float],
    ctx: FakeCtx,
    band: float = 0.02,
    cap: float = 2.0,
    open_orders: Sequence[Order] = (),
    buf: float = 0.0,
    lev: float = 2.0,
) -> tuple[list[Order], list[SkippedOrder]]:
    return weights_to_orders(
        weights, ctx, band, cap, open_orders=open_orders, cash_buffer=buf, margin_leverage=lev
    )


def test_perp_short_from_flat() -> None:
    orders, skipped = prun({"A": -0.5}, pctx())
    check(orders, [("A", Side.SELL, 5.0)])
    assert not orders[0].reduce_only
    assert skipped == []


def test_perp_exit_short() -> None:
    orders, _ = prun({}, pctx({"A": -3.0}, posted={"A": 150.0}))
    check(orders, [("A", Side.BUY, 3.0)])
    assert orders[0].reduce_only


def test_perp_exit_bypasses_min_notional_reduce_does_not() -> None:
    orders, skipped = prun({}, pctx({"A": 0.04}, posted={"A": 2.0}), band=0.0)
    check(orders, [("A", Side.SELL, 0.04)])
    assert orders[0].reduce_only
    assert skipped == []
    orders, skipped = prun({"A": 0.096}, pctx({"A": 1.0}, posted={"A": 50.0}), band=0.0)
    assert orders == []
    assert [(k.symbol, k.reason) for k in skipped] == [("A", "below_min_notional")]
    assert skipped[0].qty == pytest.approx(0.04, abs=1e-9)


def test_perp_exit_below_min_qty_skipped() -> None:
    orders, skipped = prun({}, pctx({"A": 0.005}), band=0.0)
    assert orders == []
    assert [k.reason for k in skipped] == ["below_min_qty"]


def test_perp_flip_waits() -> None:
    orders, _ = prun({"A": -0.5}, pctx({"A": 1.0}, posted={"A": 50.0}))
    check(orders, [("A", Side.SELL, 1.0)])
    assert orders[0].reduce_only
    orders, _ = prun({"A": -0.5}, pctx())
    check(orders, [("A", Side.SELL, 5.0)])


def test_perp_reduce() -> None:
    orders, _ = prun({"A": 0.5}, pctx({"A": 10.0}, posted={"A": 500.0}))
    check(orders, [("A", Side.SELL, 5.0)])
    assert not orders[0].reduce_only
    orders, _ = prun({"A": -0.5}, pctx({"A": -10.0}, posted={"A": 500.0}))
    check(orders, [("A", Side.BUY, 5.0)])
    assert not orders[0].reduce_only


def test_perp_grow_existing_short() -> None:
    orders, _ = prun({"A": -1.0}, pctx({"A": -5.0}, posted={"A": 250.0}))
    check(orders, [("A", Side.SELL, 5.0)])


def test_perp_left_alone_gross() -> None:
    # The T037 bug: the 8 @ 100 position sits inside the band and counts against the cap.
    ctx = pctx({"A": 8.0}, posted={"A": 400.0})
    orders, skipped = prun({"A": 0.75, "B": 0.75}, ctx, band=0.06, cap=1.5)
    check(orders, [("B", Side.BUY, 14.0)])
    assert skipped == []
    assert pytest.approx(1500, abs=1e-9) == 800 + 14 * 50


def test_perp_floored_reduce_counts_as_left() -> None:
    ctx = pctx({"A": 12.0}, posted={"A": 600.0}, steps=(1.0, 0.001))
    orders, _ = prun({"A": 0.955, "B": 0.845}, ctx, band=0.0, cap=1.8)
    check(orders, [("A", Side.SELL, 2.0), ("B", Side.BUY, 16.0)])
    assert pytest.approx(1800, abs=1e-9) == (12 - 2) * 100 + 16 * 50


def test_perp_skipped_reducer_counts_as_alone() -> None:
    ctx = pctx({"A": 1.0}, posted={"A": 50.0})
    orders, skipped = prun({"A": 0.096, "B": 0.904}, ctx, band=0.0, cap=1.0)
    check(orders, [("B", Side.BUY, 18.0)])  # room 1000 - 100 = 900, not 996
    assert [k.reason for k in skipped] == ["below_min_notional"]


def test_perp_margin_budget_binds() -> None:
    ctx = pctx({"A": 12.0}, posted={"A": 600.0}, rate=0.0005)
    orders, _ = prun({"A": 1.2, "B": 0.8}, ctx, buf=0.001)
    check(orders, [("B", Side.BUY, 15.96)])
    assert pytest.approx(798, abs=1e-9) == 15.96 * 50


def test_perp_credit_from_reduce() -> None:
    # Reducing 5 of 10 @ 100 (posted 500) at ref 120 frees 349.1003; free 500; budget 849.1003.
    ctx = pctx(
        {"A": 10.0},
        posted={"A": 500.0},
        equity=1200.0,
        cash=1000.0,
        refs={"A": 120.0, "B": 50.0},
        rate=0.0005,
    )
    orders, _ = prun({"A": 0.5, "B": 1.5}, ctx, buf=0.001)
    check(orders, [("A", Side.SELL, 5.0), ("B", Side.BUY, 33.89)])
    # need = 1800 * 0.5005 * 1.001 = 901.8, above the budget: 849.1003 / 0.5010005 / 50 = 33.896
    assert not orders[1].reduce_only


def test_perp_open_market_exit_credited() -> None:
    ctx = pctx({"A": 10.0}, posted={"A": 500.0}, cash=700.0)
    pending = [mkt(Side.SELL, "A", 10.0)]
    orders, _ = prun({"B": 1.6}, ctx, open_orders=pending)
    check(orders, [("B", Side.BUY, 28.0)])  # budget 200 + 500 = 700, need 800
    # a pending LIMIT sell is not credited
    lim = Order("x2", "A", Side.SELL, 10.0, OrderType.LIMIT, limit_price=100.0)
    orders, _ = prun({"B": 1.6}, ctx, open_orders=[lim])
    check(orders, [("B", Side.BUY, 8.0)])


def test_perp_open_opening_order_reserved() -> None:
    ctx = pctx(cash=500.0, rate=0.001)
    pending = [mkt(Side.BUY, "A", 5.0)]
    orders, _ = prun({"A": 0.5, "B": 1.0}, ctx, open_orders=pending, buf=0.01)
    # reserve 253.005, budget 246.995, need 506.01
    check(orders, [("B", Side.BUY, 9.76)])


def test_perp_pending_buy_at_target_no_order() -> None:
    orders, skipped = prun({"A": 0.5}, pctx(), open_orders=[mkt(Side.BUY, "A", 5.0)])
    assert (orders, skipped) == ([], [])


def test_perp_open_orders_use_running_qty() -> None:
    # held 1 (posted 50); SELL 3 closes 1 and opens short 2; BUY 2 then closes that short.
    ctx = pctx({"A": 1.0}, posted={"A": 50.0}, cash=300.0)
    pending = [mkt(Side.SELL, "A", 3.0, "x1"), mkt(Side.BUY, "A", 2.0, "x2")]
    orders, _ = prun({"B": 0.8}, ctx, open_orders=pending)
    # free 250, +50 close credit, -100 reserve, +100 credit of the second close = 300; need 400
    check(orders, [("B", Side.BUY, 12.0)])


def test_perp_no_room() -> None:
    # A (2 @ 1000, step 1) cannot shed 0.1: the floored reduce is skipped and counts whole.
    ctx = pctx(
        {"A": 2.0},
        posted={"A": 1000.0},
        cash=2000.0,
        refs={"A": 1000.0, "B": 50.0},
        steps=(1, 0.01),
    )
    ctx.entry = {"A": 1000.0}
    orders, skipped = prun({"A": 1.9, "B": 0.1}, ctx, band=0.0)
    assert orders == []
    assert [(k.symbol, k.reason) for k in skipped] == [("A", "zero_qty"), ("B", "zero_qty")]


def test_perp_zero_equity() -> None:
    assert prun({"A": 0.5}, pctx(equity=0.0, cash=0.0)) == ([], [])


def test_perp_return_order() -> None:
    ctx = pctx({"B": 3.0}, posted={"B": 75.0}, refs={"A": 100.0, "B": 50.0})
    orders, _ = prun({"A": 0.5}, ctx)
    check(orders, [("B", Side.SELL, 3.0), ("A", Side.BUY, 5.0)])
    assert [o.reduce_only for o in orders] == [True, False]
    assert orders[0].id == rebalance_order_id("B", TS)


def test_perp_mapping_order_irrelevant() -> None:
    a = prun({"A": 0.5, "B": -0.3}, pctx())
    b = prun({"B": -0.3, "A": 0.5}, pctx())
    assert a == b


def test_perp_negative_weight_spot_still_raises() -> None:
    with pytest.raises(StrategyError):
        run({"A": -0.5})


@pytest.mark.parametrize("bad", [0.5, 0.0, float("nan"), float("inf"), True, "2"])
def test_margin_leverage_validated(bad: object) -> None:
    with pytest.raises(EngineError):
        weights_to_orders({"A": 0.5}, pctx(), 0.02, 2.0, margin_leverage=bad)  # pyright: ignore[reportArgumentType]


def test_spot_ignores_margin_leverage() -> None:
    base = run({"A": 0.5, "B": 0.3})
    for lev in (1.0, 2.0, 7.5):
        out = weights_to_orders({"A": 0.5, "B": 0.3}, FakeCtx(), 0.02, 2.0, cash_buffer=BUF)
        out2 = weights_to_orders(
            {"A": 0.5, "B": 0.3}, FakeCtx(), 0.02, 2.0, cash_buffer=BUF, margin_leverage=lev
        )
        assert out == out2 == base


def _pending_ctx(held: float, cash: float = 1000.0) -> FakeCtx:
    return pctx({"A": held} if held else {}, posted={"A": 50.0 * held}, cash=cash)


def test_perp_exit_with_pending_buy_is_plain() -> None:
    # held 3 + pending BUY 2 (x0 = 5): reduce_only would be rejected while the BUY fills.
    ctx = _pending_ctx(3.0)
    orders, _ = prun({}, ctx, open_orders=[mkt(Side.BUY, "A", 2.0)])
    check(orders, [("A", Side.SELL, 5.0)])
    assert not orders[0].reduce_only
    # free 850 + credit 150 (closing 3 of actual held) - reserve 100 = 900; need 950
    orders, _ = prun({"B": 1.9}, ctx, open_orders=[mkt(Side.BUY, "A", 2.0)])
    check(orders, [("A", Side.SELL, 5.0), ("B", Side.BUY, 36.0)])


def test_perp_exit_of_pending_open_on_flat_is_plain_no_credit() -> None:
    ctx = _pending_ctx(0.0, cash=300.0)
    pending = [mkt(Side.BUY, "A", 5.0)]
    orders, _ = prun({}, ctx, open_orders=pending)
    check(orders, [("A", Side.SELL, 5.0)])
    assert not orders[0].reduce_only
    # budget 300 - 250 reserve = 50, no phantom credit; need 1000 -> qty 2
    orders, _ = prun({"B": 2.0}, ctx, open_orders=pending)
    check(orders, [("A", Side.SELL, 5.0), ("B", Side.BUY, 2.0)])


def test_perp_pending_sell_flips_x0_plain_buy_no_credit() -> None:
    ctx = _pending_ctx(3.0)
    pending = [mkt(Side.SELL, "A", 5.0)]
    orders, _ = prun({}, ctx, open_orders=pending)
    check(orders, [("A", Side.BUY, 2.0)])
    assert not orders[0].reduce_only
    # free 850 + credit 150 - reserve 100 = 900; the BUY closes nothing of actual held
    orders, _ = prun({"B": 1.9}, ctx, open_orders=pending)
    check(orders, [("A", Side.BUY, 2.0), ("B", Side.BUY, 36.0)])


def test_perp_pending_sell_smaller_exit_is_reduce_only() -> None:
    orders, _ = prun({}, _pending_ctx(3.0), open_orders=[mkt(Side.SELL, "A", 1.0)])
    check(orders, [("A", Side.SELL, 2.0)])
    assert orders[0].reduce_only


def test_perp_credit_requires_entry_price() -> None:
    ctx = pctx({"A": 3.0}, posted={"A": 150.0})
    ctx.entry = {}
    with pytest.raises(InvariantError):
        prun({"B": 1.0}, ctx, open_orders=[mkt(Side.SELL, "A", 1.0)])


def test_perp_same_side_pending_makes_exit_plain() -> None:
    # held 3, SELL 3 and BUY 1 pending (x0 = 1): at fill SELL 3 flattens, so reduce_only SELL 1
    # would be rejected and BUY 1 would leave a long 1.
    pending = [mkt(Side.SELL, "A", 3.0, "x1"), mkt(Side.BUY, "A", 1.0, "x2")]
    orders, _ = prun({}, _pending_ctx(3.0), open_orders=pending)
    check(orders, [("A", Side.SELL, 1.0)])
    assert not orders[0].reduce_only


def test_perp_plain_exit_keeps_min_notional() -> None:
    # held 0.02 + pending BUY 0.02 (x0 = 0.04, notional 4): a plain dust exit is skipped.
    ctx = pctx({"A": 0.02}, posted={"A": 1.0})
    orders, skipped = prun({}, ctx, band=0.0, open_orders=[mkt(Side.BUY, "A", 0.02)])
    assert orders == []
    assert [k.reason for k in skipped] == ["below_min_notional"]


# -- sale_withholding (spot tax) ----------------------------------


def _tax_setup(lots_spec: Sequence[tuple[float, float]]) -> tuple[PerDisposalTax, FifoLotBook]:
    lots = FifoLotBook()
    for qty, price in lots_spec:
        lots.add("A", qty, price, TS)
    return per_disposal(), lots


def _tax_ctx() -> FakeCtx:
    zero_fee = {s: replace(_inst(s), maker_fee=0.0, taker_fee=0.0) for s in ("A", "B")}
    return FakeCtx(
        equity=150.0, cash=0.0, held={"A": 1.0}, refs={"A": 150.0, "B": 10.0}, insts=zero_fee
    )


def test_sale_withholding_shrinks_buy_by_hand_numbers() -> None:
    # Sell 1 A: gain 50, tax 0.312*50 = 15.60, withholding 1.50, withheld 17.10. Budget 150-17.10 =
    # 132.90, need 150, k = 0.886, B buy 0.886*150/10 = 13.29 (not 15).
    model, lots = _tax_setup([(1.0, 100.0)])

    def withholding(s: str, q: float, p: float, k: float) -> float:
        return model.sale_withholding(s, q, p, 0.0, lots, k)

    orders, skipped = weights_to_orders(
        {"B": 1.0}, _tax_ctx(), 0.0, 2.0, cash_buffer=0.0, sale_withholding=withholding
    )
    assert skipped == []
    check(orders, [("A", Side.SELL, 1.0), ("B", Side.BUY, 13.29)])
    assert withholding("A", 1.0, 150.0, 0.0) == pytest.approx(17.10, abs=1e-9)


def test_sale_withholding_none_keeps_old_arithmetic() -> None:
    orders, _ = weights_to_orders({"B": 1.0}, _tax_ctx(), 0.0, 2.0, cash_buffer=0.0)
    check(orders, [("A", Side.SELL, 1.0), ("B", Side.BUY, 15.0)])


def test_sale_withholding_skip_qty_open_sell_then_new_sell() -> None:
    # lots 0.5@100, 0.5@200, ref 150. The open market SELL 0.5 consumes the 100 lot first:
    # gain 25, withheld 0.312*25 + 0.75 = 8.55. The new SELL 0.5 then sees the 200 lot: gain
    # -25, withholding only, 0.75.
    model, lots = _tax_setup([(0.5, 100.0), (0.5, 200.0)])
    seen: dict[tuple[float, float], float] = {}

    def withholding(s: str, q: float, p: float, k: float) -> float:
        out = model.sale_withholding(s, q, p, 0.0, lots, k)
        seen[(q, k)] = out
        return out

    orders, _ = weights_to_orders(
        {},
        _tax_ctx(),
        0.0,
        2.0,
        open_orders=[mkt(Side.SELL, "A", 0.5)],
        cash_buffer=0.0,
        sale_withholding=withholding,
    )
    check(orders, [("A", Side.SELL, 0.5)])
    assert seen[(0.5, 0.0)] == pytest.approx(8.55, abs=1e-9)
    assert seen[(0.5, 0.5)] == pytest.approx(0.75, abs=1e-9)
    assert len(seen) == 2


# --- fee_bound (a charge schedule's upper bound replaces the venue rate), T116 ---------------


def _flat_plus_rate(_sym: str, _side: Side, n: float) -> float:
    return 5.0 + 0.002 * n


def test_fee_bound_sizes_the_buy_to_the_bound() -> None:
    # all-in on A at 100 with cash 1000, buffer 0.006: the largest notional n with
    # (n + 5 + 0.002 n) * 1.006 <= 1000 is (1000 / 1.006 - 5) / 1.002 = 987.0616..., so qty
    # floors to 9.870 (the venue rate 0.001 would give 9.930, ignoring the flat 5)
    orders, _ = weights_to_orders(
        {"A": 1.0}, FakeCtx(), 0.02, 2.0, cash_buffer=BUF, fee_bound=_flat_plus_rate
    )
    check(orders, [("A", Side.BUY, 9.870)])
    for qty, fits in ((9.870, True), (9.871, False)):
        n = qty * 100.0
        assert ((n + _flat_plus_rate("A", Side.BUY, n)) * 1.006 <= 1000.0) is fits


def test_fee_bound_none_is_the_venue_arithmetic() -> None:
    a, _ = weights_to_orders({"A": 1.0}, FakeCtx(), 0.02, 2.0, cash_buffer=BUF)
    b, _ = weights_to_orders({"A": 1.0}, FakeCtx(), 0.02, 2.0, cash_buffer=BUF, fee_bound=None)
    # hand-computed: 1000 / (1000 * 1.001 * 1.006) of the 10 units, floored to 9.930
    check(a, [("A", Side.BUY, 9.930)])
    check(b, [("A", Side.BUY, 9.930)])


def test_fee_bound_reserves_for_open_buys_and_credits_sells_net_of_the_bound() -> None:
    ctx = FakeCtx(equity=1500.0, held={"B": 10.0})
    # B is sold (all 10 at 50 = 500; proceeds (500 - (5 + 1)) * (1 - 0.006) = 491.036), A bought
    # with cash 1000 + 491.036 < the (1500 + fee) * 1.006 it needs, so it is scaled to fit
    orders, _ = weights_to_orders(
        {"A": 1.0}, ctx, 0.02, 2.0, cash_buffer=BUF, fee_bound=_flat_plus_rate
    )
    buy = next(o for o in orders if o.side == Side.BUY)
    n = buy.qty * 100.0
    assert (n + _flat_plus_rate("A", Side.BUY, n)) * 1.006 <= 1000.0 + 491.036 + 1e-9
    assert (n + 0.1 + _flat_plus_rate("A", Side.BUY, n + 0.1)) * 1.006 > 1000.0 + 491.036 - 1e-9


def test_fee_bound_perp_buy_fits_the_margin_budget() -> None:
    # perp, leverage 1, cash 1000: (1000 x + 5) * 1.006 <= 1000 -> x <= 0.98903..., qty 10 x
    ctx = pctx()
    orders, _ = weights_to_orders(
        {"A": 1.0},
        ctx,
        0.02,
        2.0,
        cash_buffer=BUF,
        margin_leverage=1.0,
        fee_bound=lambda _s, _d, n: 5.0 + 0.0 * n,
    )
    check(orders, [("A", Side.BUY, 9.890)])


def test_fee_bound_is_not_discounted_by_the_price_buffer() -> None:
    # all-in on A at ref 100, cash 1000, buffer 0.006, a fixed charge of 50: the buffer worsens
    # the notional, the 50 is added as it is: n * 1.006 + 50 <= 1000 -> n = 950 / 1.006 =
    # 944.334, qty floors to 9.443. (Discounting the fixed charge too would give n = 944.04,
    # qty 9.440.)
    orders, _ = weights_to_orders(
        {"A": 1.0}, FakeCtx(), 0.02, 2.0, cash_buffer=BUF, fee_bound=lambda _s, _d, _n: 50.0
    )
    check(orders, [("A", Side.BUY, 9.443)])
    # the same call without a bound is the venue arithmetic: 9.930 (the old result)
    venue, _ = weights_to_orders({"A": 1.0}, FakeCtx(), 0.02, 2.0, cash_buffer=BUF)
    check(venue, [("A", Side.BUY, 9.930)])


def test_a_sale_is_credited_at_the_buffered_price_less_the_whole_fixed_charge() -> None:
    from bt.engine.loop import _spot_credit  # pyright: ignore[reportPrivateUsage]

    inst = _inst("A")
    # 2 at 100, buffer 0.006, charge bound 50: 200 * 0.994 - 50 = 148.8 (not (200 - 50) * 0.994)
    got = _spot_credit(inst, 2.0, 100.0, BUF, None, 0.0, lambda _i, _d, _n: 50.0 / 200.0)
    assert got == pytest.approx(148.8, abs=1e-9)
    # without a charge model: 200 * (1 - 0.001) * 0.994, the venue arithmetic
    assert _spot_credit(inst, 2.0, 100.0, BUF, None, 0.0) == pytest.approx(198.6012, abs=1e-9)
