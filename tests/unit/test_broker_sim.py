import math
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta

import pytest

from bt.core.errors import ExecutionError, TimezoneError
from bt.core.events import EventLog, OrderRecord
from bt.core.types import (
    Bar,
    Fill,
    Instrument,
    InstrumentKind,
    Order,
    OrderAck,
    OrderStatus,
    OrderType,
    PositionView,
    Side,
    Step,
)
from bt.execution.broker import BacktestBroker, Broker
from bt.execution.broker_sim import BrokerSim
from bt.execution.fees import VenueFees
from bt.execution.slippage import FixedBps

T0 = datetime(2024, 1, 1, tzinfo=UTC)


def _t(n: int) -> datetime:
    return T0 + timedelta(days=n)


def _inst(symbol: str) -> Instrument:
    return Instrument(
        symbol, symbol, InstrumentKind.SPOT, "X", "USDT", 0.001, 0.001, 5.0, 0.01, 0.001, 0.001
    )


AAA = _inst("AAAUSDT")
BBB = _inst("BBBUSDT")


class FakeView:
    def __init__(self, cash: float = 10_000.0, held: Mapping[str, float] | None = None) -> None:
        self.cash_ = cash
        self.held = {"AAAUSDT": 10.0} if held is None else dict(held)

    @property
    def ts(self) -> datetime | None:
        return None

    @property
    def cash(self) -> float:
        return self.cash_

    @property
    def available_cash(self) -> float:
        return self.cash_

    @property
    def equity(self) -> float:
        return self.cash_

    @property
    def margin_leverage(self) -> float:
        return 1.0

    def position(self, symbol: str) -> PositionView:
        return PositionView(symbol, self.held.get(symbol, 0.0), 0.0, 0.0, 0.0)

    def positions(self) -> Mapping[str, PositionView]:
        return {s: self.position(s) for s in sorted(self.held)}


class BadSlip:
    def __init__(self, value: float) -> None:
        self.value = value

    def slippage_frac(self, inst: Instrument, side: Side, qty: float, bar: Bar) -> float:
        return self.value


def bar(sym: str, n: int, o: float = 100, h: float = 105, low: float = 95, c: float = 102) -> Bar:
    return Bar(sym, _t(n), o, h, low, c, 10.0, 1000.0)


def step(n: int, *syms: str) -> Step:
    return Step(_t(n), {s: bar(s, n) for s in syms}, [])


def mk(
    cash: float = 10_000.0, held: Mapping[str, float] | None = None, ttl: int = 3, slip: float = 10
) -> tuple[BrokerSim, EventLog]:
    log = EventLog()
    b = BrokerSim([AAA, BBB], VenueFees(), FixedBps(slip), FakeView(cash, held), log, ttl)
    b.process(Step(T0, {}, []))
    return b, log


def order(
    oid: str,
    side: Side = Side.BUY,
    qty: float = 1.0,
    typ: OrderType = OrderType.MARKET,
    limit: float | None = None,
    stop: float | None = None,
    sym: str = "AAAUSDT",
) -> Order:
    return Order(oid, sym, side, qty, typ, limit, stop)


def fill_one(o: Order) -> list[Fill]:
    b, _ = mk()
    b.submit([o])
    return b.process(step(1, "AAAUSDT"))


def lim(side: Side, p: float) -> Order:
    return order("o", side, typ=OrderType.LIMIT, limit=p)


def stp(side: Side, p: float) -> Order:
    return order("o", side, typ=OrderType.STOP, stop=p)


def test_market_fills() -> None:
    (f,) = fill_one(order("o", Side.BUY))
    assert f.price == pytest.approx(100.1, abs=1e-9)
    assert f.fee == pytest.approx(0.1001, abs=1e-9)
    assert f.slippage_cost == pytest.approx(0.1, abs=1e-9)
    assert not f.is_maker
    assert f.ts == _t(1)
    (g,) = fill_one(order("o", Side.SELL))
    assert g.price == pytest.approx(99.9, abs=1e-9)
    assert g.fee == pytest.approx(0.0999, abs=1e-9)
    assert g.slippage_cost == pytest.approx(0.1, abs=1e-9)


def test_limit_buy() -> None:
    assert fill_one(lim(Side.BUY, 95.00)) == []
    (f,) = fill_one(lim(Side.BUY, 95.01))
    assert f.price == pytest.approx(95.01, abs=1e-9)
    assert f.is_maker
    assert f.fee == pytest.approx(0.09501, abs=1e-9)
    assert f.slippage_cost == pytest.approx(0.0, abs=1e-9)
    (g,) = fill_one(lim(Side.BUY, 101))
    assert g.price == pytest.approx(100.0, abs=1e-9)


def test_limit_sell() -> None:
    assert fill_one(lim(Side.SELL, 105.00)) == []
    (f,) = fill_one(lim(Side.SELL, 104.99))
    assert f.price == pytest.approx(104.99, abs=1e-9)
    assert f.is_maker
    (g,) = fill_one(lim(Side.SELL, 99))
    assert g.price == pytest.approx(100.0, abs=1e-9)


def test_stop_buy() -> None:
    (f,) = fill_one(stp(Side.BUY, 105))
    assert f.price == pytest.approx(105.105, abs=1e-9)
    assert f.fee == pytest.approx(0.105105, abs=1e-9)
    assert f.slippage_cost == pytest.approx(0.105, abs=1e-9)
    assert not f.is_maker
    assert fill_one(stp(Side.BUY, 105.01)) == []
    (g,) = fill_one(stp(Side.BUY, 98))
    assert g.price == pytest.approx(100.1, abs=1e-9)


def test_stop_sell() -> None:
    (f,) = fill_one(stp(Side.SELL, 95))
    assert f.price == pytest.approx(94.905, abs=1e-9)
    assert f.slippage_cost == pytest.approx(0.095, abs=1e-9)
    assert fill_one(stp(Side.SELL, 94.99)) == []
    (g,) = fill_one(stp(Side.SELL, 103))
    assert g.price == pytest.approx(99.9, abs=1e-9)


def _statuses(log: EventLog) -> list[tuple[str, datetime, OrderStatus, str]]:
    return [(r.order.id, r.ts, r.status, r.reason) for r in log.orders()]


def test_ttl_missing_bars() -> None:
    b, log = mk()
    b.submit([order("o")])
    for n in (1, 2, 3):
        assert b.process(step(n, "BBBUSDT")) == []
    assert _statuses(log)[-1] == ("o", _t(3), OrderStatus.CANCELED, "ttl_expired")
    assert b.open_orders() == []
    assert b.process(step(4, "AAAUSDT")) == []


def test_ttl_fill_at_last_chance() -> None:
    b, _ = mk()
    b.submit([order("o")])
    b.process(step(1, "BBBUSDT"))
    b.process(step(2, "BBBUSDT"))
    (f,) = b.process(step(3, "AAAUSDT"))
    assert f.price == pytest.approx(100.1, abs=1e-9)
    assert f.ts == _t(3)


def test_ttl_untriggered_limit() -> None:
    b, log = mk(ttl=1)
    b.submit([order("o", typ=OrderType.LIMIT, limit=50)])
    assert b.process(step(1, "AAAUSDT")) == []
    assert _statuses(log)[-1] == ("o", _t(1), OrderStatus.CANCELED, "ttl_expired")


def test_cash_at_fill() -> None:
    b, log = mk(cash=100.0)
    b.submit([order("o")])
    assert b.process(step(1, "AAAUSDT")) == []
    assert _statuses(log)[-1] == ("o", _t(1), OrderStatus.REJECTED, "insufficient_cash_at_fill")
    assert b.open_orders() == []


def test_sell_funds_buy() -> None:
    b, _ = mk(cash=100.0, held={"AAAUSDT": 1.0})
    b.submit([order("buy", Side.BUY), order("sell", Side.SELL)])
    fills = b.process(step(1, "AAAUSDT"))
    assert [f.order_id for f in fills] == ["sell", "buy"]


def test_holdings_at_fill() -> None:
    b, log = mk(held={"AAAUSDT": 1.0})
    b.submit([order("a", Side.SELL, 0.6), order("b", Side.SELL, 0.6)])
    fills = b.process(step(1, "AAAUSDT"))
    assert [f.order_id for f in fills] == ["a"]
    assert _statuses(log)[-1] == ("b", _t(1), OrderStatus.REJECTED, "insufficient_holdings_at_fill")


def test_submit_rules() -> None:
    log = EventLog()
    fresh = BrokerSim([AAA], VenueFees(), FixedBps(10), FakeView(), log)
    with pytest.raises(ExecutionError):
        fresh.submit([order("o")])
    b, _ = mk()
    acks = b.submit([order("x", sym="ZZZUSDT"), order("o"), order("o")])
    assert acks == [
        OrderAck("x", OrderStatus.REJECTED, "unknown_symbol"),
        OrderAck("o", OrderStatus.NEW),
        OrderAck("o", OrderStatus.REJECTED, "duplicate_id"),
    ]
    b.process(step(1, "AAAUSDT"))
    assert b.submit([order("o")]) == [OrderAck("o", OrderStatus.REJECTED, "duplicate_id")]
    assert b.submit([order("x")]) == [OrderAck("x", OrderStatus.REJECTED, "duplicate_id")]


def test_process_monotonic() -> None:
    b, _ = mk()
    with pytest.raises(ExecutionError):
        b.process(Step(T0, {}, []))
    b.process(step(2))
    with pytest.raises(ExecutionError):
        b.process(step(1))


def test_cancel() -> None:
    b, log = mk()
    b.submit([order("a"), order("b")])
    assert b.cancel("a") == OrderAck("a", OrderStatus.CANCELED, "user")
    assert [o.id for o in b.open_orders()] == ["b"]
    with pytest.raises(ExecutionError):
        b.cancel("nope")
    b.submit([order("c")])
    acks = b.cancel_all("end_of_data")
    assert acks == [
        OrderAck("b", OrderStatus.CANCELED, "end_of_data"),
        OrderAck("c", OrderStatus.CANCELED, "end_of_data"),
    ]
    assert _statuses(log)[-2:] == [
        ("b", T0, OrderStatus.CANCELED, "end_of_data"),
        ("c", T0, OrderStatus.CANCELED, "end_of_data"),
    ]
    assert b.cancel_all("end_of_data") == []


def test_settle_at_close() -> None:
    b, log = mk()
    b.process(step(1, "AAAUSDT"))
    (f,) = b.settle_at_close(_t(1), [order("s", Side.SELL)])
    assert f.price == pytest.approx(101.898, abs=1e-9)
    assert f.fee == pytest.approx(0.101898, abs=1e-9)
    assert f.slippage_cost == pytest.approx(0.102, abs=1e-9)
    assert f.ts == _t(1)
    assert [(r.status) for r in log.orders()] == [OrderStatus.NEW, OrderStatus.FILLED]
    assert b.open_orders() == []
    with pytest.raises(ExecutionError):
        b.settle_at_close(_t(1), [lim(Side.SELL, 100)])
    with pytest.raises(ExecutionError):
        b.settle_at_close(_t(2), [order("t", Side.SELL)])
    with pytest.raises(ExecutionError):
        b.settle_at_close(_t(1), [order("u", Side.SELL, sym="BBBUSDT")])
    with pytest.raises(ExecutionError):
        b.settle_at_close(_t(1), [order("s", Side.SELL)])


def test_settle_at_close_sells_across_symbols_fill_in_input_order() -> None:
    b, _ = mk(held={"AAAUSDT": 10.0, "BBBUSDT": 10.0})
    b.process(step(1, "AAAUSDT", "BBBUSDT"))
    fills = b.settle_at_close(
        _t(1), [order("sb", Side.SELL, sym="BBBUSDT"), order("sa", Side.SELL, sym="AAAUSDT")]
    )
    assert [f.order_id for f in fills] == ["sb", "sa"]


def test_settle_at_close_processes_sells_before_buys_regardless_of_input_order() -> None:
    # Cash 50 cannot fund a buy at ~102.1 unless the sell proceeds (~101.9) are applied first.
    b, log = mk(cash=50.0, held={"AAAUSDT": 10.0})
    b.process(step(1, "AAAUSDT", "BBBUSDT"))
    fills = b.settle_at_close(
        _t(1), [order("buy", Side.BUY, sym="BBBUSDT"), order("sell", Side.SELL, sym="AAAUSDT")]
    )
    assert [f.order_id for f in fills] == ["sell", "buy"]
    assert [(r.order.id, r.status) for r in log.orders()][:2] == [
        ("buy", OrderStatus.NEW),
        ("sell", OrderStatus.NEW),
    ]  # NEW records keep input order; only settlement is sells-first


@pytest.mark.parametrize("bad", [1.0, -0.1, float("nan")])
def test_bad_slippage(bad: float) -> None:
    b = BrokerSim([AAA], VenueFees(), BadSlip(bad), FakeView(), EventLog())
    b.process(Step(T0, {}, []))
    b.submit([order("o")])
    with pytest.raises(ExecutionError):
        b.process(step(1, "AAAUSDT"))


def test_log_sequence() -> None:
    b, log = mk()
    b.submit([order("A"), order("B", typ=OrderType.LIMIT, limit=50)])
    b.process(step(1, "AAAUSDT"))
    b.process(step(2, "AAAUSDT"))
    b.process(step(3, "AAAUSDT"))
    got: list[OrderRecord] = list(log.orders())
    assert [(r.order.id, r.ts, r.status, r.reason) for r in got] == [
        ("A", T0, OrderStatus.NEW, ""),
        ("B", T0, OrderStatus.NEW, ""),
        ("A", _t(1), OrderStatus.FILLED, ""),
        ("B", _t(3), OrderStatus.CANCELED, "ttl_expired"),
    ]
    assert log.fills() == ()


def test_constructor_errors() -> None:
    args = (VenueFees(), FixedBps(10), FakeView(), EventLog())
    with pytest.raises(ExecutionError):
        BrokerSim([], *args)
    with pytest.raises(ExecutionError):
        BrokerSim([AAA, AAA], *args)
    with pytest.raises(ExecutionError):
        BrokerSim([AAA], *args, ttl_bars=0)


def test_protocol_conformance() -> None:
    b: BacktestBroker = BrokerSim([AAA], VenueFees(), FixedBps(10), FakeView(), EventLog())
    b2: Broker = BrokerSim([AAA], VenueFees(), FixedBps(10), FakeView(), EventLog())
    assert b is not None
    assert b2 is not None


# -- perps ----------------------------------------------------------------------------


def _perp(symbol: str, taker: float = 0.0, maker: float = 0.0) -> Instrument:
    return Instrument(
        symbol, symbol, InstrumentKind.PERP, "X", "USDT", 0.001, 0.001, 5.0, 0.01, maker, taker, 2.0
    )


PA = _perp("PAUSDT")
PB = _perp("PBUSDT")
PF = _perp("PFUSDT", taker=0.0005, maker=0.0002)


class PerpView:
    """Fixed perp portfolio: positions are (qty, avg_entry, posted_margin)."""

    def __init__(self, avail: float, pos: Mapping[str, tuple[float, float, float]]) -> None:
        self.avail = avail
        self.pos = dict(pos)

    @property
    def ts(self) -> datetime | None:
        return None

    @property
    def cash(self) -> float:
        return self.avail

    @property
    def available_cash(self) -> float:
        return self.avail

    @property
    def equity(self) -> float:
        return self.avail

    @property
    def margin_leverage(self) -> float:
        return 2.0

    def position(self, symbol: str) -> PositionView:
        q, avg, posted = self.pos.get(symbol, (0.0, 0.0, 0.0))
        return PositionView(symbol, q, avg, 0.0, 0.0, posted)

    def positions(self) -> Mapping[str, PositionView]:
        return {s: self.position(s) for s in sorted(self.pos)}


def mkp(
    avail: float, pos: Mapping[str, tuple[float, float, float]], slip: float = 0.0, ttl: int = 3
) -> tuple[BrokerSim, EventLog]:
    log = EventLog()
    b = BrokerSim([PA, PB, PF], VenueFees(), FixedBps(slip), PerpView(avail, pos), log, ttl)
    b.process(Step(T0, {}, []))
    return b, log


def pord(oid: str, sym: str, side: Side, qty: float, *, reduce_only: bool = False) -> Order:
    return Order(oid, sym, side, qty, reduce_only=reduce_only)


def pstep(n: int, **opens: float) -> Step:
    """Bars with the given open per symbol; high/low/close bracket it."""
    bars = {
        s: Bar(s, _t(n), o, o * 1.05, o * 0.95, o * 1.02, 10.0, 1000.0) for s, o in opens.items()
    }
    return Step(_t(n), bars, [])


def _rejects(log: EventLog) -> dict[str, str]:
    return {r.order.id: r.reason for r in log.orders() if r.status == OrderStatus.REJECTED}


def test_perp_closing_orders_walk_first() -> None:
    b, log = mkp(10.0, {"PAUSDT": (-2.0, 50.0, 50.0)})
    b.submit([pord("openB", "PBUSDT", Side.SELL, 1.0), pord("closeA", "PAUSDT", Side.BUY, 2.0)])
    fills = b.process(pstep(1, PAUSDT=50.0, PBUSDT=100.0))
    assert [f.order_id for f in fills] == ["closeA", "openB"]
    assert _rejects(log) == {}


def test_perp_closing_frees_too_little() -> None:
    b, log = mkp(10.0, {"PAUSDT": (-2.0, 50.0, 50.0)})
    b.submit([pord("openB", "PBUSDT", Side.SELL, 1.4), pord("closeA", "PAUSDT", Side.BUY, 2.0)])
    fills = b.process(pstep(1, PAUSDT=50.0, PBUSDT=100.0))
    assert [f.order_id for f in fills] == ["closeA"]
    assert _rejects(log) == {"openB": "insufficient_margin_at_fill"}


def test_perp_gap_makes_open_unaffordable() -> None:
    b, log = mkp(500.1, {})
    b.submit([pord("long", "PAUSDT", Side.BUY, 10.0)])
    assert b.process(pstep(1, PAUSDT=101.0)) == []
    assert _rejects(log) == {"long": "insufficient_margin_at_fill"}
    b2, _ = mkp(500.1, {})
    b2.submit([pord("long", "PAUSDT", Side.BUY, 10.0)])
    assert len(b2.process(pstep(1, PAUSDT=100.0))) == 1


@pytest.mark.parametrize(("open_a", "fills_b"), [(90.0, False), (95.0, True)])
def test_perp_loss_on_close_frees_less(open_a: float, fills_b: bool) -> None:
    b, log = mkp(0.0, {"PAUSDT": (2.0, 100.0, 100.0)})
    b.submit([pord("openB", "PBUSDT", Side.BUY, 1.7), pord("closeA", "PAUSDT", Side.SELL, 2.0)])
    fills = b.process(pstep(1, PAUSDT=open_a, PBUSDT=100.0))
    ids = [f.order_id for f in fills]
    assert ids == (["closeA", "openB"] if fills_b else ["closeA"])
    if not fills_b:
        assert _rejects(log) == {"openB": "insufficient_margin_at_fill"}


def test_perp_short_open_fee_and_slippage() -> None:
    b, _ = mkp(1000.0, {}, slip=10)
    b.submit([pord("s", "PFUSDT", Side.SELL, 1.0)])
    (f,) = b.process(pstep(1, PFUSDT=100.0))
    assert f.price == pytest.approx(99.9, abs=1e-9)
    assert f.fee == pytest.approx(0.04995, abs=1e-9)
    assert f.slippage_cost == pytest.approx(0.1, abs=1e-9)
    assert not f.is_maker


def test_perp_settle_at_close_short() -> None:
    b, _ = mkp(0.0, {"PAUSDT": (-1.0, 100.0, 50.0)}, slip=10)
    b.process(pstep(1, PAUSDT=100.0))
    (f,) = b.settle_at_close(_t(1), [pord("c", "PAUSDT", Side.BUY, 1.0, reduce_only=True)])
    assert f.price == pytest.approx(102.0 * 1.001, abs=1e-9)


def test_perp_reduce_only_that_would_open_rejected_at_fill() -> None:
    b, log = mkp(1000.0, {"PAUSDT": (-1.0, 100.0, 50.0)})
    b.submit([pord("r", "PAUSDT", Side.BUY, 2.0, reduce_only=True)])
    assert b.process(pstep(1, PAUSDT=100.0)) == []
    assert _rejects(log) == {"r": "reduce_only_increases"}


def test_perp_missing_bar_waits_and_expires() -> None:
    b, log = mkp(1000.0, {})
    b.submit([pord("o", "PAUSDT", Side.BUY, 1.0)])
    for n in (1, 2, 3):
        assert b.process(pstep(n, PBUSDT=100.0)) == []
    assert _statuses(log)[-1] == ("o", _t(3), OrderStatus.CANCELED, "ttl_expired")


def test_cancel_symbol() -> None:
    b, log = mkp(1000.0, {})
    b.submit(
        [
            pord("a1", "PAUSDT", Side.BUY, 1.0),
            pord("b1", "PBUSDT", Side.BUY, 1.0),
            pord("a2", "PAUSDT", Side.SELL, 1.0),
        ]
    )
    b.process(pstep(1))
    acks = b.cancel_symbol("PAUSDT", _t(2), "liquidation")
    assert acks == [
        OrderAck("a1", OrderStatus.CANCELED, "liquidation"),
        OrderAck("a2", OrderStatus.CANCELED, "liquidation"),
    ]
    assert [o.id for o in b.open_orders()] == ["b1"]
    canceled = [(r.order.id, r.ts, r.reason) for r in log.orders() if r.status.value == "canceled"]
    assert canceled == [("a1", _t(2), "liquidation"), ("a2", _t(2), "liquidation")]
    assert b.cancel_symbol("PAUSDT", _t(2), "liquidation") == []
    (f,) = b.process(pstep(2, PBUSDT=100.0))
    assert f.order_id == "b1"


def test_cancel_symbol_errors() -> None:
    b, _ = mkp(1000.0, {})
    b.process(pstep(1))
    with pytest.raises(ExecutionError):
        b.cancel_symbol("NOPE", _t(2), "liquidation")
    with pytest.raises(ExecutionError):
        b.cancel_symbol("PAUSDT", _t(0), "liquidation")
    with pytest.raises(TimezoneError):
        b.cancel_symbol("PAUSDT", datetime(2024, 1, 3), "liquidation")  # noqa: DTZ001


def test_spot_oversell_tolerance_at_fill() -> None:
    held = 1e6
    qty = math.nextafter(math.nextafter(held, math.inf), math.inf)
    b, _ = mk(held={"AAAUSDT": held})
    b.submit([order("o", Side.SELL, qty)])
    assert len(b.process(step(1, "AAAUSDT"))) == 1
    b2, log = mk(held={"AAAUSDT": 1.0})
    b2.submit([order("o", Side.SELL, 1.001)])
    assert b2.process(step(1, "AAAUSDT")) == []
    assert log.orders()[-1].reason == "insufficient_holdings_at_fill"
