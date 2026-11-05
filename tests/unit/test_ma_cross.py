"""ma_cross: hand-computed run (see T032) and Params validation."""

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from bt.core.errors import StrategyError
from bt.core.events import EventLog
from bt.core.types import Bar, Instrument, InstrumentKind, OrderStatus, Side
from bt.engine.loop import EngineConfig, EngineResult, run_engine
from bt.execution.broker_sim import BrokerSim
from bt.execution.fees import VenueFees
from bt.execution.slippage import FixedBps
from bt.portfolio.portfolio import Portfolio
from bt.strategy.registry import build_params, get_strategy
from tests.support.examples import MACross, MACrossParams
from tests.support.memory_feed import MemoryFeed

TOL = 1e-9
T0 = datetime(2024, 1, 1, tzinfo=UTC)
INST = Instrument(
    "AAAUSDT", "AAAUSDT", InstrumentKind.SPOT, "AAA", "USDT", 0.001, 0.001, 5.0, 0.01, 0.001, 0.001
)
CLOSES = [10, 10, 10, 12, 14, 13, 11, 9, 10, 13]


def d(i: int) -> datetime:
    return T0 + timedelta(days=i - 1)


def bars() -> list[Bar]:
    out: list[Bar] = []
    prev = 10.0
    for i, c in enumerate(CLOSES, start=1):
        out.append(Bar("AAAUSDT", d(i), prev, max(prev, c), min(prev, c), float(c), 1.0, 1.0))
        prev = float(c)
    return out


def run(fast: int = 2, slow: int = 3):
    log = EventLog()
    pf = Portfolio(1000.0, [INST])
    broker = BrokerSim([INST], VenueFees(), FixedBps(10), pf.view(), log)
    strat = MACross(build_params(MACross, {"fast": fast, "slow": slow}), [INST])
    res = run_engine(strat, MemoryFeed([INST], bars()), broker, pf, log, EngineConfig())
    return res


def test_hand_run() -> None:
    res = run()
    assert [s.equity for s in res.equity] == pytest.approx(
        [
            1000.0,
            1000.0,
            1000.0,
            1000.0,
            1163.677014004,
            1080.844014004,
            915.178014004,
            913.356599167,
            913.356599167,
            913.356599167,
        ],
        abs=TOL,
    )
    buy_fill, sell_fill = res.fills[0], res.fills[1]
    assert (buy_fill.ts, buy_fill.side) == (d(5), Side.BUY)
    assert buy_fill.qty == pytest.approx(82.833, abs=TOL)
    assert buy_fill.price == pytest.approx(12.012, abs=TOL)
    assert (sell_fill.ts, sell_fill.side) == (d(8), Side.SELL)
    assert sell_fill.qty == pytest.approx(82.833, abs=TOL)
    assert sell_fill.price == pytest.approx(10.989, abs=TOL)
    assert len(res.fills) == 2
    last = [r for r in res.orders if r.order.id == "ma-AAAUSDT-202401100000"]
    assert [(r.ts, r.status, r.reason) for r in last] == [
        (d(10), OrderStatus.NEW, ""),
        (d(10), OrderStatus.CANCELED, "end_of_data"),
    ]


def test_first_decision_at_warmup() -> None:
    res = run()
    ids = [r.order.id for r in res.orders if r.status == OrderStatus.NEW]
    assert ids == [
        "ma-AAAUSDT-202401040000",
        "ma-AAAUSDT-202401070000",
        "ma-AAAUSDT-202401100000",
    ]
    assert MACross(MACrossParams(fast=2, slow=3), [INST]).warmup_bars() == 3


@pytest.mark.parametrize("slow", [100, 7])
def test_warmup_bars(slow: int) -> None:
    s = MACross(build_params(MACross, {"fast": 2, "slow": slow}), [INST])
    assert s.warmup_bars() == slow


@pytest.mark.parametrize(
    "bad",
    [
        {"fast": 5, "slow": 5},
        {"fast": 10, "slow": 5},
        {"fast": 0},
        {"fast": True},
        {"fast": 1.5},
        {"alloc": 0},
        {"alloc": True},
        {"slow": True},
        {"bogus": 1},
    ],
)
def test_bad_params(bad: dict[str, object]) -> None:
    with pytest.raises(StrategyError):
        build_params(MACross, bad)


def test_params_defaults_and_frozen() -> None:
    p = build_params(MACross, {})
    assert isinstance(p, MACrossParams)
    assert (p.fast, p.slow, p.alloc) == (20, 100, 0.995)
    with pytest.raises(ValidationError):
        p.fast = 3  # pyright: ignore[reportAttributeAccessIssue]


def test_registry() -> None:
    assert get_strategy("ma_cross") is MACross


INST_B = Instrument(
    "BBBUSDT", "BBBUSDT", InstrumentKind.SPOT, "BBB", "USDT", 0.001, 0.001, 5.0, 0.01, 0.001, 0.001
)
A_CLOSES = [10, 10, 10, 12, 14, 16, 18, 20, 22, 24]
B_CLOSES = [10, 10, 10, 10, 10, 10, 12, 14, 16, 18]


def two_symbol_bars() -> list[Bar]:
    out: list[Bar] = []
    for sym, closes in (("AAAUSDT", A_CLOSES), ("BBBUSDT", B_CLOSES)):
        prev = 10.0
        for i, c in enumerate(closes, start=1):
            out.append(Bar(sym, d(i), prev, max(prev, c), min(prev, c), float(c), 1.0, 1.0))
            prev = float(c)
    return out


def run_two(
    alloc: float | None = None, bps: float = 10.0, gap: float = 0.0055 - 0.001
) -> EngineResult:
    log = EventLog()
    pf = Portfolio(1000.0, [INST, INST_B])
    broker = BrokerSim([INST, INST_B], VenueFees(), FixedBps(bps), pf.view(), log)
    raw: dict[str, object] = {"fast": 2, "slow": 3}
    if alloc is not None:
        raw["alloc"] = alloc
    strat = MACross(build_params(MACross, raw), [INST, INST_B])
    feed = MemoryFeed([INST, INST_B], two_symbol_bars())
    cfg = EngineConfig(buy_buffer=bps / 10_000 + gap)
    return run_engine(strat, feed, broker, pf, log, cfg)


def test_two_symbols_both_long_no_insufficient_cash() -> None:
    res = run_two(alloc=0.99)  # room for the 0.0055 buy buffer plus the 0.001 fee
    assert [r for r in res.orders if r.status == OrderStatus.REJECTED] == []
    buys = [f for f in res.fills if f.side == Side.BUY]
    assert {f.symbol for f in buys} == {"AAAUSDT", "BBBUSDT"}
    # First buy, decided at bar 4 (A: mean(10,12)=11 > mean(10,10,12)=10.67): equity 1000,
    # budget 1000 * 0.99 / 2 = 495, qty = floor(495 / (12 * 1.001) / 0.001) * 0.001 = 41.208.
    first = buys[0]
    assert (first.symbol, first.ts) == ("AAAUSDT", d(5))
    assert first.qty == pytest.approx(41.208, abs=TOL)
    # B is bought later, when A's gain made equity > cash: capped by the cash left, not equity.
    b_buy = next(f for f in buys if f.symbol == "BBBUSDT")
    assert b_buy.qty * 10.0 * 1.001 < 1000.0


def test_high_slippage_with_room_in_alloc_has_no_rejections() -> None:
    # 50 bps slippage + 0.02 gap: buy_buffer 0.025; alloc leaves room for it plus the 0.001 fee.
    res = run_two(alloc=1.0 - (0.025 + 0.001), bps=50.0, gap=0.02)
    assert [r for r in res.orders if r.status == OrderStatus.REJECTED] == []
    assert {f.symbol for f in res.fills if f.side == Side.BUY} == {"AAAUSDT", "BBBUSDT"}


def test_high_slippage_default_alloc_records_rejections_without_error() -> None:
    res = run_two(bps=50.0, gap=0.02)
    for r in res.orders:
        if r.status == OrderStatus.REJECTED:
            assert r.reason in {"insufficient_cash", "insufficient_cash_at_fill"}
