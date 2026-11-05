"""Kill switch default: off keeps buy_hold invested through a 50% drawdown; 0.4 flattens.

Hand numbers: equity 1000, alloc 0.995 -> budget 995; close 100 -> qty 9.95 (step 0.001),
filled at day 2's open (100). Cash 1000 - 995 = 5. Day 3 trades at 50: equity 5 + 9.95 * 50
= 502.5, a drawdown of 1 - 502.5 / 1000 = 0.4975 > 0.40.
"""

from datetime import UTC, datetime, timedelta

import pytest

from bt.core.events import EventLog
from bt.core.types import Bar, Instrument, InstrumentKind
from bt.engine.loop import EngineConfig, EngineResult, run_engine
from bt.execution.broker_sim import BrokerSim
from bt.execution.fees import VenueFees
from bt.execution.slippage import FixedBps
from bt.portfolio.portfolio import Portfolio
from bt.runs.config import EngineSection
from bt.strategy.registry import build_params
from tests.support.examples import BuyHold
from tests.support.memory_feed import MemoryFeed

TOL = 1e-9
T0 = datetime(2024, 1, 1, tzinfo=UTC)
INST = Instrument(
    "AAAUSDT", "AAAUSDT", InstrumentKind.SPOT, "AAA", "USDT", 0.001, 0.001, 5.0, 0.01, 0.0, 0.0
)
PRICES = [100.0, 100.0, 50.0, 50.0, 50.0]


def _run(engine: EngineSection) -> EngineResult:
    bars = [
        Bar("AAAUSDT", T0 + timedelta(days=i), p, p, p, p, 1.0, 1.0) for i, p in enumerate(PRICES)
    ]
    log = EventLog()
    pf = Portfolio(1000.0, [INST])
    broker = BrokerSim([INST], VenueFees(), FixedBps(0), pf.view(), log)
    strat = BuyHold(build_params(BuyHold, {}), [INST])
    kill = engine.max_drawdown_kill
    cfg = EngineConfig(False, None if kill == "off" else kill)
    return run_engine(strat, MemoryFeed([INST], bars), broker, pf, log, cfg)


def test_default_config_has_kill_off_and_stays_invested() -> None:
    assert EngineSection().max_drawdown_kill == "off"
    r = _run(EngineSection())
    assert r.killed_at is None
    (fill,) = r.fills
    assert fill.qty == pytest.approx(9.95, abs=TOL)
    assert fill.price == pytest.approx(100.0, abs=TOL)
    (pos,) = r.final_positions
    assert pos.qty == pytest.approx(9.95, abs=TOL)
    assert r.equity[-1].equity == pytest.approx(5.0 + 9.95 * 50.0, abs=TOL)


def test_explicit_kill_flattens_as_before() -> None:
    r = _run(EngineSection(max_drawdown_kill=0.4))
    assert r.killed_at == T0 + timedelta(days=2)
    assert r.final_positions == ()
    assert r.fills[-1].qty == pytest.approx(9.95, abs=TOL)
    assert r.fills[-1].price == pytest.approx(50.0, abs=TOL)
    assert r.equity[-1].equity == pytest.approx(502.5, abs=TOL)
