from datetime import UTC, datetime, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bt.core.errors import ExecutionError
from bt.core.events import EventLog
from bt.core.types import Bar, Instrument, InstrumentKind, Order, Side, Step
from bt.execution.broker_sim import BrokerSim
from bt.execution.fees import VenueFees
from bt.execution.slippage import FixedBps, SqrtImpact
from bt.portfolio.portfolio import Portfolio

INST = Instrument(
    "AAAUSDT", "AAAUSDT", InstrumentKind.SPOT, "AAA", "USDT", 0.001, 0.001, 5.0, 0.01, 0.001, 0.001
)
T0 = datetime(2024, 1, 1, tzinfo=UTC)
BAR = Bar("AAAUSDT", datetime(2024, 1, 1, tzinfo=UTC), 100.0, 101.0, 99.0, 100.0, 10.0, 1000.0)


def test_fixed_bps() -> None:
    assert FixedBps(5).slippage_frac(INST, Side.BUY, 1.0, BAR) == pytest.approx(0.0005, abs=1e-15)
    assert FixedBps().slippage_frac(INST, Side.SELL, 99.0, BAR) == pytest.approx(0.0005, abs=1e-15)
    assert FixedBps(0).slippage_frac(INST, Side.BUY, 1.0, BAR) == 0.0


@pytest.mark.parametrize("bps", [-1.0, 10_000.0, float("nan"), float("inf")])
def test_fixed_bps_invalid(bps: float) -> None:
    with pytest.raises(ExecutionError):
        FixedBps(bps)


def _bar(volume: float) -> Bar:
    return Bar("AAAUSDT", datetime(2024, 1, 1, tzinfo=UTC), 100.0, 101.0, 99.0, 100.0, volume, 1.0)


def _sq(m: SqrtImpact, qty: float, volume: float, side: Side = Side.BUY) -> float:
    return m.slippage_frac(INST, side, qty, _bar(volume))


def test_sqrt_basic() -> None:
    assert _sq(SqrtImpact(2.0, 0.1), 1, 10_000) == pytest.approx(0.0012, abs=1e-12)
    assert _sq(SqrtImpact(), 0.5, 2_000) == pytest.approx(0.00208113883, abs=1e-12)


def test_sqrt_capped_and_boundary() -> None:
    assert _sq(SqrtImpact(), 4_000, 10_000) == 0.05
    assert _sq(SqrtImpact(0.0, 0.1, max_frac=0.01), 1, 100) == pytest.approx(0.01, abs=1e-12)


def test_sqrt_zero_volume_and_qty() -> None:
    assert _sq(SqrtImpact(), 1, 0) == 0.05
    assert _sq(SqrtImpact(), 0, 100) == pytest.approx(0.0005, abs=1e-12)


def test_sqrt_side_symmetric() -> None:
    m = SqrtImpact()
    assert _sq(m, 3, 500, Side.BUY) == _sq(m, 3, 500, Side.SELL)


@pytest.mark.parametrize("qty", [-1.0, float("nan"), float("inf")])
def test_sqrt_bad_qty(qty: float) -> None:
    with pytest.raises(ExecutionError):
        _sq(SqrtImpact(), qty, 100)


@given(
    q1=st.floats(0, 1e6),
    q2=st.floats(0, 1e6),
    v1=st.floats(1e-6, 1e9),
    v2=st.floats(1e-6, 1e9),
)
def test_sqrt_monotone(q1: float, q2: float, v1: float, v2: float) -> None:
    m = SqrtImpact()
    lo_q, hi_q = sorted((q1, q2))
    lo_v, hi_v = sorted((v1, v2))
    assert _sq(m, lo_q, lo_v) <= _sq(m, hi_q, lo_v)
    assert _sq(m, hi_q, hi_v) <= _sq(m, hi_q, lo_v)
    assert 0.0 <= _sq(m, hi_q, lo_v) < 1.0


@given(q=st.floats(0, 1e6), v=st.floats(1e-6, 1e9))
def test_sqrt_not_below_fixed(q: float, v: float) -> None:
    got = _sq(SqrtImpact(), q, v)
    assert got >= FixedBps(5.0).slippage_frac(INST, Side.BUY, q, _bar(v)) - 1e-15


def test_sqrt_in_broker_sim() -> None:
    log = EventLog()
    view = Portfolio(10_000.0, [INST])
    b = BrokerSim([INST], VenueFees(), SqrtImpact(5.0, 0.1), view, log)
    b.process(Step(T0, {}, []))
    b.submit([Order("o", "AAAUSDT", Side.BUY, 1.0)])
    t1 = T0 + timedelta(days=1)
    bar = Bar("AAAUSDT", t1, 100.0, 105.0, 95.0, 102.0, 10_000.0, 1.0)
    (f,) = b.process(Step(t1, {"AAAUSDT": bar}, []))
    assert f.price == pytest.approx(100.15, abs=1e-9)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"half_spread_bps": -1.0},
        {"half_spread_bps": 10_000.0},
        {"half_spread_bps": float("nan")},
        {"impact_k": -0.1},
        {"impact_k": float("inf")},
        {"max_frac": 0.0},
        {"max_frac": 1.0},
        {"half_spread_bps": True},
        {"impact_k": True},
        {"max_frac": True},
    ],
)
def test_sqrt_invalid(kwargs: dict[str, float]) -> None:
    with pytest.raises(ExecutionError):
        SqrtImpact(**kwargs)
