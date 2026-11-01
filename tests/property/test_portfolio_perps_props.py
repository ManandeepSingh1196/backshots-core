"""Hypothesis accounting invariants for the perp Portfolio (T043)."""

from datetime import UTC, datetime, timedelta

import pytest
from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st

from bt.core.errors import PortfolioError
from bt.core.types import Fill, FundingEvent, Instrument, InstrumentKind, Side
from bt.portfolio.portfolio import Portfolio

START = 1000.0
T0 = datetime(2024, 1, 1, tzinfo=UTC)
SYMS = ("AAAUSDT", "BBBUSDT")

SETTINGS = settings(
    derandomize=True,
    max_examples=300,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


def _inst(sym: str) -> Instrument:
    return Instrument(
        sym,
        sym,
        InstrumentKind.PERP,
        sym[:3],
        "USDT",
        0.0,
        0.01,
        0.0,
        0.01,
        0.0002,
        0.0005,
        20.0,
        0.025,
    )


_price = st.floats(min_value=1.0, max_value=500.0, allow_nan=False, allow_infinity=False)
_op = st.one_of(
    st.tuples(
        st.just("fill"),
        st.sampled_from(SYMS),
        st.sampled_from([Side.BUY, Side.SELL]),
        st.integers(min_value=1, max_value=800),
        _price,
    ),
    st.tuples(st.just("mark"), st.sampled_from(SYMS), _price, _price, st.just(0)),
    st.tuples(
        st.just("fund"),
        st.sampled_from(SYMS),
        st.floats(min_value=-0.02, max_value=0.02, allow_nan=False),
        st.just(0.0),
        st.just(0),
    ),
    st.tuples(st.just("liq"), st.sampled_from(SYMS), _price, st.just(0.0), st.just(0)),
)


def _run(ops: list[tuple[object, ...]], lev: float) -> Portfolio:
    p = Portfolio(START, [_inst(s) for s in SYMS], margin_leverage=lev)
    t = T0
    for op in ops:
        t += timedelta(minutes=1)
        kind = op[0]
        try:
            if kind == "fill":
                _, sym, side, q, price = op
                assert isinstance(sym, str)
                assert isinstance(side, Side)
                assert isinstance(q, int)
                assert isinstance(price, float)
                qty = q * 0.01
                fee = qty * price * 0.0005
                p.apply_fill(Fill("o", sym, t, side, qty, price, fee, 0.0, False))
                event("trade")
            elif kind == "mark":
                _, _, pa, pb, _ = op
                assert isinstance(pa, float)
                assert isinstance(pb, float)
                p.mark(t, {SYMS[0]: pa, SYMS[1]: pb})
            elif kind == "fund":
                _, sym, rate, _, _ = op
                assert isinstance(sym, str)
                assert isinstance(rate, float)
                if p.apply_funding(FundingEvent(sym, t, rate), t) is not None:
                    event("funding paid")
            else:
                _, sym, _, _, _ = op
                assert isinstance(sym, str)
                liq = p.liquidation_price(sym)
                if liq is not None:
                    p.liquidate(sym, t, liq, "range")  # exact boundary: always liquidates
                    event("liquidation")
        except PortfolioError:
            event("refused")
        _check(p)
    return p


def _check(p: Portfolio) -> None:
    posted = sum(p.position(s).posted_margin for s in SYMS)
    assert posted >= 0
    assert p.available_cash == pytest.approx(p.cash - posted, abs=1e-9)
    if p.ts is None:
        return
    snap = p.snapshot()
    unrealized = sum(p.position(s).unrealized_pnl for s in SYMS)
    lhs = p.equity - START
    rhs = snap.realized_pnl + unrealized - snap.fees_paid - snap.funding_paid
    assert lhs == pytest.approx(rhs, abs=1e-6)


@SETTINGS
@given(ops=st.lists(_op, max_size=40), lev=st.sampled_from([1.0, 2.0]))
def test_perp_identity_and_margin(ops: list[tuple[object, ...]], lev: float) -> None:
    p = _run(ops, lev)
    _check(p)


@SETTINGS
@given(ops=st.lists(_op, max_size=40), lev=st.sampled_from([1.0, 2.0]))
def test_perp_determinism(ops: list[tuple[object, ...]], lev: float) -> None:
    a, b = _run(ops, lev), _run(ops, lev)
    assert a.cash == b.cash
    assert a.equity == b.equity
    assert dict(a.positions()) == dict(b.positions())
