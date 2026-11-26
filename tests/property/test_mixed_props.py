"""Hypothesis accounting invariants for MixedPortfolio (T103)."""

from datetime import UTC, datetime, timedelta

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bt.core.errors import PortfolioError
from bt.core.tax import TaxEvent
from bt.core.types import Fill, FundingEvent, Instrument, InstrumentKind, Side
from bt.portfolio.mixed import MixedPortfolio

TOL = 1e-6
SPOT_CASH = 5000.0
PERP_CASH = 5000.0
T0 = datetime(2024, 1, 1, tzinfo=UTC)
S, P = "BTCUSDT", "BTCUSDT-PERP"

SETTINGS = settings(
    derandomize=True,
    max_examples=300,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

_spot = Instrument(S, S, InstrumentKind.SPOT, "BTC", "USDT", 0.0, 0.001, 0.0, 0.01, 0.001, 0.001)
_perp = Instrument(
    P, S, InstrumentKind.PERP, "BTC", "USDT", 0.0, 0.001, 0.0, 0.01, 0.0002, 0.0005, 20.0, 0.025
)

_price = st.floats(min_value=50.0, max_value=200.0)
_FEE = 0.001
# (kind, symbol, side, qty, price_a, price_b, amount, edge): each kind reads the fields it needs;
# `edge` is the offset from the source book's available cash for edge-case transfers.
_op = st.tuples(
    st.sampled_from(["fill", "fill", "mark", "transfer", "edge", "funding", "tax", "liquidate"]),
    st.sampled_from([S, P]),
    st.sampled_from([Side.BUY, Side.SELL]),
    st.integers(1, 40).map(lambda n: n / 10),
    _price,
    _price,
    st.floats(-10.0, 6000.0),
    st.sampled_from([-2e-6, -1e-6, -1e-7, 0.0, 5e-7, 1e-6, 2e-6]),
)


def _state(p: MixedPortfolio) -> tuple[object, ...]:
    return (p.snapshot(), p.book_cash("spot"), p.book_cash("perp"), dict(p.positions()), p.ts)


@SETTINGS
@given(ops=st.lists(_op, min_size=1, max_size=40))
def test_equity_identities_hold(
    ops: list[tuple[str, str, Side, float, float, float, float, float]],
) -> None:
    p = MixedPortfolio(SPOT_CASH, PERP_CASH, [_spot], [_perp], margin_leverage=2.0)
    p.mark(T0, {S: 100.0, P: 100.0})
    for i, (kind, sym, side, qty, pa, pb, amount, edge) in enumerate(ops, start=1):
        ts = T0 + timedelta(hours=i)
        before = _state(p)
        rejected = False
        try:
            if kind == "fill":
                fee = qty * pa * _FEE
                p.apply_fill(Fill(f"o{i}", sym, ts, side, qty, pa, fee, 0.0, False))
            elif kind == "mark":
                p.mark(ts, {S: pa, P: pb})
            elif kind == "transfer":
                rejected = p.transfer(amount, "perp" if sym == S else "spot", ts).status != "done"
            elif kind == "edge":
                to = "perp" if sym == S else "spot"
                source = "spot" if to == "perp" else "perp"
                rec = p.transfer(p.book_cash(source) + edge, to, ts)
                rejected = rec.status != "done"
            elif kind == "funding":
                p.apply_funding(FundingEvent(P, ts, amount / 1e5), ts)
            elif kind == "liquidate":
                liq = p.liquidation_price(P)
                if liq is not None:
                    p.liquidate(P, ts, liq, "range")
            else:
                p.apply_tax(TaxEvent(ts, sym, "disposal", 1.0, abs(amount) / 1e3))
        except PortfolioError:
            rejected = True
        if rejected:
            assert _state(p) == before  # a rejected operation changes nothing
        s = p.snapshot()
        spot_equity = p.view_for("spot").equity
        perp_equity = p.view_for("perp").equity
        assert abs(p.equity - (spot_equity + perp_equity)) <= TOL
        unrealised = sum(v.unrealized_pnl for v in p.positions().values())
        lhs = p.equity - (SPOT_CASH + PERP_CASH)
        rhs = (
            s.realized_pnl + unrealised - s.fees_paid - s.funding_paid - s.tax_paid + s.tax_payable
        )
        assert abs(lhs - rhs) <= TOL
        assert abs(s.equity - p.equity) <= TOL
