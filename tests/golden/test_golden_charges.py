"""Golden charges run: every expected number is hand-computed (ticket T116).

Calendar zone Asia/Kolkata (UTC+5:30). Steps (UTC) and their trading days:
  S1 2025-06-02 04:00 D1   S2 07:00 D1   S3 10:00 D1
  S4 2025-06-02 20:00 D2 (01:30 on 06-03 in Kolkata)   S5 2025-06-03 04:00 D2   S6 10:00 D2
Orders: O1 buys 200 at S2 @100; O2 sells 120 at S3 @110; O3 sells the rest (80), submitted at S3
and open over the D1/D2 boundary, filled 50 @105 at S4 and 30 @108 at S5.
Rows: brokerage 0.005 max 20 (delivery), brokerage 0.0003 max 20 (intraday), flat 5 per order,
13.5 per security sold per day, sales tax 18% on brokerage. No slippage, no venue fees.

Fill stage (brokerage + 18% tax):
  O1 100 + 18          = 118        O2 66 + 11.88        = 77.88
  O3a 26.25 + 4.725    = 30.975     O3b 16.2 + 2.916     = 19.116
Order stage: 5 each at S2 (O1), S3 (O2), S5 (O3).
Day end of D1 (posted at S4): 13.5 for AAA sold; clamp O1 20-100 = -80 (tax -14.4), O2 20-66 = -46
  (tax -8.28); intraday q = min(200, 120) = 120: buy share 120/200 = 0.6 of O1 recharged at
  0.0003*20000 = 6 instead of 20: 0.6*(6-20) = -8.4 (tax -1.512); sell share 1 of O2:
  3.96 - 20 = -16.04 (tax -2.8872).
Day end of D2 (run end): 13.5; O3 notional 5250+3240 = 8490, 42.45 -> 20: -22.45 (tax -4.041).

Cash: 100000 | S2 100000-20000-118-5 = 79877 | S3 +13200-77.88-5 = 92994.12 |
S4 +164.0192 (D1 day lines: 13.5-126-22.68-24.44-4.3992 = -164.0192) +5250-30.975 = 98377.1642 |
S5 +3240-19.116-5 = 101593.0482 | end -(-12.991) (13.5-22.45-4.041) = 101606.0392.
Fees: 245.971 fills + 15 orders - 164.0192 - 12.991 = 83.9608; check by name: brokerage
(15.56 D1 + 20 D2) = 35.56, tax 0.18*35.56 = 6.4008, flat 15, per security 27 -> 83.9608.
"""

from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import pytest
from pydantic import BaseModel

from bt.analytics.metrics import compute_metrics
from bt.core.events import EventLog
from bt.core.types import Bar, Instrument, InstrumentKind, Order, Side
from bt.costs.charges import ChargeModel, ChargeSchedule, parse_charge_rows
from bt.engine.loop import EngineConfig, EngineResult, run_engine
from bt.portfolio.portfolio import Portfolio
from bt.runs.frames import charges_frame
from bt.strategy.base import Intent
from bt.strategy.context import Context
from tests.support.memory_feed import MemoryFeed
from tests.support.partial_broker import PartialBroker
from tests.support.scripted import ScriptedStrategy

AAA = Instrument(
    "AAAUSDT", "AAAUSDT", InstrumentKind.SPOT, "AAA", "USDT", 0.001, 0.001, 5.0, 0.01, 0.0, 0.0
)
S1, S2, S3, S4, S5, S6 = (
    datetime(2025, 6, 2, 4, tzinfo=UTC),
    datetime(2025, 6, 2, 7, tzinfo=UTC),
    datetime(2025, 6, 2, 10, tzinfo=UTC),
    datetime(2025, 6, 2, 20, tzinfo=UTC),
    datetime(2025, 6, 3, 4, tzinfo=UTC),
    datetime(2025, 6, 3, 10, tzinfo=UTC),
)
D1, D2 = date(2025, 6, 2), date(2025, 6, 3)
TOL = 1e-9


def _row(name: str, **kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "name": name,
        "applies_to": ["spot"],
        "side": "both",
        "on": "notional",
        "effective_from": date(2020, 1, 1),
    }
    return base | kw


ROWS = [
    _row("brokerage", rate=0.005, max=20, intraday=False),
    _row("brokerage", rate=0.0003, max=20, intraday=True),
    _row("order_flat", on="per_order", amount=5),
    _row("dp_charge", on="per_security_sold_per_day", side="sell", amount=13.5),
    _row("sales_tax", applies_to=["*"], on="charges", of=["brokerage"], rate=0.18),
]


def _model() -> ChargeModel:
    schedule = ChargeSchedule(parse_charge_rows(ROWS, "config"))
    return ChargeModel(schedule, tz=ZoneInfo("Asia/Kolkata"))


def _bars() -> list[Bar]:
    return [
        Bar("AAAUSDT", t, 100.0, 101.0, 99.0, 100.0, 10.0, 1000.0) for t in (S1, S2, S3, S4, S5, S6)
    ]


class Canary(ScriptedStrategy):
    """Records the cash the strategy sees at each bar."""

    def __init__(
        self,
        params: BaseModel,
        instruments: Sequence[Instrument],
        script: Mapping[datetime, Sequence[Order]],
        seen: list[tuple[datetime, float]] | None,
    ) -> None:
        super().__init__(params, instruments, script)
        self._seen = seen

    def on_bar(self, ctx: Context) -> Intent:
        if self._seen is not None:
            self._seen.append((ctx.now, ctx.cash))
        return super().on_bar(ctx)


def _run(canary: list[tuple[datetime, float]] | None = None) -> EngineResult:
    script = {
        S1: [Order("o1", "AAAUSDT", Side.BUY, 200.0)],
        S2: [Order("o2", "AAAUSDT", Side.SELL, 120.0)],
        S3: [Order("o3", "AAAUSDT", Side.SELL, 80.0)],
    }
    log = EventLog()
    pf = Portfolio(100_000.0, [AAA])
    model = _model()
    broker = PartialBroker(
        [AAA],
        model,
        {S2: [("o1", 200.0, 100.0)], S3: [("o2", 120.0, 110.0)], S4: [("o3", 50.0, 105.0)],
         S5: [("o3", 30.0, 108.0)]},
    )  # fmt: skip

    strat = Canary(ScriptedStrategy.Params(), [AAA], script, canary)
    feed = MemoryFeed([AAA], _bars())
    return run_engine(strat, feed, broker, pf, log, EngineConfig(), charges=model)


@pytest.fixture(scope="module")
def result() -> EngineResult:
    return _run()


# (ts, stage, name, order_id, amount); every line the run posts, hand-computed above
EXPECTED: list[tuple[datetime, str, str, str, float]] = [
    (S2, "fill", "brokerage", "o1", 100.0),
    (S2, "fill", "sales_tax", "o1", 18.0),
    (S2, "order", "order_flat", "o1", 5.0),
    (S3, "fill", "brokerage", "o2", 66.0),
    (S3, "fill", "sales_tax", "o2", 11.88),
    (S3, "order", "order_flat", "o2", 5.0),
    (S4, "day", "dp_charge", "", 13.5),
    (S4, "day", "brokerage", "o1", -80.0),
    (S4, "day", "sales_tax", "o1", -14.4),
    (S4, "day", "brokerage", "o2", -46.0),
    (S4, "day", "sales_tax", "o2", -8.28),
    (S4, "intraday", "brokerage", "", -8.4),
    (S4, "intraday", "sales_tax", "", -1.512),
    (S4, "intraday", "brokerage", "", -16.04),
    (S4, "intraday", "sales_tax", "", -2.8872),
    (S4, "fill", "brokerage", "o3", 26.25),
    (S4, "fill", "sales_tax", "o3", 4.725),
    (S5, "fill", "brokerage", "o3", 16.2),
    (S5, "fill", "sales_tax", "o3", 2.916),
    (S5, "order", "order_flat", "o3", 5.0),
    (S6, "day", "dp_charge", "", 13.5),
    (S6, "day", "brokerage", "o3", -22.45),
    (S6, "day", "sales_tax", "o3", -4.041),
]


def test_every_charge_line(result: EngineResult) -> None:
    frame = charges_frame(result)
    got = sorted(
        (r["ts"], r["stage"], r["name"], r["order_id"] or "", r["amount"])
        for r in frame.iter_rows(named=True)
    )
    want = sorted(EXPECTED)
    assert len(got) == len(want)
    for g, w in zip(got, want, strict=True):
        assert g[:4] == w[:4]
        assert g[4] == pytest.approx(w[4], abs=TOL)
    assert {r["origin"] for r in frame.iter_rows(named=True)} == {"config"}
    assert {r["symbol"] for r in frame.iter_rows(named=True)} == {"AAAUSDT"}


def test_line_days_follow_the_calendar_zone(result: EngineResult) -> None:
    # S4 is 2025-06-02 20:00 UTC = 06-03 01:30 in Kolkata: its fill is on D2, the lines that
    # post at S4 for the day that just ended are D1's
    days = {(c.ts, c.stage, c.order_id): c.day for c in result.charges}
    assert days[(S4, "fill", "o3")] == D2
    assert days[(S4, "day", "o1")] == D1
    assert days[(S6, "day", "o3")] == D2
    assert days[(S2, "order", "o1")] == D1
    assert days[(S5, "order", "o3")] == D2


def test_cash_after_each_step_final_equity_and_fees(result: EngineResult) -> None:
    cash = [s.cash for s in result.equity]
    want = [100_000.0, 79_877.0, 92_994.12, 98_377.1642, 101_593.0482, 101_606.0392]
    assert len(cash) == len(want)
    for c, w in zip(cash, want, strict=True):
        assert c == pytest.approx(w, abs=TOL)
    assert result.equity[-1].equity == pytest.approx(101_606.0392, abs=TOL)
    m = compute_metrics(result, "1h", 100_000.0, 1.0, charges=True)
    assert m["cost_fees_usdt"] == pytest.approx(83.9608, abs=TOL)
    assert m["final_equity_usdt_after_tax"] == pytest.approx(101_606.0392, abs=TOL)
    # trades.parquet.fee keeps the per-fill total
    assert [f.fee for f in result.fills] == pytest.approx([118.0, 77.88, 30.975, 19.116], abs=TOL)


def test_charge_metrics(result: EngineResult) -> None:
    cm = compute_metrics(result, "1h", 100_000.0, 1.0, charges=True)
    # brokerage: fills 100+66+26.25+16.2 = 208.45; day -80-46-22.45 = -148.45; intraday -24.44
    assert cm["charges_by_name.brokerage"] == pytest.approx(35.56, abs=TOL)
    assert cm["charges_by_name.sales_tax"] == pytest.approx(6.4008, abs=TOL)
    assert cm["charges_by_name.order_flat"] == pytest.approx(15.0, abs=TOL)
    assert cm["charges_by_name.dp_charge"] == pytest.approx(27.0, abs=TOL)
    assert cm["charges_intraday_by_name.brokerage"] == pytest.approx(-24.44, abs=TOL)
    assert cm["charges_intraday_by_name.sales_tax"] == pytest.approx(-4.3992, abs=TOL)
    assert cm["charges_intraday_by_name.order_flat"] == pytest.approx(0.0, abs=TOL)
    assert cm["intraday_adjustment_usdt"] == pytest.approx(-28.8392, abs=TOL)


def test_day_end_lines_hit_cash_before_the_strategy_and_never_early() -> None:
    seen: list[tuple[datetime, float]] = []
    _run(seen)
    cash = dict(seen)
    # D1 is still running at S3: its day lines (-164.0192) are not in cash yet
    assert cash[S3] == pytest.approx(92_994.12, abs=TOL)
    # at S4 the strategy already sees D1's day lines and S4's own fill
    assert cash[S4] == pytest.approx(98_377.1642, abs=TOL)
    assert cash[S5] == pytest.approx(101_593.0482, abs=TOL)
    # S6 is still D2: D2's lines come only at the end of the run
    assert cash[S6] == pytest.approx(101_593.0482, abs=TOL)
