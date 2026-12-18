"""Charge lines in the engine loop (ticket T116): order stage, wallets, reservation, refusals."""

from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final
from zoneinfo import ZoneInfo

import pytest

from bt.core.errors import ConfigError, EngineError, InvariantError, TimezoneError
from bt.core.events import EventLog
from bt.core.types import Bar, Instrument, InstrumentKind, Order, OrderStatus, Side
from bt.costs.charges import ChargeModel, ChargeSchedule, parse_charge_rows
from bt.engine.loop import ChargeRecord, EngineConfig, EngineResult, run_engine
from bt.execution.broker_sim import BrokerSim
from bt.execution.fees import FillFees, VenueFees
from bt.execution.slippage import FixedBps
from bt.portfolio.mixed import MixedPortfolio
from bt.portfolio.portfolio import Portfolio
from bt.strategy.base import Intent, NoAction, TargetWeights
from bt.strategy.context import Context
from tests.support.memory_feed import MemoryFeed
from tests.support.partial_broker import PartialBroker
from tests.support.scripted import ScriptedStrategy

T0 = datetime(2025, 6, 2, tzinfo=UTC)
TOL: Final = 1e-9
SPOT = Instrument(
    "AAAUSDT", "AAAUSDT", InstrumentKind.SPOT, "AAA", "USDT", 0.001, 0.001, 5.0, 0.01, 0.0, 0.0
)
PERP = Instrument(
    "AAAUSDT-PERP", "AAAUSDT", InstrumentKind.PERP, "AAA", "USDT",
    0.001, 0.001, 5.0, 0.01, 0.0, 0.0, 20.0, 0.05,
)  # fmt: skip


def d(i: int) -> datetime:
    return T0 + timedelta(days=i)


def row(name: str, **kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "name": name,
        "applies_to": ["spot"],
        "side": "both",
        "on": "notional",
        "effective_from": date(2020, 1, 1),
    }
    return base | kw


def model(*rows: dict[str, object]) -> ChargeModel:
    return ChargeModel(ChargeSchedule(parse_charge_rows(list(rows), "config")))


def bars(sym: str, n: int, price: float = 100.0) -> list[Bar]:
    return [Bar(sym, d(i), price, price + 1, price - 1, price, 10.0, 1000.0) for i in range(n)]


def lines(res: EngineResult, stage: str) -> list[tuple[datetime, str, str | None, float]]:
    return [(c.ts, c.name, c.order_id, c.amount) for c in res.charges if c.stage == stage]


# --- order stage: cancelled, expired, still open at run end; never without fills -------------


def _order_stage_run(drop: Mapping[datetime, Sequence[str]]) -> tuple[EngineResult, PartialBroker]:
    m = model(row("flat", on="per_order", amount=5))
    script = {
        d(0): [
            Order(i, "AAAUSDT", Side.BUY, 4.0) for i in ("part_drop", "part_open", "none", "full")
        ]
    }
    broker = PartialBroker(
        [SPOT],
        m,
        {d(1): [("part_drop", 2.0, 100.0), ("part_open", 2.0, 100.0), ("full", 4.0, 100.0)]},
        drop,
    )
    pf = Portfolio(100_000.0, [SPOT])
    strat = ScriptedStrategy(ScriptedStrategy.Params(), [SPOT], script)
    res = run_engine(
        strat,
        MemoryFeed([SPOT], bars("AAAUSDT", 4)),
        broker,
        pf,
        EventLog(),
        EngineConfig(close_at_end=False),
        charges=m,
    )
    return res, broker


def test_order_stage_for_filled_cancelled_expired_and_open_at_run_end() -> None:
    res, broker = _order_stage_run({d(2): ["part_drop", "none"]})
    got = lines(res, "order")
    # `full` is done the step it fills (d1); `part_drop` (partly filled, then expired/cancelled)
    # the step it leaves (d2); `part_open` is still open at the end and is charged at the last
    # step, after the end-of-data cancel. `none` never filled: no line.
    assert [(ts, name, oid) for ts, name, oid, _ in got] == [
        (d(1), "flat", "full"),
        (d(2), "flat", "part_drop"),
        (d(3), "flat", "part_open"),
    ]
    assert [amount for *_, amount in got] == pytest.approx([5.0, 5.0, 5.0], abs=TOL)
    assert ("part_open", "end_of_data") in broker.cancelled
    # the cash saw them: 4 fills of 2+2+4 = 8 * 100 = 800 out, 15 charged
    assert res.equity[-1].cash == pytest.approx(100_000.0 - 800.0 - 15.0, abs=TOL)


def test_a_cancelled_order_without_fills_posts_nothing() -> None:
    res, _ = _order_stage_run({d(1): ["none"]})
    assert "none" not in {c.order_id for c in res.charges}


def test_no_trades_means_no_lines_and_cash_untouched() -> None:
    m = model(
        row("flat", on="per_order", amount=5),
        row("dp", on="per_security_sold_per_day", side="sell", amount=9),
    )
    broker = PartialBroker([SPOT], m, {})
    pf = Portfolio(1000.0, [SPOT])
    strat = ScriptedStrategy(ScriptedStrategy.Params(), [SPOT], {})
    res = run_engine(
        strat,
        MemoryFeed([SPOT], bars("AAAUSDT", 3)),
        broker,
        pf,
        EventLog(),
        EngineConfig(close_at_end=False),
        charges=m,
    )
    assert res.charges == ()
    assert res.equity[-1].cash == pytest.approx(1000.0, abs=TOL)


# --- mixed run: each line debits its own wallet ----------------------------------------------


def test_lines_debit_the_wallet_of_their_symbol() -> None:
    m = model(
        row("spot_fee", rate=0.001),
        row("perp_fee", applies_to=["perp"], rate=0.0005),
        row("spot_flat", on="per_order", amount=5),
        row("perp_flat", applies_to=["perp"], on="per_order", amount=7),
        row("perp_day", applies_to=["perp"], on="per_security_sold_per_day", side="sell", amount=2),
    )
    broker = PartialBroker([SPOT, PERP], m, {d(1): [("s1", 10.0, 100.0), ("p1", 2.0, 500.0)]})
    pf = MixedPortfolio(50_000.0, 50_000.0, [SPOT], [PERP], margin_leverage=5.0)
    script = {
        d(0): [Order("s1", "AAAUSDT", Side.BUY, 10.0), Order("p1", "AAAUSDT-PERP", Side.SELL, 2.0)]
    }
    feed = MemoryFeed([SPOT, PERP], bars("AAAUSDT", 4) + bars("AAAUSDT-PERP", 4, 500.0))
    strat = ScriptedStrategy(ScriptedStrategy.Params(), [SPOT, PERP], script)
    res = run_engine(
        strat, feed, broker, pf, EventLog(), EngineConfig(close_at_end=False), charges=m
    )
    # spot: -1000 notional, fee 0.001*1000 = 1, flat 5. perp wallet: fee 0.0005*1000 = 0.5, flat 7;
    # the perp day line (per security *sold*) applies: the perp order sold, so 2 more.
    assert res.books_end is not None
    assert res.books_end.spot_cash == pytest.approx(50_000.0 - 1000.0 - 1.0 - 5.0, abs=TOL)
    assert res.books_end.perp_wallet == pytest.approx(50_000.0 - 0.5 - 7.0 - 2.0, abs=TOL)
    by_symbol = {(c.symbol, c.name): c.amount for c in res.charges}
    assert by_symbol[("AAAUSDT", "spot_fee")] == pytest.approx(1.0, abs=TOL)
    assert by_symbol[("AAAUSDT-PERP", "perp_fee")] == pytest.approx(0.5, abs=TOL)
    assert ("AAAUSDT", "perp_flat") not in by_symbol
    assert ("AAAUSDT-PERP", "spot_flat") not in by_symbol
    assert sum(1 for c in res.charges if c.name == "perp_day") == 1
    assert res.equity[-1].fees_paid == pytest.approx(1.0 + 5.0 + 0.5 + 7.0 + 2.0, abs=TOL)


# --- reservation: a buy sized at the limit of cash never overdraws ----------------------------


class AllIn(ScriptedStrategy):
    """Target weight 1.0 on the first bar, then nothing."""

    def __init__(self, instruments: Sequence[Instrument]) -> None:
        super().__init__(ScriptedStrategy.Params(), instruments, {})
        self._done = False

    def on_bar(self, ctx: Context) -> Intent:
        if self._done:
            return NoAction()
        self._done = True
        return TargetWeights({SPOT.symbol: 1.0})


@pytest.mark.parametrize("cash", [200.0, 1_000.0, 12_345.67, 100_000.0])
def test_all_in_buy_never_overdraws_with_flat_and_min_charges(cash: float) -> None:
    rows = (
        row("brokerage", rate=0.003, min=15),
        row("flat", on="per_order", amount=5),
        row("tax", applies_to=["*"], on="charges", of=["brokerage", "flat"], rate=0.18),
    )
    m = model(*rows)
    log = EventLog()
    pf = Portfolio(cash, [SPOT])
    broker = BrokerSim([SPOT], VenueFees(), FixedBps(0), pf.view(), log, charges=m)
    strat = AllIn([SPOT])
    res = run_engine(
        strat, MemoryFeed([SPOT], bars("AAAUSDT", 4)), broker, pf, log,
        EngineConfig(buy_buffer=0.0, close_at_end=False), charges=m,
    )  # fmt: skip
    rejected = [r for r in res.orders if r.status == OrderStatus.REJECTED]
    assert rejected == []
    # cash after the fill step, order lines included (before any day-end line) is not negative
    assert res.equity[1].cash >= -1e-6
    (fill,) = res.fills
    # sized at the limit: one more qty step (0.001 * 100 = 0.1 of notional) would not fit in the
    # cash, bound included
    sched = ChargeSchedule(parse_charge_rows(list(rows), "config"))
    n = fill.qty * fill.price
    day = T0.date()

    def need(notional: float) -> float:
        # by hand: brokerage max(0.003 n, 15) and the flat 5, both taxed at 18%
        return notional + 1.18 * (max(0.003 * notional, 15.0) + 5.0)

    assert need(n) == pytest.approx(
        n + sched.upper_bound(day, InstrumentKind.SPOT, Side.BUY, n), abs=1e-9
    )

    assert need(n) <= cash + 1e-6
    assert need(n + 0.001 * fill.price) > cash


def test_a_charges_run_without_model_is_refused_by_the_pass(tmp_path: Path) -> None:
    from bt.engine.backtest import _engine_pass  # pyright: ignore[reportPrivateUsage]
    from bt.runs.config import load_config

    f = tmp_path / "c.toml"
    f.write_text(
        '[costs]\nfees = "charges"\n[[costs.charges]]\nname = "x"\napplies_to = ["spot"]\n'
        'side = "both"\non = "per_order"\namount = 1\neffective_from = 2020-01-01\n'
    )
    cfg = load_config(f, ["run.strategy=buy_hold", "run.start=2022-01-01", "run.end=2022-02-01"])
    with pytest.raises(ConfigError, match="not supported"):
        _engine_pass(cfg, [SPOT], None, None, None, 1.0, None, None)  # type: ignore[arg-type]


def test_chargerecord_is_plain_data() -> None:
    r = ChargeRecord(T0, T0.date(), "fill", "x", "pack", "S", None, 1.0)
    assert r.order_id is None


# --- the fee the broker charged must be the one the engine records ---------------------------


class _NoFees:
    """A FillFees that charges nothing: a broker built without the charge model."""

    def fill_fee(
        self, inst: Instrument, order_id: str, side: Side, qty: float, price: float, ts: datetime
    ) -> float:
        return 0.0


def _fee_check_run(broker_fees: FillFees, engine_model: ChargeModel) -> EngineResult:
    broker = PartialBroker([SPOT], broker_fees, {d(1): [("o1", 4.0, 100.0)]})
    script = {d(0): [Order("o1", "AAAUSDT", Side.BUY, 4.0)]}
    return run_engine(
        ScriptedStrategy(ScriptedStrategy.Params(), [SPOT], script),
        MemoryFeed([SPOT], bars("AAAUSDT", 3)),
        broker,
        Portfolio(10_000.0, [SPOT]),
        EventLog(),
        EngineConfig(close_at_end=False),
        charges=engine_model,
    )


_SWITCH = (
    row("brokerage", rate=0.001, effective_to=date(2025, 6, 2)),
    row("brokerage", rate=0.002, effective_from=date(2025, 6, 3)),
)


def test_a_broker_without_the_model_is_refused() -> None:
    with pytest.raises(EngineError, match="same ChargeModel"):
        _fee_check_run(_NoFees(), model(*_SWITCH))


def test_a_broker_with_another_timezone_is_refused() -> None:
    # d(1) is 2025-06-03 00:00 UTC: day 06-03 in UTC (0.002), 06-02 in New York (0.001)
    rows = parse_charge_rows(list(_SWITCH), "config")
    utc_model = ChargeModel(ChargeSchedule(rows))
    ny_model = ChargeModel(ChargeSchedule(rows), tz=ZoneInfo("America/New_York"))
    with pytest.raises(EngineError, match="same ChargeModel"):
        _fee_check_run(utc_model, ny_model)
    assert len(_fee_check_run(ny_model, ny_model).charges) > 0  # the same model is fine


def test_chargerecord_refuses_naive_ts_and_non_finite_amount() -> None:
    with pytest.raises(TimezoneError):
        ChargeRecord(datetime(2025, 1, 1), date(2025, 1, 1), "fill", "x", "pack", "S", None, 1.0)  # noqa: DTZ001
    for bad in (float("nan"), float("inf")):
        with pytest.raises(InvariantError):
            ChargeRecord(T0, T0.date(), "fill", "x", "pack", "S", None, bad)


# --- the bound looks at the next day's rates too ----------------------------------------------


def test_all_in_buy_across_a_rate_rise_is_not_rejected_and_does_not_overdraw() -> None:
    # brokerage 0.1% up to 06-02, 5% from 06-03; the buy is decided on 06-02 and fills on 06-03
    rows = (
        row("brokerage", rate=0.001, effective_to=date(2025, 6, 2)),
        row("brokerage", rate=0.05, effective_from=date(2025, 6, 3)),
    )
    m = model(*rows)
    log = EventLog()
    pf = Portfolio(10_000.0, [SPOT])
    broker = BrokerSim([SPOT], VenueFees(), FixedBps(0), pf.view(), log, charges=m)
    res = run_engine(
        AllIn([SPOT]),
        MemoryFeed([SPOT], bars("AAAUSDT", 3)),
        broker,
        pf,
        log,
        EngineConfig(buy_buffer=0.0, close_at_end=False),
        charges=m,
    )
    assert [r for r in res.orders if r.status == OrderStatus.REJECTED] == []
    (fill,) = res.fills
    assert fill.ts.date() == date(2025, 6, 3)
    # at 5%: n * 1.05 <= 10000 -> n = 9523.8095, qty floors to 95.238; fee 0.05 * 9523.8
    assert fill.qty == pytest.approx(95.238, abs=1e-9)
    assert fill.fee == pytest.approx(0.05 * fill.qty * fill.price, abs=1e-9)
    assert res.equity[1].cash >= -1e-6


def test_a_rate_rise_far_ahead_is_in_the_reservation_bound() -> None:
    from bt.engine.loop import _Charging  # pyright: ignore[reportPrivateUsage]

    # 0.1% now, 5% from 30 days after the first step; the order's ttl (20 bars) is irrelevant
    rows = (
        row("brokerage", rate=0.001, effective_to=date(2025, 7, 1)),
        row("brokerage", rate=0.05, effective_from=date(2025, 7, 2)),
    )
    c = _Charging(model(*rows), {"AAAUSDT": SPOT}, Portfolio(1.0, [SPOT]), EventLog())
    c.start_step(d(0))  # 2025-06-02
    assert c.bound("AAAUSDT", Side.BUY, 1000.0) == pytest.approx(50.0, abs=1e-9)
    c.start_step(d(40))  # past the rise: still 5%
    assert c.bound("AAAUSDT", Side.BUY, 1000.0) == pytest.approx(50.0, abs=1e-9)


class _CashCanary(ScriptedStrategy):
    """Records the cash the strategy sees at each bar."""

    def __init__(
        self, instruments: Sequence[Instrument], script: Mapping[datetime, Sequence[Order]]
    ) -> None:
        super().__init__(ScriptedStrategy.Params(), instruments, script)
        self.seen: dict[datetime, float] = {}

    def on_bar(self, ctx: Context) -> Intent:
        self.seen[ctx.now] = ctx.cash
        return super().on_bar(ctx)


def _liquidation_run(flat: float) -> tuple[EngineResult, _CashCanary]:
    m = model(row("flat", applies_to=["perp"], on="per_order", amount=flat))
    bs = [
        Bar("AAAUSDT-PERP", d(0), 100.0, 101.0, 99.0, 100.0, 1.0, 100.0),
        Bar("AAAUSDT-PERP", d(1), 100.0, 101.0, 99.0, 100.0, 1.0, 100.0),
        Bar("AAAUSDT-PERP", d(2), 100.0, 100.0, 50.0, 60.0, 1.0, 100.0),  # crashes through
        Bar("AAAUSDT-PERP", d(3), 60.0, 61.0, 59.0, 60.0, 1.0, 100.0),
    ]
    strat = _CashCanary([PERP], {d(0): [Order("p1", "AAAUSDT-PERP", Side.BUY, 2.0)]})
    # one of two filled at d1, so the order is open until the liquidation cancels it at d2
    broker = PartialBroker([PERP], m, {d(1): [("p1", 1.0, 100.0)]})
    res = run_engine(
        strat, MemoryFeed([PERP], bs), broker, Portfolio(1000.0, [PERP], margin_leverage=5.0),
        EventLog(), EngineConfig(close_at_end=False), charges=m,
    )  # fmt: skip
    return res, strat


def test_orders_cancelled_by_a_liquidation_are_charged_before_the_strategy_sees_the_step() -> None:
    res, with_charge = _liquidation_run(7.0)
    plain, without = _liquidation_run(0.0)
    assert res.liquidated
    assert [(c.ts, c.stage) for c in res.charges if c.name == "flat"] == [(d(2), "order")]
    # the strategy at d2 already sees the 7 gone
    assert without.seen[d(2)] - with_charge.seen[d(2)] == pytest.approx(7.0, abs=1e-9)
    assert plain.equity[-1].cash - res.equity[-1].cash == pytest.approx(7.0, abs=1e-9)


def test_overdraft_message_reads_wallet_cash_not_available_cash_in_a_mixed_run() -> None:
    # perp wallet 100 with all of it posted as margin: available cash is 0; the 3 day-end charge
    # leaves available -3 but the wallet at 97, so nothing is overdrawn
    m = model(
        row("dp", applies_to=["perp"], on="per_security_sold_per_day", side="sell", amount=3.0)
    )
    broker = PartialBroker([SPOT, PERP], m, {d(1): [("p1", 2.0, 250.0)]})
    pf = MixedPortfolio(1000.0, 100.0, [SPOT], [PERP], margin_leverage=5.0)
    feed = MemoryFeed([SPOT, PERP], bars("AAAUSDT", 3) + bars("AAAUSDT-PERP", 3, 250.0))
    script = {d(0): [Order("p1", "AAAUSDT-PERP", Side.SELL, 2.0)]}
    res = run_engine(
        ScriptedStrategy(ScriptedStrategy.Params(), [SPOT, PERP], script),
        feed, broker, pf, EventLog(), EngineConfig(close_at_end=False), charges=m,
    )  # fmt: skip
    assert [c.amount for c in res.charges if c.name == "dp"] == [3.0]
    assert res.books_end is not None
    assert res.books_end.perp_wallet == pytest.approx(97.0, abs=1e-9)
    assert pf.book_cash("perp") == pytest.approx(-3.0, abs=1e-9)  # available cash is negative
    assert [x for x in res.messages if x.message == "charge_overdraft"] == []


def _wiring_run(broker_charges: ChargeModel | None, engine_charges: ChargeModel | None) -> None:
    log = EventLog()
    pf = Portfolio(1000.0, [SPOT])
    broker = BrokerSim([SPOT], VenueFees(), FixedBps(0), pf.view(), log, charges=broker_charges)
    run_engine(
        ScriptedStrategy(ScriptedStrategy.Params(), [SPOT], {}),
        MemoryFeed([SPOT], bars("AAAUSDT", 2)),
        broker,
        pf,
        log,
        EngineConfig(close_at_end=False),
        charges=engine_charges,
    )


def test_the_broker_and_the_engine_must_hold_the_same_model_object() -> None:
    m = model(row("flat", on="per_order", amount=1.0))
    other = model(row("flat", on="per_order", amount=1.0))  # equal rows, a different object
    _wiring_run(m, m)  # fine
    _wiring_run(None, None)  # a venue run is fine
    for broker_side, engine_side in ((None, m), (m, None), (m, other)):
        with pytest.raises(EngineError, match="same ChargeModel"):
            _wiring_run(broker_side, engine_side)


def test_spot_tax_after_a_charge_overdraft_defers_instead_of_aborting_the_run() -> None:
    from bt.costs.tax import PerDisposalTax
    from bt.portfolio.lots import FifoLotBook

    # buy 10 @ 100 uses all the cash; a flat 20 per security sold per day then overdraws it
    # (day 2: sell 0.05 @ 100 -> +5, charge 20: cash -15); day 3: sell 0.05 @ 200 gains 5:
    # tax 0.3 * 5 = 1.5 cannot come out of 10 - 15 = -5 cash, so it waits as tax payable
    m = model(row("dp", on="per_security_sold_per_day", side="sell", amount=20.0))
    bs = [Bar("AAAUSDT", d(i), 100.0, 300.0, 50.0, 100.0, 1.0, 1000.0) for i in range(5)]
    script = {
        d(0): [Order("b", "AAAUSDT", Side.BUY, 10.0)],
        d(1): [Order("s1", "AAAUSDT", Side.SELL, 0.05)],
        d(2): [Order("s2", "AAAUSDT", Side.SELL, 0.05)],
    }
    broker = PartialBroker(
        [SPOT],
        m,
        {d(1): [("b", 10.0, 100.0)], d(2): [("s1", 0.05, 100.0)], d(3): [("s2", 0.05, 200.0)]},
    )
    res = run_engine(
        ScriptedStrategy(ScriptedStrategy.Params(), [SPOT], script),
        MemoryFeed([SPOT], bs),
        broker,
        Portfolio(1000.0, [SPOT]),
        EventLog(),
        EngineConfig(close_at_end=False),
        tax=PerDisposalTax(0.3),
        lots=FifoLotBook(),
        charges=m,
    )
    last = res.equity[-1]
    assert last.tax_payable == pytest.approx(1.5, abs=1e-9)
    assert any(x.message == "charge_overdraft" for x in res.messages)


def test_spot_tax_larger_than_the_cash_after_a_sale_defers_when_cash_was_overdrawn() -> None:
    from bt.costs.tax import PerDisposalTax
    from bt.portfolio.lots import FifoLotBook

    # cash 0 after the buy; d2 sells 0.05 @ 100 (+5) and the flat 20 per security sold posts at
    # the next step: cash -15. The next sale, 0.1 @ 200 (+20), brings cash to +5, and its tax,
    # 0.6 * (200 - 100) * 0.1 = 6, is larger than that: it must wait, not raise.
    m = model(row("dp", on="per_security_sold_per_day", side="sell", amount=20.0))
    bs = [Bar("AAAUSDT", d(i), 100.0, 300.0, 50.0, 100.0, 1.0, 1000.0) for i in range(5)]
    script = {
        d(0): [Order("b", "AAAUSDT", Side.BUY, 10.0)],
        d(1): [Order("s1", "AAAUSDT", Side.SELL, 0.05)],
        d(2): [Order("s2", "AAAUSDT", Side.SELL, 0.1)],
    }
    broker = PartialBroker(
        [SPOT],
        m,
        {d(1): [("b", 10.0, 100.0)], d(2): [("s1", 0.05, 100.0)], d(3): [("s2", 0.1, 200.0)]},
    )
    res = run_engine(
        ScriptedStrategy(ScriptedStrategy.Params(), [SPOT], script),
        MemoryFeed([SPOT], bs),
        broker,
        Portfolio(1000.0, [SPOT]),
        EventLog(),
        EngineConfig(close_at_end=False),
        tax=PerDisposalTax(0.6),
        lots=FifoLotBook(),
        charges=m,
    )
    # the 5 of cash pays part of the 6; the other 1 waits
    row3 = res.equity[d_index(res, d(3))]
    assert row3.tax_payable == pytest.approx(1.0, abs=1e-9)
    assert row3.cash == pytest.approx(0.0, abs=1e-9)


def d_index(res: EngineResult, ts: datetime) -> int:
    return next(i for i, e in enumerate(res.equity) if e.ts == ts)


def test_spot_withholding_while_overdrawn_is_capped_and_the_release_is_reduced() -> None:
    from bt.core.tax import TaxYear
    from bt.costs.tax import PerDisposalTax
    from bt.portfolio.lots import FifoLotBook

    # Tax year 2024 ends on d(4). Cash 0 after the buy. d2: sell 0.05 @ 100: +5, withholding
    # 1% of 5 = 0.05 (cash 4.95). d3: the day-2 charge 20 posts (cash -15.05), then sell
    # 0.05 @ 200: +10 (cash -5.05); withholding 0.1 cannot be taken (cash is below zero): it is
    # capped at 0 and 0.1 is the shortfall; the disposal tax 0.3 * 5 = 1.5 waits. d4: the model
    # releases the 0.05 + 0.1 it holds, minus the 0.1 shortfall = 0.05 (cash -5.05 + 0.05).
    m = model(row("dp", on="per_security_sold_per_day", side="sell", amount=20.0))
    bs = [Bar("AAAUSDT", d(i), 100.0, 300.0, 50.0, 100.0, 1.0, 1000.0) for i in range(5)]
    script = {
        d(0): [Order("b", "AAAUSDT", Side.BUY, 10.0)],
        d(1): [Order("s1", "AAAUSDT", Side.SELL, 0.05)],
        d(2): [Order("s2", "AAAUSDT", Side.SELL, 0.05)],
    }
    broker = PartialBroker(
        [SPOT],
        m,
        {d(1): [("b", 10.0, 100.0)], d(2): [("s1", 0.05, 100.0)], d(3): [("s2", 0.05, 200.0)]},
    )
    res = run_engine(
        ScriptedStrategy(ScriptedStrategy.Params(), [SPOT], script),
        MemoryFeed([SPOT], bs),
        broker,
        Portfolio(1000.0, [SPOT]),
        EventLog(),
        EngineConfig(close_at_end=False),
        tax=PerDisposalTax(0.3, 0.0, 0.01, tax_year=TaxYear(6, 6)),
        lots=FifoLotBook(),
        charges=m,
    )
    shortfalls = [x for x in res.messages if x.message == "withholding_shortfall"]
    assert [(x.ts, dict(x.fields)["withheld"]) for x in shortfalls] == [(d(3), 0.0)]
    assert dict(shortfalls[0].fields)["due"] == pytest.approx(0.1, abs=1e-9)
    row3 = res.equity[d_index(res, d(3))]
    assert row3.cash == pytest.approx(-5.05, abs=1e-9)
    assert row3.withheld_held == pytest.approx(0.05, abs=1e-9)
    assert row3.tax_payable == pytest.approx(1.5, abs=1e-9)
    # d4: the release is 0.15 - 0.1; the day-3 charge of 20 posts too: -5.05 + 0.05 - 20
    last = res.equity[-1]
    assert last.withheld_held == pytest.approx(0.0, abs=1e-9)
    assert last.cash == pytest.approx(-25.0, abs=1e-9)
