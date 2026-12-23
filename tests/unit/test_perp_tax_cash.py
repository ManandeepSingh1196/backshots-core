"""Perp tax taken between a close and an open of one step (T124).

The settings are the example ones: 30% with a 4% surcharge, so 31.2% of a gain. No fees,
leverage 1, so margin == notional.
"""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from bt.core.errors import InvariantError, PortfolioError
from bt.core.events import EventLog
from bt.core.tax import LotBook, TaxEvent, TaxModel
from bt.core.types import (
    Bar,
    Fill,
    Instrument,
    InstrumentKind,
    Order,
    OrderStatus,
    OrderType,
    Side,
    Step,
)
from bt.costs.tax import (
    PerDisposalTax,
    YearlyNetTax,
    _CheckedPlugin,  # pyright: ignore[reportPrivateUsage]
    load_tax_plugin,
)
from bt.engine import loop
from bt.execution.broker_sim import BrokerSim
from bt.execution.fees import VenueFees
from bt.execution.slippage import FixedBps
from bt.portfolio.lots import FifoLotBook
from bt.portfolio.mixed import MixedPortfolio
from bt.portfolio.portfolio import Portfolio
from tests.support.tax_settings import per_disposal, yearly_net

T0 = datetime(2025, 5, 1, tzinfo=UTC)
T1 = T0 + timedelta(hours=4)


def perp(name: str, fee: float = 0.0) -> Instrument:
    return Instrument(name, name, InstrumentKind.PERP, name, "USDT", 1, 1, 0, 0.01, 0, fee, 1, 0.02)


def spot(name: str) -> Instrument:
    return Instrument(name, name, InstrumentKind.SPOT, name, "USDT", 1, 1, 0, 0.01, 0, 0, 1, 0)


class Rig:
    """A perp account (cash 100) driven through BrokerSim and the engine's own fill/tax path."""

    def __init__(
        self,
        tax: TaxModel,
        *,
        mixed: bool = False,
        cash: float = 100.0,
        insts: list[Instrument] | None = None,
    ) -> None:
        insts = insts or [perp("A"), perp("B")]
        self.pf: Portfolio | MixedPortfolio = Portfolio(cash, insts)
        if mixed:
            self.pf = MixedPortfolio(cash, cash, [spot("S")], insts, margin_leverage=1.0)
            insts = [spot("S"), *insts]
        lots = FifoLotBook()
        self.log = EventLog()
        self.taxing = loop._Taxing(tax, lots, {i.symbol: i for i in insts})  # pyright: ignore[reportPrivateUsage]
        self.broker = BrokerSim(
            insts, VenueFees(), FixedBps(0), self.pf.view(), self.log, tax=tax, lots=lots
        )
        self.broker.process(Step(T0, {}, []))

    def apply(self, fills: list[Fill]) -> None:
        loop._apply(fills, self.pf, self.log, self.taxing)  # pyright: ignore[reportPrivateUsage]

    def step(self, orders: list[Order], a: Bar, b_price: float) -> list[str]:
        """Fill `orders` on the next bar and apply them; returns the filled order ids."""
        self.broker.submit(orders)
        b = Bar("B", T1, b_price, b_price, b_price, b_price, 1e9, 1e12)
        fills = self.broker.process(Step(T1, {"A": a, "B": b}, []))
        self.apply(fills)
        return [f.order_id for f in fills]

    @property
    def available(self) -> float:
        if isinstance(self.pf, MixedPortfolio):
            return self.pf.book_cash("perp")
        return self.pf.available_cash

    def rejections(self) -> list[tuple[str, str | None]]:
        orders = self.log.orders()
        return [(o.order.id, o.reason) for o in orders if o.status == OrderStatus.REJECTED]


def order(oid: str, symbol: str, side: Side, qty: float, limit: float | None = None) -> Order:
    kind = OrderType.MARKET if limit is None else OrderType.LIMIT
    return Order(oid, symbol, side, qty, kind, limit_price=limit)


def long_a(rig: Rig) -> None:
    """Long 1 A at 100, all 100 of cash posted."""
    rig.apply([Fill("seed", "A", T0, Side.BUY, 1.0, 100.0, 0.0, 0.0, False)])


def a_at_200() -> Bar:
    return Bar("A", T1, 200.0, 200.0, 200.0, 200.0, 1e9, 1e12)


def plugin_yearly_net() -> TaxModel:
    return load_tax_plugin("bt.costs.tax:YearlyNetTax", {"rate": 0.3, "carry_forward_years": 4})


@pytest.mark.parametrize("mixed", [False, True])
def test_open_that_the_accrual_leaves_unpaid_is_rejected(mixed: bool) -> None:
    # close A: 100 margin + 100 gain = 200; accrual 0.3 x 1.04 x 100 = 31.2
    # open 19 B @ 10 = 190 > 168.8: rejected. The broker saw 200.
    rig = Rig(yearly_net(), mixed=mixed)
    long_a(rig)
    filled = rig.step(
        [order("close", "A", Side.SELL, 1.0), order("open", "B", Side.BUY, 19.0)], a_at_200(), 10.0
    )
    assert filled == ["close"]
    assert rig.rejections() == [("open", "insufficient_margin_at_fill")]
    assert rig.available == pytest.approx(168.8, abs=1e-9)


def test_a_plugin_keeps_the_running_check_and_its_unpaid_open_is_an_error() -> None:
    # close A: 200 - 30 = 170 real, 200 in the broker; 19 B @ 10 = 190 reaches the portfolio
    rig = Rig(plugin_yearly_net())
    long_a(rig)
    orders = [order("close", "A", Side.SELL, 1.0), order("open", "B", Side.BUY, 19.0)]
    with pytest.raises(PortfolioError, match="insufficient margin"):
        rig.step(orders, a_at_200(), 10.0)


def test_open_that_fits_after_the_accrual_still_fills() -> None:
    # 168.8 - 16 x 10 = 8.8
    rig = Rig(yearly_net())
    long_a(rig)
    filled = rig.step(
        [order("close", "A", Side.SELL, 1.0), order("open", "B", Side.BUY, 16.0)], a_at_200(), 10.0
    )
    assert filled == ["close", "open"]
    assert rig.available == pytest.approx(8.8, abs=1e-9)


@pytest.mark.parametrize(("qty", "ok"), [(17.0, False), (16.0, True)])
def test_per_disposal_tax_on_a_short_opened_and_closed_in_one_step(qty: float, ok: bool) -> None:
    # cash 100 + 10 (a round trip in B, taxed 3.12) = 106.88. Limit sell 1 A @ 105: 1.88 left.
    # Buy it back at the open 100: 1.88 + 105 + 5 = 111.88; tax 31.2% x 5 = 1.56 -> 110.32.
    # The broker knows only start-of-step lots, so it has 111.88. B @ 6.5: 17 = 110.5, 16 = 104.
    rig = Rig(per_disposal())
    rig.apply([Fill("up", "B", T0, Side.BUY, 1.0, 10.0, 0.0, 0.0, False)])
    rig.apply([Fill("down", "B", T0, Side.SELL, 1.0, 20.0, 0.0, 0.0, False)])
    assert rig.available == pytest.approx(106.88, abs=1e-9)
    filled = rig.step(
        [
            order("short", "A", Side.SELL, 1.0, limit=105.0),
            order("cover", "A", Side.BUY, 1.0),
            order("open", "B", Side.BUY, qty),
        ],
        Bar("A", T1, 100.0, 110.0, 100.0, 100.0, 1e9, 1e12),
        6.5,
    )
    assert filled == (["short", "cover", "open"] if ok else ["short", "cover"])
    assert rig.available == pytest.approx(110.32 - (104.0 if ok else 0.0), abs=1e-9)


@pytest.mark.parametrize(("qty", "ok"), [(13.0, False), (12.0, True)])
def test_tax_still_payable_takes_the_cash_a_close_frees_first(qty: float, ok: bool) -> None:
    # 40 of tax with 0 available waits as payable. Close A: 200; payable 40 -> 160; then the
    # disposal tax 31.2 -> 128.8. The broker (withholding the 31.2) has 168.8. B @ 10.
    rig = Rig(per_disposal())
    long_a(rig)
    rig.pf.apply_tax(TaxEvent(T0, "A", "disposal", 0.0, 40.0))
    assert rig.pf.tax_payable == pytest.approx(40.0, abs=1e-9)
    filled = rig.step(
        [order("close", "A", Side.SELL, 1.0), order("open", "B", Side.BUY, qty)], a_at_200(), 10.0
    )
    assert filled == (["close", "open"] if ok else ["close"])
    assert rig.available == pytest.approx(128.8 - (120.0 if ok else 0.0), abs=1e-9)
    assert rig.pf.tax_payable == 0.0


@pytest.mark.parametrize("mixed", [False, True])
def test_tax_paid_rounding_residue_does_not_break_the_snapshot(mixed: bool) -> None:
    # perp net 1, 8, 1, -1: liability 0.312, 2.496, 0.312, 0. The four changes sum to
    # -1.7e-16 in floats, not 0.
    rig = Rig(yearly_net(), mixed=mixed)
    for delta in (1.0, 7.0, -7.0, -2.0):
        for event in rig.taxing.model.on_funding("A", T0, delta):
            rig.pf.apply_tax(event)
    rig.pf.mark(T0, {})
    assert rig.pf.snapshot().tax_paid == 0.0


def test_snapshot_still_refuses_a_really_negative_tax_paid() -> None:
    pf = Portfolio(100.0, [perp("A")])
    pf.apply_tax(TaxEvent(T0, "PERP", "business_accrual", -1.0, -0.01))
    pf.mark(T0, {})
    with pytest.raises(InvariantError, match="tax_paid"):
        pf.snapshot()


def two_opens(rig: Rig, first: float, second: float) -> list[str]:
    """Close A at 200, then two buys of B at 10."""
    return rig.step(
        [
            order("close", "A", Side.SELL, 1.0),
            order("open", "B", Side.BUY, first),
            order("open2", "B", Side.BUY, second),
        ],
        a_at_200(),
        10.0,
    )


def total_tax(rig: Rig) -> float:
    return sum(e.tax for e in rig.log.taxes())


def test_a_second_open_is_checked_against_each_earlier_fill_once() -> None:
    # 168.8 - 100 = 68.8 does not pay 8 x 10
    rig = Rig(yearly_net())
    long_a(rig)
    assert two_opens(rig, 10.0, 8.0) == ["close", "open"]
    assert rig.available == pytest.approx(68.8, abs=1e-9)


def test_a_closure_plugin_is_not_previewed() -> None:
    # 160 + 100 gain - 30 tax = 230; a preview through the closures taxed the close away
    base = YearlyNetTax(0.3, carry_forward_years=4)
    calls: list[str] = []

    def on_fill(fill: Fill, lots: LotBook, inst: Instrument) -> list[TaxEvent]:
        calls.append(fill.order_id)
        return base.on_fill(fill, lots, inst)

    model = SimpleNamespace(
        on_fill=on_fill,
        on_funding=base.on_funding,
        on_period_end=base.on_period_end,
        sale_withholding=base.sale_withholding,
        on_liquidation=base.on_liquidation,
    )
    rig = Rig(_CheckedPlugin("p:closure", model), cash=160.0)  # pyright: ignore[reportArgumentType]
    long_a(rig)
    assert two_opens(rig, 5.0, 1.0) == ["close", "open", "open2"]
    assert calls == ["seed", "close", "open", "open2"]  # once per fill
    assert total_tax(rig) == pytest.approx(30.0, abs=1e-9)
    assert rig.pf.equity == pytest.approx(230.0, abs=1e-9)


class Exemption:
    """The first 50 of tax is exempt: state of its own, which a shallow copy would share."""

    def __init__(self) -> None:
        self.left = [50.0]
        self.calls: list[str] = []

    def take(self, fill: Fill, events: list[TaxEvent]) -> list[TaxEvent]:
        self.calls.append(fill.order_id)
        out: list[TaxEvent] = []
        for e in events:
            use = min(self.left[0], max(e.tax, 0.0))
            self.left[0] -= use
            out.append(replace(e, tax=e.tax - use))
        return out


class ExemptYearly(YearlyNetTax):
    def __init__(self) -> None:
        super().__init__(0.3, carry_forward_years=4)
        self.own = Exemption()

    def on_fill(self, fill: Fill, lots: LotBook, inst: Instrument) -> list[TaxEvent]:
        return self.own.take(fill, super().on_fill(fill, lots, inst))


class ExemptPerDisposal(PerDisposalTax):
    def __init__(self) -> None:
        super().__init__(0.3)
        self.own = Exemption()

    def on_fill(self, fill: Fill, lots: LotBook, inst: Instrument) -> list[TaxEvent]:
        return self.own.take(fill, super().on_fill(fill, lots, inst))


@pytest.mark.parametrize("cls", [ExemptYearly, ExemptPerDisposal])
def test_a_subclass_of_a_built_in_is_not_previewed(
    cls: type[ExemptYearly] | type[ExemptPerDisposal],
) -> None:
    tax = cls()
    rig = Rig(tax)
    long_a(rig)
    assert two_opens(rig, 5.0, 1.0) == ["close", "open", "open2"]
    assert tax.own.calls == ["seed", "close", "open", "open2"]
    assert total_tax(rig) == 0.0  # 30 of the 50 exemption, used once
    assert tax.own.left == [pytest.approx(20.0, abs=1e-9)]


def long_two_a(rig: Rig) -> None:
    """Long 2 A at 100 in one lot, all 200 of cash posted."""
    rig.apply([Fill("seed", "A", T0, Side.BUY, 2.0, 100.0, 0.0, 0.0, False)])


def test_previewing_a_partial_close_leaves_the_lot_to_be_taxed_later() -> None:
    # sell 1 of 2 @ 200: tax 31.2; open 1 B; a step later sell the other: 31.2 again
    rig = Rig(per_disposal(), cash=200.0)
    long_two_a(rig)
    rig.step(
        [order("half", "A", Side.SELL, 1.0), order("open", "B", Side.BUY, 1.0)], a_at_200(), 10.0
    )
    rig.apply([Fill("rest", "A", T1, Side.SELL, 1.0, 200.0, 0.0, 0.0, False)])
    assert total_tax(rig) == pytest.approx(62.4, abs=1e-9)


def test_previewing_perp_withholding_does_not_hold_it_twice() -> None:
    # 5% of the 200 sold is held, then released after the tax year ends (1 April)
    rig = Rig(per_disposal(perp_withholding_rate=0.05))
    long_a(rig)
    filled = two_opens(rig, 1.0, 1.0)
    assert filled == ["close", "open", "open2"]
    released = rig.taxing.model.on_period_end(datetime(2026, 5, 1, tzinfo=UTC))
    assert [(e.kind, e.tax) for e in released] == [
        ("withholding_released", pytest.approx(-10.0, abs=1e-9))
    ]


@pytest.mark.parametrize(("qty", "ok"), [(9.0, False), (8.0, True)])
def test_tax_the_walk_leaves_payable_is_taken_from_the_next_close(qty: float, ok: bool) -> None:
    # A's taker fee is 90%. Close A @ 200: 100 + 100 - 180 = 20; tax 31.2 takes 20, 11.2 waits.
    # Close C (margin 100): 100 - 11.2 = 88.8 for B @ 10. The broker has 100.
    rig = Rig(per_disposal(), cash=200.0, insts=[perp("A", 0.9), perp("B"), perp("C")])
    long_a(rig)
    rig.apply([Fill("seed2", "C", T0, Side.BUY, 1.0, 100.0, 0.0, 0.0, False)])
    rig.broker.submit(
        [
            order("closeA", "A", Side.SELL, 1.0),
            order("closeC", "C", Side.SELL, 1.0),
            order("open", "B", Side.BUY, qty),
        ]
    )
    bars = {s: Bar(s, T1, p, p, p, p, 1e9, 1e12) for s, p in (("A", 200), ("B", 10), ("C", 100))}
    fills = rig.broker.process(Step(T1, bars, []))
    rig.apply(fills)
    assert [f.order_id for f in fills] == ["closeA", "closeC", *(["open"] if ok else [])]
    assert rig.available == pytest.approx(88.8 - (80.0 if ok else 0.0), abs=1e-9)
