from datetime import UTC, datetime, timedelta
from typing import cast

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bt.core import tax as core_tax
from bt.core.errors import ConfigError, InvariantError, PortfolioError
from bt.core.tax import DeferredTaxModel, PerpTaxModel
from bt.core.types import Fill, Instrument, InstrumentKind, Side
from bt.costs import tax as costs_tax
from bt.costs.tax import (
    LotBook,
    NoTax,
    PerDisposalTax,
    TaxEvent,
    YearlyNetTax,
    _label_tax_year,  # pyright: ignore[reportPrivateUsage]
    load_tax_plugin,
)
from bt.portfolio.lots import FifoLotBook
from bt.portfolio.portfolio import Portfolio
from tests.support.tax_settings import per_disposal, yearly_net

TOL = 1e-9


def _inst(sym: str = "BTCUSDT", kind: InstrumentKind = InstrumentKind.SPOT) -> Instrument:
    lev = 1.0 if kind == InstrumentKind.SPOT else 5.0
    return Instrument(sym, sym, kind, sym[:-4], "USDT", 0.0, 0.001, 0.0, 0.01, 0.001, 0.001, lev)


def _fill(
    side: Side, qty: float, price: float, ts: datetime, sym: str = "BTCUSDT", fee: float = 0.0
) -> Fill:
    return Fill("o", sym, ts, side, qty, price, fee, 0.0, False)


def _d(*a: int) -> datetime:
    return datetime(*a, tzinfo=UTC)  # type: ignore[arg-type]


def _ev(events: list[TaxEvent], kind: str) -> TaxEvent:
    (e,) = [x for x in events if x.kind == kind]
    return e


def _setup() -> tuple[PerDisposalTax, FifoLotBook]:
    m, lots = per_disposal(), FifoLotBook()
    assert m.on_fill(_fill(Side.BUY, 1.0, 100.0, _d(2024, 5, 1)), lots, _inst()) == []
    assert m.on_fill(_fill(Side.BUY, 1.0, 150.0, _d(2024, 6, 1)), lots, _inst()) == []
    return m, lots


def test_effective_rate_and_reexports() -> None:
    assert per_disposal().effective_rate == pytest.approx(0.312, abs=1e-12)
    assert costs_tax.TaxEvent is core_tax.TaxEvent
    assert costs_tax.TaxModel is core_tax.TaxModel
    assert LotBook is core_tax.LotBook


def test_walkthrough_two_sells_and_release() -> None:
    m, lots = _setup()
    t1 = _d(2025, 1, 10)
    ev = m.on_fill(_fill(Side.SELL, 1.5, 140.0, t1), lots, _inst())
    assert [e.kind for e in ev] == ["disposal", "withheld"]
    assert ev[0].taxable_amount == pytest.approx(35.0, abs=TOL)
    assert ev[0].tax == pytest.approx(10.92, abs=TOL)
    assert ev[0].tax_year == 2024
    assert ev[1].tax_year == 2024
    assert ev[1].taxable_amount == pytest.approx(210.0, abs=TOL)
    assert ev[1].tax == pytest.approx(2.10, abs=TOL)

    t2 = _d(2025, 3, 31, 18, 29, 59)
    ev2 = m.on_fill(_fill(Side.SELL, 0.5, 120.0, t2), lots, _inst())
    assert len(ev2) == 2
    d = _ev(ev2, "disposal")
    assert d.taxable_amount == pytest.approx(-15.0, abs=TOL)
    assert d.tax == pytest.approx(0.0, abs=1e-12)
    assert _ev(ev2, "withheld").tax == pytest.approx(0.60, abs=TOL)
    assert ev[0].tax + d.tax == pytest.approx(10.92, abs=TOL)
    assert m.withheld_held() == pytest.approx(2.70, abs=TOL)

    assert m.on_period_end(t2) == []
    t3 = _d(2025, 3, 31, 18, 30, 0)
    (rel,) = m.on_period_end(t3)
    assert rel.kind == "withholding_released"
    assert rel.symbol == "BTCUSDT"
    assert rel.tax_year == 2024
    assert rel.tax == pytest.approx(-2.70, abs=TOL)
    assert rel.taxable_amount == pytest.approx(2.70, abs=TOL)
    assert rel.ts == t3
    assert m.on_period_end(t3) == []
    assert m.withheld_held() == pytest.approx(0.0, abs=1e-12)


def test_fy_split_and_release_order() -> None:
    m, lots = _setup()
    m.on_fill(_fill(Side.SELL, 1.0, 140.0, _d(2025, 1, 10)), lots, _inst())  # BTC FY2024
    eth = _inst("ETHUSDT")
    m.on_fill(_fill(Side.BUY, 1.0, 10.0, _d(2024, 5, 1), "ETHUSDT"), lots, eth)
    ts = _d(2025, 3, 31, 18, 30)
    ev = m.on_fill(_fill(Side.SELL, 1.0, 12.0, ts, "ETHUSDT"), lots, eth)
    assert _ev(ev, "disposal").tax == pytest.approx(0.624, abs=TOL)
    assert _ev(ev, "withheld").tax == pytest.approx(0.12, abs=TOL)
    assert _ev(ev, "disposal").tax_year == 2025
    rel = m.on_period_end(_d(2025, 4, 1))
    assert [(e.symbol, e.tax_year) for e in rel] == [("BTCUSDT", 2024)]
    assert m.withheld_held() == pytest.approx(0.12, abs=TOL)
    (r2,) = m.on_period_end(_d(2026, 3, 31, 18, 30))
    assert (r2.symbol, r2.tax_year) == ("ETHUSDT", 2025)
    assert r2.tax == pytest.approx(-0.12, abs=TOL)


def test_release_orders_by_fy_then_symbol() -> None:
    m, lots = per_disposal(), FifoLotBook()
    for sym in ("ETHUSDT", "BTCUSDT"):
        m.on_fill(_fill(Side.BUY, 1.0, 10.0, _d(2024, 5, 1), sym), lots, _inst(sym))
        m.on_fill(_fill(Side.SELL, 1.0, 10.0, _d(2024, 6, 1), sym), lots, _inst(sym))
    rel = m.on_period_end(_d(2026, 4, 2))
    assert [e.symbol for e in rel] == ["BTCUSDT", "ETHUSDT"]


def test_exact_boundary_zero_gain() -> None:
    m, lots = per_disposal(), FifoLotBook()
    m.on_fill(_fill(Side.BUY, 1.0, 100.0, _d(2024, 5, 1)), lots, _inst())
    ev = m.on_fill(_fill(Side.SELL, 1.0, 100.0, _d(2024, 6, 1)), lots, _inst())
    assert _ev(ev, "disposal").tax == pytest.approx(0.0, abs=1e-12)
    assert _ev(ev, "withheld").tax == pytest.approx(1.0, abs=TOL)


def _fee_setup(deductible: bool) -> list[TaxEvent]:
    m, lots = per_disposal(fees_deductible=deductible), FifoLotBook()
    m.on_fill(_fill(Side.BUY, 1.0, 100.0, _d(2024, 5, 1), fee=0.10), lots, _inst())
    m.on_fill(_fill(Side.BUY, 1.0, 150.0, _d(2024, 6, 1), fee=0.15), lots, _inst())
    if deductible:
        assert [u for _, u, _ in lots.lots("BTCUSDT")] == pytest.approx([100.1, 150.15], abs=TOL)
    return m.on_fill(_fill(Side.SELL, 1.5, 140.0, _d(2025, 1, 10), fee=0.21), lots, _inst())


def test_fees_deductible() -> None:
    ev = _fee_setup(True)
    d = _ev(ev, "disposal")
    assert d.taxable_amount == pytest.approx(34.615, abs=TOL)
    assert d.tax == pytest.approx(10.79988, abs=TOL)
    assert _ev(ev, "withheld").tax == pytest.approx(2.10, abs=TOL)


def test_fees_not_deductible() -> None:
    ev = _fee_setup(False)
    assert _ev(ev, "disposal").tax == pytest.approx(10.92, abs=TOL)
    assert _ev(ev, "withheld").tax == pytest.approx(2.10, abs=TOL)


def test_sale_withholding_pure() -> None:
    m, lots = _setup()
    before = lots.lots("BTCUSDT")
    assert m.sale_withholding("BTCUSDT", 1.5, 140.0, 0.0, lots) == pytest.approx(13.02, abs=TOL)
    assert m.sale_withholding("BTCUSDT", 0.5, 140.0, 0.0, lots, skip_qty=1.0) == pytest.approx(
        0.70, abs=TOL
    )
    assert lots.lots("BTCUSDT") == before
    assert m.withheld_held() == pytest.approx(0.0, abs=1e-12)


def test_report_currency_display_values() -> None:
    assert pytest.approx(928.20, abs=1e-9) == 10.92 * 85
    assert pytest.approx(229.50, abs=1e-9) == 2.70 * 85


_OP = st.tuples(
    st.booleans(),  # buy?
    st.floats(0.01, 5.0),  # qty
    st.floats(1.0, 500.0),  # price
    st.floats(0.0, 0.01),  # fee rate on notional
    st.integers(0, 120),  # days since previous op (spans several fiscal years)
)


@given(st.lists(_OP, max_size=30), st.booleans())
def test_property_independent_expectations(
    ops: list[tuple[bool, float, float, float, int]], deductible: bool
) -> None:
    m, lots = per_disposal(fees_deductible=deductible), FifoLotBook()
    ts = _d(2024, 5, 1)
    expected_tax = 0.0
    actual_tax = 0.0
    for is_buy, qty, price, fee_rate, days in ops:
        ts = ts + timedelta(days=days)
        fee = fee_rate * qty * price
        if is_buy:
            m.on_fill(_fill(Side.BUY, qty, price, ts, fee=fee), lots, _inst())
            continue
        held = lots.qty("BTCUSDT")
        if held <= 0.0:
            continue
        q = min(qty, held)
        fee = fee_rate * q * price
        # independent expectation, from the lot book before the sale
        gain = q * price - (fee if deductible else 0.0) - lots.peek_cost("BTCUSDT", q)
        want_tax = 0.312 * max(gain, 0.0)
        want_tds = 0.01 * q * price  # on gross consideration
        w = m.sale_withholding("BTCUSDT", q, price, fee, lots)
        assert w == pytest.approx(want_tax + want_tds, abs=TOL)
        ev = m.on_fill(_fill(Side.SELL, q, price, ts, fee=fee), lots, _inst())
        assert sum(e.tax for e in ev) == pytest.approx(w, abs=TOL)
        assert _ev(ev, "disposal").tax == pytest.approx(want_tax, abs=TOL)
        assert _ev(ev, "withheld").tax == pytest.approx(want_tds, abs=TOL)
        expected_tax += want_tax
        actual_tax += _ev(ev, "disposal").tax
    assert actual_tax == pytest.approx(expected_tax, abs=TOL)


def test_loss_then_gain_gain_taxed_in_full() -> None:
    # buy 1 @100, buy 1 @200. Sell 1 @80: cost 100, gain -20, tax 0.
    # Sell 1 @250: cost 200, gain +50, tax 0.312*50 = 15.6 (the -20 is not set off).
    m, lots = per_disposal(), FifoLotBook()
    m.on_fill(_fill(Side.BUY, 1.0, 100.0, _d(2024, 5, 1)), lots, _inst())
    m.on_fill(_fill(Side.BUY, 1.0, 200.0, _d(2024, 5, 2)), lots, _inst())
    e1 = m.on_fill(_fill(Side.SELL, 1.0, 80.0, _d(2024, 6, 1)), lots, _inst())
    assert _ev(e1, "disposal").taxable_amount == pytest.approx(-20.0, abs=TOL)
    assert _ev(e1, "disposal").tax == pytest.approx(0.0, abs=1e-12)
    e2 = m.on_fill(_fill(Side.SELL, 1.0, 250.0, _d(2024, 7, 1)), lots, _inst())
    assert _ev(e2, "disposal").taxable_amount == pytest.approx(50.0, abs=TOL)
    assert _ev(e2, "disposal").tax == pytest.approx(15.6, abs=TOL)
    assert _ev(e2, "withheld").tax == pytest.approx(2.5, abs=TOL)  # 0.01 * 250


@pytest.mark.parametrize(
    ("price", "fee"),
    [
        (float("nan"), 0.0),
        (-5.0, 0.0),
        (0.0, 0.0),
        (float("inf"), 0.0),
        (100.0, float("nan")),
        (100.0, -0.1),
    ],
)
@pytest.mark.parametrize("deductible", [False, True])
def test_sale_withholding_rejects_bad_price_fee(price: float, fee: float, deductible: bool) -> None:
    m, lots = _setup()
    m = per_disposal(fees_deductible=deductible)
    with pytest.raises(InvariantError):
        m.sale_withholding("BTCUSDT", 1.0, price, fee, lots)


def test_on_fill_rejects_negative_fee() -> None:
    m, lots = per_disposal(), FifoLotBook()
    with pytest.raises(InvariantError):
        m.on_fill(_fill(Side.BUY, 1.0, 100.0, _d(2024, 5, 1), fee=-0.1), lots, _inst())
    assert lots.qty("BTCUSDT") == pytest.approx(0.0, abs=1e-12)


def test_perp_fill_never_touches_the_spot_lot_book() -> None:
    m, lots = per_disposal(), FifoLotBook()
    perp = _inst(kind=InstrumentKind.PERP)
    assert m.on_fill(_fill(Side.BUY, 1.0, 100.0, _d(2024, 5, 1)), lots, perp) == []
    assert lots.qty("BTCUSDT") == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rate": 1.0},
        {"surcharge": -0.1},
        {"withholding_rate": float("nan")},
        {"rate": float("inf")},
    ],
)
def test_bad_constructor(kwargs: dict[str, float]) -> None:
    with pytest.raises(ConfigError):
        per_disposal(**kwargs)  # pyright: ignore[reportArgumentType]


def test_no_tax_inert() -> None:
    lots = FifoLotBook()
    lots.add("BTCUSDT", 1.0, 100.0, _d(2024, 5, 1))
    n = NoTax()
    assert n.on_fill(_fill(Side.SELL, 1.0, 150.0, _d(2024, 6, 1)), lots, _inst()) == []
    assert n.on_funding("BTCUSDT", _d(2024, 6, 1), 1.0) == []
    assert n.on_period_end(_d(2030, 1, 1)) == []
    assert n.sale_withholding("BTCUSDT", 1.0, 150.0, 0.0, lots) == pytest.approx(0.0, abs=1e-12)
    assert lots.lots("BTCUSDT") == ((1.0, 100.0, _d(2024, 5, 1)),)


def test_fifo_satisfies_lotbook() -> None:
    book: LotBook = FifoLotBook()
    assert book.qty("X") == pytest.approx(0.0, abs=1e-12)


# --- plugin loader ----------------------------------------------------------------------
_MOD = "tests.support.tax_plugin"


def test_load_tax_plugin_builds_a_fresh_model_each_time() -> None:
    a = load_tax_plugin(f"{_MOD}:flat_tax", {"rate": 0.1})
    b = load_tax_plugin(f"{_MOD}:flat_tax", {"rate": 0.1})
    assert a is not b
    assert a.on_period_end(datetime(2024, 1, 1, tzinfo=UTC)) == []


@pytest.mark.parametrize(
    ("target", "params"),
    [
        ("no-colon", {}),
        (f"{_MOD}:", {}),
        ("tests.support.no_such_module:f", {}),
        (f"{_MOD}:no_such_attr", {}),
        (f"{_MOD}:NOT_CALLABLE", {}),
        (f"{_MOD}:broken_factory", {}),
        (f"{_MOD}:flat_tax", {"wrong_kw": 1}),
        (f"{_MOD}:flat_tax", {"rate": 5.0}),
        (f"{_MOD}:not_a_model", {}),
    ],
)
def test_load_tax_plugin_failures_are_config_errors(target: str, params: dict[str, object]) -> None:
    with pytest.raises(ConfigError, match="tax plugin"):
        load_tax_plugin(target, params)


@pytest.mark.parametrize(
    "mode",
    ["not_list", "not_event", "neg_disposal", "pos_release", "nan_event", "bool_fy", "str_fy"],
)
def test_plugin_bad_event_output_names_the_target(mode: str) -> None:
    target = f"{_MOD}:bad_tax"
    model = load_tax_plugin(target, {"mode": mode})
    with pytest.raises(ConfigError, match=target):
        model.on_fill(_fill(Side.BUY, 1.0, 100.0, _d(2024, 1, 2)), FifoLotBook(), _inst())


@pytest.mark.parametrize("mode", ["nan_withholding", "neg_withholding", "inf_withholding"])
def test_plugin_bad_withholding_names_the_target(mode: str) -> None:
    target = f"{_MOD}:bad_tax"
    model = load_tax_plugin(target, {"mode": mode})
    with pytest.raises(ConfigError, match=target):
        model.sale_withholding("BTCUSDT", 1.0, 100.0, 0.0, FifoLotBook())


# --- perp (T095) --------------------------------------------------------------------------
PERP = "AAAUSDT-PERP"


def _pinst() -> Instrument:
    return Instrument(
        PERP,
        "AAAUSDT",
        InstrumentKind.PERP,
        "AAA",
        "USDT",
        0.0,
        0.001,
        0.0,
        0.01,
        0.0,
        0.0,
        20.0,
        0.05,
    )


def _pf(side: Side, qty: float, price: float, day: int = 1, fee: float = 0.0) -> Fill:
    return Fill("o", PERP, _d(2024, 3, day), side, qty, price, fee, 0.0, False)


def _fills(m: PerDisposalTax, *fills: Fill) -> list[TaxEvent]:
    out: list[TaxEvent] = []
    lots = FifoLotBook()
    for f in fills:
        out += m.on_fill(f, lots, _pinst())
    return out


def test_perp_open_and_add_make_no_event_and_close_is_one_disposal() -> None:
    m = per_disposal(withholding_rate=0.0)
    assert _fills(m, _pf(Side.BUY, 1.0, 100.0), _pf(Side.BUY, 1.0, 110.0)) == []
    (e,) = m.on_fill(_pf(Side.SELL, 2.0, 120.0, 2), FifoLotBook(), _pinst())
    assert e.kind == "disposal"
    assert e.taxable_amount == pytest.approx(20.0 + 10.0, abs=TOL)  # FIFO: lots 100 and 110
    assert e.tax == pytest.approx(0.312 * 30.0, abs=TOL)
    assert e.tax_year == 2023


def test_perp_short_gain_sign_and_loss_pays_nothing() -> None:
    m = per_disposal()
    _fills(m, _pf(Side.SELL, 2.0, 110.0))
    (e,) = m.on_fill(_pf(Side.BUY, 2.0, 100.0, 2), FifoLotBook(), _pinst())
    assert e.taxable_amount == pytest.approx(20.0, abs=TOL)
    assert e.tax == pytest.approx(6.24, abs=TOL)
    _fills(m, _pf(Side.SELL, 1.0, 100.0, 3))
    (loss,) = m.on_fill(_pf(Side.BUY, 1.0, 130.0, 4), FifoLotBook(), _pinst())
    assert loss.taxable_amount == pytest.approx(-30.0, abs=TOL)
    assert loss.tax == pytest.approx(0.0, abs=1e-12)
    _fills(m, _pf(Side.SELL, 1.0, 100.0, 5))
    (nxt,) = m.on_fill(_pf(Side.BUY, 1.0, 90.0, 6), FifoLotBook(), _pinst())
    assert nxt.tax == pytest.approx(0.312 * 10.0, abs=TOL)  # the loss was not carried


def test_perp_flip_is_one_disposal_on_the_closing_part_then_opens_the_rest() -> None:
    m = per_disposal()
    _fills(m, _pf(Side.BUY, 1.0, 100.0))
    (e,) = m.on_fill(_pf(Side.SELL, 3.0, 105.0, 2), FifoLotBook(), _pinst())
    assert e.taxable_amount == pytest.approx(5.0, abs=TOL)
    (close,) = m.on_fill(_pf(Side.BUY, 2.0, 100.0, 3), FifoLotBook(), _pinst())
    assert close.taxable_amount == pytest.approx(10.0, abs=TOL)  # the short 2 @105
    assert close.tax == pytest.approx(3.12, abs=TOL)


def test_perp_fees_deductible_flip_deducts_only_the_closing_share() -> None:
    m = per_disposal(fees_deductible=True)
    _fills(m, _pf(Side.BUY, 1.0, 100.0))
    (e,) = m.on_fill(_pf(Side.SELL, 3.0, 105.0, 2, fee=0.315), FifoLotBook(), _pinst())
    assert e.taxable_amount == pytest.approx(5.0 - 0.105, abs=TOL)
    assert e.tax == pytest.approx(0.312 * (5.0 - 0.105), abs=TOL)


def test_perp_tds_on_closing_notional_held_and_released_at_fy_end() -> None:
    m = per_disposal(
        withholding_rate=0.5, perp_withholding_rate=0.01
    )  # withholding_rate never applies to perps
    _fills(m, _pf(Side.BUY, 1.0, 100.0))
    ev = m.on_fill(_pf(Side.SELL, 3.0, 105.0, 2), FifoLotBook(), _pinst())
    assert [e.kind for e in ev] == ["disposal", "withheld"]
    assert ev[1].taxable_amount == pytest.approx(105.0, abs=TOL)  # the closing 1 unit only
    assert ev[1].tax == pytest.approx(1.05, abs=TOL)
    assert m.withheld_held() == pytest.approx(1.05, abs=TOL)
    assert m.on_period_end(_d(2024, 3, 31)) == []
    (rel,) = m.on_period_end(_d(2024, 4, 1))
    assert (rel.kind, rel.tax_year) == ("withholding_released", 2023)
    assert rel.tax == pytest.approx(-1.05, abs=TOL)


def test_perp_default_has_no_tds() -> None:
    m = per_disposal()
    _fills(m, _pf(Side.BUY, 1.0, 100.0))
    ev = m.on_fill(_pf(Side.SELL, 1.0, 110.0, 2), FifoLotBook(), _pinst())
    assert [e.kind for e in ev] == ["disposal"]
    assert m.withheld_held() == pytest.approx(0.0, abs=1e-12)


def test_perp_funding_received_is_taxed_paid_is_not() -> None:
    m = per_disposal()
    assert m.on_funding(PERP, _d(2024, 3, 15), -0.01) == []
    assert m.on_funding(PERP, _d(2024, 3, 15), 0.0) == []
    (e,) = m.on_funding(PERP, _d(2024, 3, 16), 0.02)
    assert (e.kind, e.symbol, e.tax_year) == ("funding", PERP, 2023)
    assert e.taxable_amount == pytest.approx(0.02, abs=TOL)
    assert e.tax == pytest.approx(0.00624, abs=TOL)


def test_perp_funding_not_taxable_gives_no_events() -> None:
    m = per_disposal(funding_taxable=False)
    assert m.on_funding(PERP, _d(2024, 3, 16), 0.02) == []
    assert m.on_funding(PERP, _d(2024, 3, 16), -0.02) == []


def test_perp_liquidation_is_a_loss_disposal_and_clears_the_lots() -> None:
    m = per_disposal(perp_withholding_rate=0.01)
    _fills(m, _pf(Side.BUY, 1.0, 100.0))
    ev = m.on_liquidation(PERP, _d(2024, 3, 18), 1.0, 50.0)
    assert [e.kind for e in ev] == ["disposal", "withheld"]
    assert ev[0].taxable_amount == pytest.approx(-50.0, abs=TOL)
    assert ev[0].tax == pytest.approx(0.0, abs=1e-12)
    assert ev[1].tax == pytest.approx(0.5, abs=TOL)
    assert m.on_liquidation(PERP, _d(2024, 3, 18), 1.0, 50.0) == []  # nothing left
    # the book is empty, so an opposite fill opens a fresh lot instead of closing
    assert _fills(m, _pf(Side.SELL, 1.0, 60.0, 19)) == []
    e = m.on_fill(_pf(Side.BUY, 1.0, 55.0, 20), FifoLotBook(), _pinst())[0]
    assert e.taxable_amount == pytest.approx(5.0, abs=TOL)


def test_perp_liquidation_of_a_short_that_gained_can_be_taxed_only_when_positive() -> None:
    m = per_disposal()
    _fills(m, _pf(Side.SELL, 1.0, 100.0))
    (e,) = m.on_liquidation(PERP, _d(2024, 3, 18), -1.0, 150.0)
    assert e.taxable_amount == pytest.approx(-50.0, abs=TOL)
    assert e.tax == pytest.approx(0.0, abs=1e-12)


def test_perp_liquidation_rejects_a_bad_price() -> None:
    with pytest.raises(InvariantError):
        per_disposal().on_liquidation(PERP, _d(2024, 3, 18), 1.0, float("nan"))
    with pytest.raises(InvariantError):
        per_disposal().on_liquidation(PERP, _d(2024, 3, 18), 1.0, -1.0)


def test_perp_withholding_is_on_the_closing_quantity_only() -> None:
    m = per_disposal(perp_withholding_rate=0.01)
    lots = FifoLotBook()
    _fills(m, _pf(Side.BUY, 1.0, 100.0))
    # SELL 3 @105 against a long 1: the broker asks about the closing 1 unit
    w = m.sale_withholding(PERP, 1.0, 105.0, 0.0, lots)
    assert w == pytest.approx(0.312 * 5.0 + 0.01 * 105.0, abs=TOL)


def test_perp_withholding_skips_closed_lots_and_beyond_the_book_has_zero_gain() -> None:
    m = per_disposal(perp_withholding_rate=0.01)
    lots = FifoLotBook()
    _fills(m, _pf(Side.BUY, 1.0, 100.0), _pf(Side.BUY, 1.0, 80.0))
    # skip the first lot (already being closed this step): second lot 80 -> gain 20
    assert m.sale_withholding(PERP, 1.0, 100.0, 0.0, lots, 1.0) == pytest.approx(
        0.312 * 20.0 + 1.0, abs=TOL
    )
    # 3 units against a book of 2: the third contributes no gain
    assert m.sale_withholding(PERP, 3.0, 110.0, 0.0, lots) == pytest.approx(
        0.312 * (10.0 + 30.0) + 0.01 * 330.0, abs=TOL
    )
    # a loss withholds only the withholding
    assert m.sale_withholding(PERP, 1.0, 50.0, 0.0, lots) == pytest.approx(0.5, abs=TOL)


def test_perp_withholding_deducts_fees_and_a_short_book_gains_on_a_fall() -> None:
    m = per_disposal(fees_deductible=True)
    lots = FifoLotBook()
    _fills(m, _pf(Side.SELL, 2.0, 110.0))
    assert m.sale_withholding(PERP, 2.0, 100.0, 1.0, lots) == pytest.approx(
        0.312 * (20.0 - 1.0), abs=TOL
    )


def test_withholding_on_a_symbol_with_no_lots_still_raises_for_spot() -> None:
    m = per_disposal(perp_withholding_rate=0.01)
    with pytest.raises(PortfolioError):
        m.sale_withholding("BTCUSDT", 1.0, 100.0, 0.0, FifoLotBook())
    _fills(m, _pf(Side.BUY, 1.0, 100.0))  # a perp symbol is known from its fills' instrument
    assert m.sale_withholding(PERP, 1.0, 100.0, 0.0, FifoLotBook()) == pytest.approx(1.0, abs=TOL)


def test_spot_withholding_and_events_unchanged_by_the_perp_book() -> None:
    m, lots = _setup()
    _fills(m, _pf(Side.BUY, 1.0, 100.0))
    assert m.sale_withholding("BTCUSDT", 1.5, 140.0, 0.0, lots) == pytest.approx(13.02, abs=TOL)


def test_no_tax_on_liquidation_is_empty() -> None:
    assert NoTax().on_liquidation(PERP, _d(2024, 3, 18), 1.0, 50.0) == []


def test_perp_tax_model_protocol() -> None:
    assert isinstance(per_disposal(), core_tax.PerpTaxModel)
    assert isinstance(NoTax(), core_tax.PerpTaxModel)


@pytest.mark.parametrize("bad", [-0.1, 1.0, float("nan")])
def test_bad_perp_withholding_rate(bad: float) -> None:
    with pytest.raises(ConfigError):
        per_disposal(perp_withholding_rate=bad)


def test_plugin_on_liquidation_is_validated_like_on_fill() -> None:
    ok = cast("PerpTaxModel", load_tax_plugin(f"{_MOD}:flat_tax", {"rate": 0.1}))
    assert ok.on_liquidation(PERP, _d(2024, 3, 18), 1.0, 50.0) == []
    for mode in ("neg_disposal", "not_list"):
        bad = cast("PerpTaxModel", load_tax_plugin(f"{_MOD}:bad_tax", {"mode": mode}))
        with pytest.raises(ConfigError, match=f"{_MOD}:bad_tax"):
            bad.on_liquidation(PERP, _d(2024, 3, 18), 1.0, 50.0)


def test_plugin_without_on_liquidation_is_refused_for_perps_only() -> None:
    target = f"{_MOD}:flat_tax_no_liquidation"
    model = load_tax_plugin(target, {"rate": 0.1})  # fine on spot
    with pytest.raises(ConfigError, match=target):
        costs_tax._check_perp_plugin(model)  # pyright: ignore[reportPrivateUsage]
    ok = load_tax_plugin(f"{_MOD}:flat_tax", {"rate": 0.1})
    costs_tax._check_perp_plugin(ok)  # pyright: ignore[reportPrivateUsage]
    costs_tax._check_perp_plugin(per_disposal())  # pyright: ignore[reportPrivateUsage]
    costs_tax._check_perp_plugin(NoTax())  # pyright: ignore[reportPrivateUsage]


# --- YearlyNetTax: perp P&L netted per fiscal year, spot as per_disposal -------------------

_PERP = _inst("AAAUSDT-PERP", InstrumentKind.PERP)
_SYM = "AAAUSDT-PERP"


def _perp_trip(m: YearlyNetTax, ts: datetime, gain: float, fee: float = 0.0) -> list[TaxEvent]:
    """Open a long 1 at 1000 and close it at 1000 + gain on `ts` (the whole fee on the close)."""
    lots = FifoLotBook()
    out = m.on_fill(_fill(Side.BUY, 1.0, 1000.0, ts, _SYM), lots, _PERP)
    return out + m.on_fill(_fill(Side.SELL, 1.0, 1000.0 + gain, ts, _SYM, fee), lots, _PERP)


def _accrued(events: list[TaxEvent]) -> float:
    assert all(e.kind == "business_accrual" and e.symbol == "PERP" for e in events)
    return sum(e.tax for e in events)


def _total(events: list[TaxEvent]) -> float:
    return sum(e.tax for e in events)


def test_spec_business_carry_forward_across_years() -> None:
    m = yearly_net()
    assert m.effective_rate == pytest.approx(0.312, abs=1e-12)
    assert isinstance(m, PerpTaxModel)
    # FY2023 (2023-24) net -100: no tax.
    assert _accrued(_perp_trip(m, _d(2023, 6, 1), -100.0)) == pytest.approx(0.0, abs=TOL)
    assert m.on_period_end(_d(2024, 4, 1)) == []
    # FY2024 net +250 against the carried 100: 0.312 * 150.
    ev = _perp_trip(m, _d(2024, 6, 1), 250.0)
    assert {e.tax_year for e in ev} == {2024}
    assert _accrued(ev) == pytest.approx(46.80, abs=TOL)
    m.on_period_end(_d(2025, 4, 1))
    # FY2025 net +80, the carry is used up.
    assert _accrued(_perp_trip(m, _d(2025, 6, 1), 80.0)) == pytest.approx(24.96, abs=TOL)


def test_spec_business_loss_inside_a_year_releases_accrued_tax() -> None:
    m = yearly_net()
    first = _perp_trip(m, _d(2024, 6, 1), 100.0)
    second = _perp_trip(m, _d(2024, 6, 2), -40.0)
    assert _accrued(first) == pytest.approx(31.20, abs=TOL)
    assert _accrued(second) == pytest.approx(-12.48, abs=TOL)
    assert second[-1].tax == pytest.approx(-12.48, abs=TOL)
    assert second[-1].taxable_amount == pytest.approx(-40.0, abs=TOL)
    assert _total(first + second) == pytest.approx(18.72, abs=TOL)


def test_spec_business_losses_expire_after_four_years() -> None:
    m = yearly_net()
    _perp_trip(m, _d(2019, 6, 1), -100.0)  # FY2019, usable through FY2023
    ev = _perp_trip(m, _d(2024, 6, 1), 100.0)
    assert _accrued(ev) == pytest.approx(31.20, abs=TOL)
    # The same loss is still usable in FY2023.
    m2 = yearly_net()
    _perp_trip(m2, _d(2019, 6, 1), -100.0)
    assert _accrued(_perp_trip(m2, _d(2023, 6, 1), 100.0)) == pytest.approx(0.0, abs=TOL)
    # carry_forward_years = 0 carries nothing; a late event of a closed year is still netted.
    m0 = yearly_net(carry_forward_years=0)
    _perp_trip(m0, _d(2023, 6, 1), -100.0)
    assert _accrued(_perp_trip(m0, _d(2024, 6, 1), 100.0)) == pytest.approx(31.20, abs=TOL)


def test_spec_business_losses_used_oldest_first() -> None:
    m = yearly_net()
    _perp_trip(m, _d(2019, 6, 1), -30.0)  # FY2019, expires after FY2023
    _perp_trip(m, _d(2021, 6, 1), -30.0)  # FY2021
    # FY2022 +40 uses all of 2019's 30 and 10 of 2021's.
    assert _accrued(_perp_trip(m, _d(2022, 6, 1), 40.0)) == pytest.approx(0.0, abs=TOL)
    # FY2024: 2019 expired, 2021 has 20 left.
    assert _accrued(_perp_trip(m, _d(2024, 6, 1), 50.0)) == pytest.approx(0.312 * 30, abs=TOL)


def test_spec_business_spot_taxed_as_vda_and_perp_loss_does_not_offset() -> None:
    m, lots = yearly_net(), FifoLotBook()
    spot = _inst()
    t = _d(2024, 6, 1)
    assert m.on_fill(_fill(Side.BUY, 1.0, 100.0, t), lots, spot) == []
    ev = m.on_fill(_fill(Side.SELL, 1.0, 150.0, t), lots, spot)
    assert [e.kind for e in ev] == ["disposal", "withheld"]
    assert ev[0].taxable_amount == pytest.approx(50.0, abs=TOL)
    assert ev[0].tax == pytest.approx(15.60, abs=TOL)
    assert ev[1].tax == pytest.approx(1.50, abs=TOL)  # withholding_rate 0.01 on the 150 sale
    perp = _perp_trip(m, t, -50.0)
    assert _accrued(perp) == pytest.approx(0.0, abs=TOL)
    # The perp loss is carried; the next year's perp profit uses it, not the spot gain.
    assert _accrued(_perp_trip(m, _d(2025, 6, 1), 50.0)) == pytest.approx(0.0, abs=TOL)
    # And a spot loss never offsets perp profit.
    m2, lots2 = yearly_net(), FifoLotBook()
    m2.on_fill(_fill(Side.BUY, 1.0, 100.0, t), lots2, spot)
    loss = m2.on_fill(_fill(Side.SELL, 1.0, 50.0, t), lots2, spot)
    assert loss[0].tax == pytest.approx(0.0, abs=TOL)
    assert _accrued(_perp_trip(m2, t, 50.0)) == pytest.approx(15.60, abs=TOL)


def test_spec_business_funding_and_fees_enter_the_net() -> None:
    m = yearly_net()
    t = _d(2024, 6, 1)
    lots = FifoLotBook()
    ev = m.on_fill(_fill(Side.BUY, 1.0, 100.0, t, _SYM, 0.5), lots, _PERP)  # fee 0.5
    ev += m.on_funding(_SYM, t, 10.0)  # received
    ev += m.on_funding(_SYM, t, -4.0)  # paid
    ev += m.on_fill(_fill(Side.SELL, 1.0, 120.0, t, _SYM, 0.5), lots, _PERP)  # gain 20, fee 0.5
    assert [e.kind for e in ev] == ["business_accrual"] * 4
    assert sum(e.taxable_amount for e in ev) == pytest.approx(25.0, abs=TOL)  # 20+10-4-1
    assert _total(ev) == pytest.approx(7.80, abs=TOL)
    # Every event is attributed to the FY of its ts.
    assert {e.tax_year for e in ev} == {2024}


def test_spec_business_liquidation_and_flip_and_no_perp_tds() -> None:
    m = yearly_net()
    t = _d(2024, 6, 1)
    lots = FifoLotBook()
    # A short 2 @110 is flipped by a buy of 3 @100: gain 20, opens a long 1.
    m.on_fill(_fill(Side.SELL, 2.0, 110.0, t, _SYM), lots, _PERP)
    ev = m.on_fill(_fill(Side.BUY, 3.0, 100.0, t, _SYM), lots, _PERP)
    assert ev[0].taxable_amount == pytest.approx(20.0, abs=TOL)
    # A liquidation of the long 1 at 40 loses 60: net 20 - 60 = -40, tax back to 0.
    liq = m.on_liquidation(_SYM, t, 1.0, 40.0)
    assert liq[0].taxable_amount == pytest.approx(-60.0, abs=TOL)
    assert liq[0].tax == pytest.approx(-0.312 * 20.0, abs=TOL)
    assert m.on_liquidation(_SYM, t, 1.0, 40.0) == []  # flat now
    with pytest.raises(InvariantError):
        m.on_liquidation(_SYM, t, 1.0, -1.0)
    # No perp withholding, and the spot withholding machinery is untouched.
    assert m.sale_withholding(_SYM, 1.0, 100.0, 0.0, lots) == pytest.approx(0.0, abs=1e-12)
    assert m.withheld_held() == pytest.approx(0.0, abs=1e-12)


def test_spec_business_validation() -> None:
    with pytest.raises(ConfigError):
        yearly_net(rate=1.0)
    with pytest.raises(ConfigError):
        yearly_net(surcharge=-0.1)
    with pytest.raises(ConfigError):
        yearly_net(withholding_rate=1.0)
    for years in (-1, True, 1.5):
        with pytest.raises(ConfigError):
            yearly_net(carry_forward_years=years)  # type: ignore[arg-type]


def test_business_accrual_in_checked_plugin_and_portfolio() -> None:
    class Accruer:
        def __init__(self, tax: float) -> None:
            self.tax = tax

        def on_fill(self, fill: Fill, lots: LotBook, inst: Instrument) -> list[TaxEvent]:
            return [TaxEvent(fill.ts, "PERP", "business_accrual", 1.0, self.tax, 2024)]

        def on_funding(self, symbol: str, ts: datetime, amount: float) -> list[TaxEvent]:
            return []

        def on_period_end(self, ts: datetime) -> list[TaxEvent]:
            return []

        def sale_withholding(
            self,
            symbol: str,
            qty: float,
            price: float,
            fee: float,
            lots: LotBook,
            skip_qty: float = 0.0,
        ) -> float:
            return 0.0

    for tax in (5.0, -5.0):
        checked = costs_tax._CheckedPlugin("x:y", Accruer(tax))  # pyright: ignore[reportPrivateUsage]
        (e,) = checked.on_fill(_fill(Side.BUY, 1.0, 100.0, _d(2024, 6, 1)), FifoLotBook(), _inst())
        assert e.tax == tax


def test_spec_business_uses_average_entry_like_the_portfolio() -> None:
    # Repro: buy 10 @100 then 10 @1000 (average 550), sell 10 @550 -> P&L 0, no crash.
    inst = _PERP
    t = _d(2024, 6, 1)
    m, pf, lots = (
        yearly_net(),
        Portfolio(1100.0, [inst], margin_leverage=10.0),
        FifoLotBook(),
    )
    events: list[TaxEvent] = []
    for side, qty, price in ((Side.BUY, 10.0, 100.0), (Side.BUY, 10.0, 1000.0)):
        f = _fill(side, qty, price, t, _SYM)
        pf.apply_fill(f)
        events += m.on_fill(f, lots, inst)
    f = _fill(Side.SELL, 10.0, 550.0, t, _SYM)
    pf.apply_fill(f)
    events += m.on_fill(f, lots, inst)
    assert sum(e.tax for e in events) == pytest.approx(0.0, abs=TOL)
    assert sum(e.taxable_amount for e in events) == pytest.approx(0.0, abs=TOL)


def test_spec_business_partial_close_accrues_tax_on_wallet_pnl() -> None:
    inst = _PERP
    t = _d(2024, 6, 1)
    m, pf, lots = (
        yearly_net(),
        Portfolio(10_000.0, [inst], margin_leverage=5.0),
        FifoLotBook(),
    )
    events: list[TaxEvent] = []
    cash0 = pf.cash
    for side, qty, price in (
        (Side.BUY, 2.0, 100.0),
        (Side.BUY, 2.0, 200.0),  # average 150
        (Side.SELL, 1.0, 180.0),  # partial: (180 - 150) * 1 = 30
    ):
        f = _fill(side, qty, price, t, _SYM)
        pf.apply_fill(f)
        events += m.on_fill(f, lots, inst)
    assert pf.cash - cash0 == pytest.approx(30.0, abs=TOL)
    assert sum(e.tax for e in events) == pytest.approx(0.312 * 30.0, abs=TOL)
    # a further partial close of the remaining 3 @150 average: 2 sold @100 loses 100
    f = _fill(Side.SELL, 2.0, 100.0, t, _SYM)
    pf.apply_fill(f)
    events += m.on_fill(f, lots, inst)
    assert sum(e.taxable_amount for e in events) == pytest.approx(30.0 - 100.0, abs=TOL)


# --- deferred_tax: tax due if every open position were closed now (T105) ----------------------


def _open_perp(
    m: YearlyNetTax | PerDisposalTax, sym: str, qty: float, price: float, ts: datetime
) -> None:
    side = Side.BUY if qty > 0 else Side.SELL
    m.on_fill(_fill(side, abs(qty), price, ts, sym), FifoLotBook(), _inst(sym, InstrumentKind.PERP))


def test_deferred_no_tax_is_zero() -> None:
    assert NoTax().deferred_tax({"BTCUSDT": (1.0, 100.0)}, FifoLotBook()) == pytest.approx(
        0.0, abs=1e-12
    )


def test_deferred_vda_spot_gain_and_no_offset_across_symbols() -> None:
    m, lots = per_disposal(), FifoLotBook()
    t = _d(2024, 6, 1)
    m.on_fill(_fill(Side.BUY, 2.0, 100.0, t, "AAAUSDT"), lots, _inst("AAAUSDT"))
    m.on_fill(_fill(Side.BUY, 1.0, 100.0, t, "BBBUSDT"), lots, _inst("BBBUSDT"))
    # A: 2 x (150 - 100) = +100, B: 1 x (60 - 100) = -40: tax only on A, 31.2.
    got = m.deferred_tax({"AAAUSDT": (2.0, 150.0), "BBBUSDT": (1.0, 60.0)}, lots)
    assert got == pytest.approx(31.2, abs=TOL)
    assert lots.qty("AAAUSDT") == pytest.approx(2.0, abs=1e-12)  # nothing mutated
    assert lots.qty("BBBUSDT") == pytest.approx(1.0, abs=1e-12)
    assert m.withheld_held() == pytest.approx(0.0, abs=1e-12)


def test_deferred_vda_spot_uses_fifo_cost_of_the_held_quantity() -> None:
    m, lots = _setup()  # lots 1 @100 then 1 @150
    got = m.deferred_tax({"BTCUSDT": (1.0, 160.0)}, lots)
    assert got == pytest.approx(0.312 * 60.0, abs=TOL)  # the oldest lot is the one closed


def test_deferred_vda_perp_short_gain() -> None:
    m = per_disposal()
    _open_perp(m, _SYM, -1.0, 110.0, _d(2024, 6, 1))
    assert m.deferred_tax({_SYM: (-1.0, 100.0)}, FifoLotBook()) == pytest.approx(3.12, abs=TOL)
    assert m.deferred_tax({_SYM: (-1.0, 120.0)}, FifoLotBook()) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    ("net", "carry", "perps", "expect"),
    [
        (100.0, 0.0, (50.0, -20.0), 9.36),  # U = 30: 0.312 * 130 - 0.312 * 100
        (-100.0, 0.0, (150.0,), 15.60),  # net -100, U +150: 0.312 * 50 - 0
        (100.0, 40.0, (50.0,), 15.60),  # carry 40: 0.312 * 110 - 0.312 * 60
        (100.0, 0.0, (-30.0,), 0.0),  # U < 0: liability falls, clamped to 0
    ],
)
def test_deferred_spec_business_perp_netting(
    net: float, carry: float, perps: tuple[float, ...], expect: float
) -> None:
    m = yearly_net()
    if carry:
        _perp_trip(m, _d(2023, 6, 1), -carry)  # FY2023 loss carried into FY2024
    _perp_trip(m, _d(2024, 6, 1), net)
    positions: dict[str, tuple[float, float]] = {}
    for i, gain in enumerate(perps):
        sym = f"P{i}USDT"
        _open_perp(m, sym, 1.0, 1000.0, _d(2024, 6, 2))
        positions[sym] = (1.0, 1000.0 + gain)
    got = m.deferred_tax(positions, FifoLotBook())
    assert got == pytest.approx(expect, abs=TOL)
    assert got >= 0.0


def test_deferred_spec_business_spot_adds_the_vda_rule() -> None:
    m, lots = yearly_net(), FifoLotBook()
    t = _d(2024, 6, 1)
    _perp_trip(m, t, 100.0)
    _open_perp(m, "P0USDT", 1.0, 1000.0, t)
    m.on_fill(_fill(Side.BUY, 1.0, 100.0, t, "AAAUSDT"), lots, _inst("AAAUSDT"))
    got = m.deferred_tax({"P0USDT": (1.0, 1030.0), "AAAUSDT": (1.0, 200.0)}, lots)
    assert got == pytest.approx(9.36 + 31.20, abs=TOL)  # perps 0.312 x 30, spot 0.312 x 100


def test_deferred_spec_business_without_perps_or_events_is_spot_only() -> None:
    m, lots = yearly_net(), FifoLotBook()
    assert m.deferred_tax({}, lots) == pytest.approx(0.0, abs=1e-12)
    m.on_fill(_fill(Side.BUY, 1.0, 100.0, _d(2024, 6, 1)), lots, _inst())
    assert m.deferred_tax({"BTCUSDT": (1.0, 150.0)}, lots) == pytest.approx(15.6, abs=TOL)


def test_checked_plugin_deferred_tax() -> None:
    target = f"{_MOD}:flat_tax_no_deferred"
    plain = cast("DeferredTaxModel", load_tax_plugin(target, {"rate": 0.3}))  # no deferred_tax
    with pytest.raises(ConfigError, match=target):
        plain.deferred_tax({}, FifoLotBook())
    bad = cast("DeferredTaxModel", load_tax_plugin(f"{_MOD}:bad_deferred_tax", {"rate": 0.3}))
    with pytest.raises(ConfigError, match="deferred_tax"):
        bad.deferred_tax({}, FifoLotBook())
    good = cast("DeferredTaxModel", load_tax_plugin(f"{_MOD}:flat_tax", {"rate": 0.3}))
    lots = FifoLotBook()
    lots.add("BTCUSDT", 2.0, 100.0, _d(2024, 1, 1))
    got = good.deferred_tax({"BTCUSDT": (2.0, 150.0)}, lots)
    assert got == pytest.approx(30.0, abs=TOL)


def test_deferred_spec_business_uses_the_new_fy_window_after_a_period_end() -> None:
    m = yearly_net(carry_forward_years=0)  # a loss is usable in its own FY only
    _perp_trip(m, _d(2023, 6, 1), -100.0)  # FY2023 net -100
    _open_perp(m, "P0USDT", 1.0, 1000.0, _d(2024, 3, 30))  # still FY2023
    pos = {"P0USDT": (1.0, 1150.0)}
    assert m.deferred_tax(pos, FifoLotBook()) == pytest.approx(0.312 * 50.0, abs=TOL)
    m.on_period_end(_d(2024, 4, 2))  # FY2024 begins: the FY2023 loss is no longer available
    assert m.deferred_tax(pos, FifoLotBook()) == pytest.approx(0.312 * 150.0, abs=TOL)


def _plugin_sale(factory: str, ts: datetime) -> list[TaxEvent]:
    """Buy 1 BTCUSDT at 10 long ago, then sell it at 20 on `ts`, through the plugin."""
    model = load_tax_plugin(f"{_MOD}:{factory}", {"rate": 0.1})
    lots = FifoLotBook()
    lots.add("BTCUSDT", 1.0, 10.0, _d(2022, 1, 1))
    events = model.on_fill(_fill(Side.SELL, 1.0, 20.0, ts), lots, _inst())
    return [_label_tax_year(model, e) for e in events]  # the engine labels events as it records


def test_plugin_without_tax_year_groups_by_calendar_year_utc() -> None:
    # 31 March 20:00Z is 1 April in Asia/Kolkata, but this plugin has no tax year
    (ev,) = _plugin_sale("untagged_flat_tax", _d(2023, 3, 31, 20))
    assert ev.tax_year == 2023
    (ev,) = _plugin_sale("untagged_flat_tax", _d(2024, 1, 1))
    assert ev.tax_year == 2024


def test_plugin_tax_year_attribute_labels_untagged_events() -> None:
    (ev,) = _plugin_sale("year_flat_tax", _d(2023, 3, 31, 20))  # 1 April 01:30 in Asia/Kolkata
    assert ev.tax_year == 2023
    (ev,) = _plugin_sale("year_flat_tax", _d(2023, 3, 31, 10))  # still 31 March there
    assert ev.tax_year == 2022


def test_plugin_emitting_an_old_event_kind_is_refused_with_the_new_name() -> None:
    model = load_tax_plugin(f"{_MOD}:old_kind_tax", {"rate": 0.1})
    with pytest.raises(ConfigError, match="'withheld'"):
        model.on_fill(_fill(Side.BUY, 1.0, 100.0, _d(2024, 3, 20)), FifoLotBook(), _inst())
