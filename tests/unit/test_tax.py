from datetime import UTC, datetime, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bt.core import tax as core_tax
from bt.core.errors import ConfigError, InvariantError
from bt.core.types import Fill, Instrument, InstrumentKind, Side
from bt.costs import tax as costs_tax
from bt.costs.tax import IndiaVDA, LotBook, NoTax, TaxEvent, load_tax_plugin
from bt.portfolio.lots import FifoLotBook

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


def _setup() -> tuple[IndiaVDA, FifoLotBook]:
    m, lots = IndiaVDA(), FifoLotBook()
    assert m.on_fill(_fill(Side.BUY, 1.0, 100.0, _d(2024, 5, 1)), lots, _inst()) == []
    assert m.on_fill(_fill(Side.BUY, 1.0, 150.0, _d(2024, 6, 1)), lots, _inst()) == []
    return m, lots


def test_effective_rate_and_reexports() -> None:
    assert IndiaVDA().effective_rate == pytest.approx(0.312, abs=1e-12)
    assert costs_tax.TaxEvent is core_tax.TaxEvent
    assert costs_tax.TaxModel is core_tax.TaxModel
    assert LotBook is core_tax.LotBook


def test_walkthrough_two_sells_and_release() -> None:
    m, lots = _setup()
    t1 = _d(2025, 1, 10)
    ev = m.on_fill(_fill(Side.SELL, 1.5, 140.0, t1), lots, _inst())
    assert [e.kind for e in ev] == ["disposal", "tds_withheld"]
    assert ev[0].taxable_amount == pytest.approx(35.0, abs=TOL)
    assert ev[0].tax == pytest.approx(10.92, abs=TOL)
    assert ev[0].fy == 2024
    assert ev[1].fy == 2024
    assert ev[1].taxable_amount == pytest.approx(210.0, abs=TOL)
    assert ev[1].tax == pytest.approx(2.10, abs=TOL)

    t2 = _d(2025, 3, 31, 18, 29, 59)
    ev2 = m.on_fill(_fill(Side.SELL, 0.5, 120.0, t2), lots, _inst())
    assert len(ev2) == 2
    d = _ev(ev2, "disposal")
    assert d.taxable_amount == pytest.approx(-15.0, abs=TOL)
    assert d.tax == 0.0
    assert _ev(ev2, "tds_withheld").tax == pytest.approx(0.60, abs=TOL)
    assert ev[0].tax + d.tax == pytest.approx(10.92, abs=TOL)
    assert m.tds_held() == pytest.approx(2.70, abs=TOL)

    assert m.on_period_end(t2) == []
    t3 = _d(2025, 3, 31, 18, 30, 0)
    (rel,) = m.on_period_end(t3)
    assert rel.kind == "tds_released"
    assert rel.symbol == "BTCUSDT"
    assert rel.fy == 2024
    assert rel.tax == pytest.approx(-2.70, abs=TOL)
    assert rel.taxable_amount == pytest.approx(2.70, abs=TOL)
    assert rel.ts == t3
    assert m.on_period_end(t3) == []
    assert m.tds_held() == 0.0


def test_fy_split_and_release_order() -> None:
    m, lots = _setup()
    m.on_fill(_fill(Side.SELL, 1.0, 140.0, _d(2025, 1, 10)), lots, _inst())  # BTC FY2024
    eth = _inst("ETHUSDT")
    m.on_fill(_fill(Side.BUY, 1.0, 10.0, _d(2024, 5, 1), "ETHUSDT"), lots, eth)
    ts = _d(2025, 3, 31, 18, 30)
    ev = m.on_fill(_fill(Side.SELL, 1.0, 12.0, ts, "ETHUSDT"), lots, eth)
    assert _ev(ev, "disposal").tax == pytest.approx(0.624, abs=TOL)
    assert _ev(ev, "tds_withheld").tax == pytest.approx(0.12, abs=TOL)
    assert _ev(ev, "disposal").fy == 2025
    rel = m.on_period_end(_d(2025, 4, 1))
    assert [(e.symbol, e.fy) for e in rel] == [("BTCUSDT", 2024)]
    assert m.tds_held() == pytest.approx(0.12, abs=TOL)
    (r2,) = m.on_period_end(_d(2026, 3, 31, 18, 30))
    assert (r2.symbol, r2.fy) == ("ETHUSDT", 2025)
    assert r2.tax == pytest.approx(-0.12, abs=TOL)


def test_release_orders_by_fy_then_symbol() -> None:
    m, lots = IndiaVDA(), FifoLotBook()
    for sym in ("ETHUSDT", "BTCUSDT"):
        m.on_fill(_fill(Side.BUY, 1.0, 10.0, _d(2024, 5, 1), sym), lots, _inst(sym))
        m.on_fill(_fill(Side.SELL, 1.0, 10.0, _d(2024, 6, 1), sym), lots, _inst(sym))
    rel = m.on_period_end(_d(2026, 4, 2))
    assert [e.symbol for e in rel] == ["BTCUSDT", "ETHUSDT"]


def test_exact_boundary_zero_gain() -> None:
    m, lots = IndiaVDA(), FifoLotBook()
    m.on_fill(_fill(Side.BUY, 1.0, 100.0, _d(2024, 5, 1)), lots, _inst())
    ev = m.on_fill(_fill(Side.SELL, 1.0, 100.0, _d(2024, 6, 1)), lots, _inst())
    assert _ev(ev, "disposal").tax == 0.0
    assert _ev(ev, "tds_withheld").tax == pytest.approx(1.0, abs=TOL)


def _fee_setup(deductible: bool) -> list[TaxEvent]:
    m, lots = IndiaVDA(fees_deductible=deductible), FifoLotBook()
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
    assert _ev(ev, "tds_withheld").tax == pytest.approx(2.10, abs=TOL)


def test_fees_not_deductible() -> None:
    ev = _fee_setup(False)
    assert _ev(ev, "disposal").tax == pytest.approx(10.92, abs=TOL)
    assert _ev(ev, "tds_withheld").tax == pytest.approx(2.10, abs=TOL)


def test_sale_withholding_pure() -> None:
    m, lots = _setup()
    before = lots.lots("BTCUSDT")
    assert m.sale_withholding("BTCUSDT", 1.5, 140.0, 0.0, lots) == pytest.approx(13.02, abs=TOL)
    assert m.sale_withholding("BTCUSDT", 0.5, 140.0, 0.0, lots, skip_qty=1.0) == pytest.approx(
        0.70, abs=TOL
    )
    assert lots.lots("BTCUSDT") == before
    assert m.tds_held() == 0.0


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
    m, lots = IndiaVDA(fees_deductible=deductible), FifoLotBook()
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
        assert _ev(ev, "tds_withheld").tax == pytest.approx(want_tds, abs=TOL)
        expected_tax += want_tax
        actual_tax += _ev(ev, "disposal").tax
    assert actual_tax == pytest.approx(expected_tax, abs=TOL)


def test_loss_then_gain_gain_taxed_in_full() -> None:
    # buy 1 @100, buy 1 @200. Sell 1 @80: cost 100, gain -20, tax 0.
    # Sell 1 @250: cost 200, gain +50, tax 0.312*50 = 15.6 (the -20 is not set off).
    m, lots = IndiaVDA(), FifoLotBook()
    m.on_fill(_fill(Side.BUY, 1.0, 100.0, _d(2024, 5, 1)), lots, _inst())
    m.on_fill(_fill(Side.BUY, 1.0, 200.0, _d(2024, 5, 2)), lots, _inst())
    e1 = m.on_fill(_fill(Side.SELL, 1.0, 80.0, _d(2024, 6, 1)), lots, _inst())
    assert _ev(e1, "disposal").taxable_amount == pytest.approx(-20.0, abs=TOL)
    assert _ev(e1, "disposal").tax == 0.0
    e2 = m.on_fill(_fill(Side.SELL, 1.0, 250.0, _d(2024, 7, 1)), lots, _inst())
    assert _ev(e2, "disposal").taxable_amount == pytest.approx(50.0, abs=TOL)
    assert _ev(e2, "disposal").tax == pytest.approx(15.6, abs=TOL)
    assert _ev(e2, "tds_withheld").tax == pytest.approx(2.5, abs=TOL)  # 0.01 * 250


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
    m = IndiaVDA(fees_deductible=deductible)
    with pytest.raises(InvariantError):
        m.sale_withholding("BTCUSDT", 1.0, price, fee, lots)


def test_on_fill_rejects_negative_fee() -> None:
    m, lots = IndiaVDA(), FifoLotBook()
    with pytest.raises(InvariantError):
        m.on_fill(_fill(Side.BUY, 1.0, 100.0, _d(2024, 5, 1), fee=-0.1), lots, _inst())
    assert lots.qty("BTCUSDT") == 0.0


def test_perp_and_funding_refused() -> None:
    m, lots = IndiaVDA(), FifoLotBook()
    perp = _inst(kind=InstrumentKind.PERP)
    with pytest.raises(ConfigError, match="perp tax is not modelled"):
        m.on_fill(_fill(Side.BUY, 1.0, 100.0, _d(2024, 5, 1)), lots, perp)
    assert lots.qty("BTCUSDT") == 0.0
    with pytest.raises(ConfigError, match="perp tax is not modelled"):
        m.on_funding("BTCUSDT", _d(2024, 5, 1), 1.0)


@pytest.mark.parametrize(
    "kwargs", [{"rate": 1.0}, {"cess": -0.1}, {"tds_rate": float("nan")}, {"rate": float("inf")}]
)
def test_bad_constructor(kwargs: dict[str, float]) -> None:
    with pytest.raises(ConfigError):
        IndiaVDA(**kwargs)  # pyright: ignore[reportArgumentType]


def test_no_tax_inert() -> None:
    lots = FifoLotBook()
    lots.add("BTCUSDT", 1.0, 100.0, _d(2024, 5, 1))
    n = NoTax()
    assert n.on_fill(_fill(Side.SELL, 1.0, 150.0, _d(2024, 6, 1)), lots, _inst()) == []
    assert n.on_funding("BTCUSDT", _d(2024, 6, 1), 1.0) == []
    assert n.on_period_end(_d(2030, 1, 1)) == []
    assert n.sale_withholding("BTCUSDT", 1.0, 150.0, 0.0, lots) == 0.0
    assert lots.lots("BTCUSDT") == ((1.0, 100.0, _d(2024, 5, 1)),)


def test_fifo_satisfies_lotbook() -> None:
    book: LotBook = FifoLotBook()
    assert book.qty("X") == 0.0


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
