from datetime import UTC, datetime

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bt.core import tax as core_tax
from bt.core.errors import ConfigError
from bt.core.types import Fill, Instrument, InstrumentKind, Side
from bt.costs import tax as costs_tax
from bt.costs.tax import IndiaVDA, LotBook, NoTax, TaxEvent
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


def test_rupee_display_values() -> None:
    assert pytest.approx(928.20, abs=1e-9) == 10.92 * 85
    assert pytest.approx(229.50, abs=1e-9) == 2.70 * 85


@given(
    st.lists(
        st.tuples(
            st.booleans(),
            st.floats(0.01, 5.0),
            st.floats(1.0, 500.0),
        ),
        max_size=30,
    )
)
def test_property_withholding_matches_events(ops: list[tuple[bool, float, float]]) -> None:
    m, lots = IndiaVDA(), FifoLotBook()
    ts = _d(2024, 5, 1)
    pos_gain_sum = 0.0
    tax_sum = 0.0
    for is_buy, qty, price in ops:
        if is_buy:
            m.on_fill(_fill(Side.BUY, qty, price, ts), lots, _inst())
            continue
        held = lots.qty("BTCUSDT")
        if held <= 0.0:
            continue
        q = min(qty, held)
        expected = m.sale_withholding("BTCUSDT", q, price, 0.0, lots)
        ev = m.on_fill(_fill(Side.SELL, q, price, ts), lots, _inst())
        assert expected == pytest.approx(sum(e.tax for e in ev), abs=TOL)
        d = _ev(ev, "disposal")
        pos_gain_sum += max(d.taxable_amount, 0.0)
        tax_sum += d.tax
    assert tax_sum == pytest.approx(0.312 * pos_gain_sum, abs=TOL)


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
