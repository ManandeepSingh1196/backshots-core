"""Tests for bt.runs.frames."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from bt.core.errors import InvariantError
from bt.core.events import (
    FundingRecord,
    LiquidationPass,
    LiquidationRecord,
    LogRecord,
    SkippedOrder,
)
from bt.core.tax import TaxEvent
from bt.core.types import Fill, Side
from bt.engine.loop import EngineResult
from bt.runs.frames import (
    EQUITY_SCHEMA,
    MESSAGES_SCHEMA,
    ORDERS_SCHEMA,
    TRADES_SCHEMA,
    equity_frame,
    messages_frame,
    orders_frame,
    trades_frame,
)
from tests.golden.test_golden_spot import run_golden
from tests.support.make_golden_fixture import day


@pytest.fixture(scope="module")
def result() -> EngineResult:
    return run_golden()


def _empty(r: EngineResult) -> EngineResult:
    return replace(r, equity=(), fills=(), orders=(), skipped=(), messages=())


def test_equity_frame_golden(result: EngineResult) -> None:
    df = equity_frame(result, "1d")
    assert df.height == 5
    assert df["ts"].to_list() == [day(i) for i in range(1, 6)]
    assert df["close_ts"].to_list() == [day(i) for i in range(2, 7)]
    assert df["equity_pre_tax"].to_list() == df["equity_after_tax"].to_list()
    assert all(d <= 0 for d in df["drawdown"].to_list())
    assert df["drawdown"][0] == 0.0
    assert dict(df.schema) == dict(EQUITY_SCHEMA)
    assert df.columns == list(EQUITY_SCHEMA)


def test_equity_frame_pre_tax_adds_tax(result: EngineResult) -> None:
    snaps = tuple(replace(s, tax_paid=2.5) for s in result.equity)
    df = equity_frame(replace(result, equity=snaps), "4h")
    for pre, post in zip(df["equity_pre_tax"], df["equity_after_tax"], strict=True):
        assert pre == pytest.approx(post + 2.5, abs=1e-9)
    assert df["close_ts"][0] - df["ts"][0] == timedelta(hours=4)


def test_trades_frame(result: EngineResult) -> None:
    df = trades_frame(result)
    assert df.height == len(result.fills)
    assert dict(df.schema) == dict(TRADES_SCHEMA)
    f0 = result.fills[0]
    row = df.row(0, named=True)
    assert row["event"] == "fill"
    assert row["order_id"] == f0.order_id
    assert row["notional"] == pytest.approx(f0.qty * f0.price, abs=1e-9)
    assert row["cash_flow"] == pytest.approx(-(row["notional"] + f0.fee), abs=1e-9)
    assert f0.side == Side.BUY
    assert df["tag"][-1] == "close_at_end"
    assert df["side"].to_list() == [f.side.value for f in result.fills]


def test_trades_frame_sell_cash_flow(result: EngineResult) -> None:
    df = trades_frame(result)
    for f, row in zip(result.fills, df.iter_rows(named=True), strict=True):
        n = f.qty * f.price
        want = -(n + f.fee) if f.side == Side.BUY else n - f.fee
        assert row["cash_flow"] == pytest.approx(want, abs=1e-9)


def test_orders_frame(result: EngineResult) -> None:
    df = orders_frame(result)
    assert df.height == len(result.orders)
    assert dict(df.schema) == dict(ORDERS_SCHEMA)
    assert df["status"].to_list() == [r.status.value for r in result.orders]
    assert "new" in df["status"].to_list()
    assert 19.80 in df["limit_price"].to_list()
    assert df["limit_price"].null_count() > 0


def test_orders_frame_skipped(result: EngineResult) -> None:
    sk = SkippedOrder(day(2), "AAAUSDT", Side.BUY, 0.0, 100.0, "zero_qty")
    df = orders_frame(replace(result, skipped=(sk,)))
    assert df.height == len(result.orders) + 1
    last = df.row(-1, named=True)
    assert last["status"] == "skipped"
    assert last["order_id"] is None
    assert last["type"] is None
    assert last["reason"] == "zero_qty"
    assert dict(df.schema) == dict(ORDERS_SCHEMA)


def test_empty_frames(result: EngineResult) -> None:
    e = _empty(result)
    for df, schema in (
        (equity_frame(e, "1d"), EQUITY_SCHEMA),
        (trades_frame(e), TRADES_SCHEMA),
        (orders_frame(e), ORDERS_SCHEMA),
        (messages_frame(e), MESSAGES_SCHEMA),
    ):
        assert df.height == 0
        assert df.columns == list(schema)
        assert dict(df.schema) == dict(schema)


def test_messages_frame(result: EngineResult) -> None:
    ts = datetime(2024, 1, 1, tzinfo=UTC)
    rec = LogRecord(ts, "m", (("a", 1), ("b", "x")))
    df = messages_frame(replace(result, messages=(rec,)))
    assert df["fields"].to_list() == ['{"a":1,"b":"x"}']
    assert df["message"].to_list() == ["m"]
    assert df["ts"].to_list() == [ts]
    assert dict(df.schema) == dict(MESSAGES_SCHEMA)
    assert isinstance(df, pl.DataFrame)


# ---- perps (T049): funding and liquidation rows, wallet-cash fill flows ----

T = datetime(2024, 1, 5, tzinfo=UTC)


def _perp(
    fills: tuple[Fill, ...] = (),
    funding: tuple[FundingRecord, ...] = (),
    liqs: tuple[LiquidationRecord, ...] = (),
) -> EngineResult:
    return EngineResult((), fills, (), (), (), (), None, bool(liqs), funding, liqs, perp=True)


def _fund(qty: float, amount: float, ts: datetime = T, sym: str = "AAA-PERP") -> FundingRecord:
    return FundingRecord(ts, ts, sym, 0.0001, qty, 105.0, amount)


def _lq(phase: LiquidationPass, ts: datetime = T, sym: str = "AAA-PERP") -> LiquidationRecord:
    return LiquidationRecord(ts, sym, 10.0, 100.0, 51.0, 50.0, 50.15, 499.5, phase)


def test_trades_frame_funding_rows() -> None:
    df = trades_frame(_perp(funding=(_fund(10.0, -0.105), _fund(-5.0, 0.0525, sym="B-PERP"))))
    long_row, short_row = df.to_dicts()
    assert long_row["event"] == "funding"
    assert long_row["side"] == "buy"
    assert long_row["qty"] == pytest.approx(10.0, abs=1e-12)
    assert long_row["price"] == pytest.approx(105.0, abs=1e-12)
    assert long_row["notional"] == pytest.approx(1050.0, abs=1e-9)
    assert long_row["fee"] == 0.0
    assert long_row["cash_flow"] == pytest.approx(-0.105, abs=1e-12)
    assert long_row["order_id"] is None
    assert long_row["tag"] == "funding"
    assert -long_row["cash_flow"] / long_row["notional"] == pytest.approx(0.0001, abs=1e-12)
    assert short_row["side"] == "sell"
    assert short_row["cash_flow"] == pytest.approx(0.0525, abs=1e-12)
    assert short_row["cash_flow"] / short_row["notional"] == pytest.approx(0.0001, abs=1e-12)


def test_trades_frame_perp_fill_cash_flows() -> None:
    fills = (
        Fill("o1", "AAA-PERP", T, Side.BUY, 10.0, 100.1, 0.5005, 0.0, False),
        Fill(
            "o2", "AAA-PERP", T + timedelta(days=1), Side.SELL, 10.0, 102.897, 0.514485, 0.0, False
        ),
    )
    flows = trades_frame(_perp(fills))["cash_flow"].to_list()
    assert flows == pytest.approx([-0.5005, 27.455515], abs=1e-9)


def test_trades_frame_liquidation_row() -> None:
    row = trades_frame(_perp(liqs=(_lq("range"),))).to_dicts()[0]
    assert row["event"] == "liquidation"
    assert row["side"] == "sell"
    assert row["qty"] == pytest.approx(10.0, abs=1e-12)
    assert row["price"] == pytest.approx(50.15, abs=1e-12)
    assert row["notional"] == pytest.approx(501.5, abs=1e-9)
    assert row["cash_flow"] == pytest.approx(-499.5, abs=1e-9)
    assert row["order_id"] is None
    assert row["tag"] == "liquidation"


def test_trades_frame_row_order_within_one_ts() -> None:
    fill = Fill("o1", "CCC-PERP", T, Side.BUY, 1.0, 10.0, 0.0, 0.0, False)
    df = trades_frame(
        _perp(
            (fill,),
            (_fund(10.0, -0.105, sym="AAA-PERP"),),
            (_lq("range", sym="DDD-PERP"), _lq("open", sym="BBB-PERP")),
        )
    )
    assert df["event"].to_list() == ["funding", "liquidation", "fill", "liquidation"]
    assert df["symbol"].to_list() == ["AAA-PERP", "BBB-PERP", "CCC-PERP", "DDD-PERP"]


def test_trades_frame_trailing_funding_after_last_fill() -> None:
    fill = Fill("o1", "AAA-PERP", T, Side.BUY, 1.0, 10.0, 0.1, 0.0, False)
    df = trades_frame(_perp((fill,), (_fund(1.0, -0.001, ts=T + timedelta(hours=8)),)))
    assert df["event"].to_list() == ["fill", "funding"]
    assert df["cash_flow"].sum() == pytest.approx(-0.101, abs=1e-12)


def test_trades_frame_tax_rows_order_and_cash_flow() -> None:
    rel_ts = T + timedelta(days=1)
    fill = Fill("o1", "AAA", T, Side.SELL, 5.0, 100.0, 0.5, 0.0, False)
    ev = (
        TaxEvent(T, "AAA", "disposal", 35.0, 10.92, 2023),
        TaxEvent(T, "AAA", "withheld", 210.0, 2.10, 2023),
        TaxEvent(rel_ts, "AAA", "withholding_released", 2.70, -2.70, 2023),
    )
    late = Fill("o2", "BBB", rel_ts, Side.BUY, 1.0, 10.0, 0.0, 0.0, False)
    df = trades_frame(replace(_perp((fill, late)), perp=False, taxes=ev))
    assert df["event"].to_list() == ["fill", "tax", "tax", "tax", "fill"]
    assert df["tag"].to_list()[1:4] == ["disposal", "withheld", "withholding_released"]
    assert df["cash_flow"].to_list()[1:4] == pytest.approx([-10.92, -2.10, 2.70], abs=1e-12)
    assert df["notional"][1] == pytest.approx(35.0, abs=1e-12)


def test_equity_frame_tds_and_shadow(result: EngineResult) -> None:
    snaps = tuple(replace(s, withheld_held=1.3) for s in result.equity)
    shadow_snaps = tuple(replace(s, equity=s.equity + 10.0) for s in result.equity)
    r = replace(result, equity=snaps)
    df = equity_frame(r, "1d", pre_tax=replace(result, equity=shadow_snaps))
    assert df["withheld_held"].to_list() == pytest.approx([1.3] * 5, abs=1e-12)
    for pre, post, s in zip(df["equity_pre_tax"], df["equity_after_tax"], snaps, strict=True):
        assert post == pytest.approx(s.equity + 1.3, abs=1e-9)
        assert pre == pytest.approx(s.equity + 10.0, abs=1e-9)
    with pytest.raises(InvariantError):
        equity_frame(r, "1d", pre_tax=replace(result, equity=snaps[:2]))


def test_trades_frame_two_sells_same_ts_interleave() -> None:
    f1 = Fill("o1", "AAA", T, Side.SELL, 5.0, 100.0, 0.5, 0.0, False)
    f2 = Fill("o2", "AAA", T, Side.SELL, 2.0, 100.0, 0.2, 0.0, False)
    ev = (
        TaxEvent(T, "AAA", "disposal", 35.0, 10.92, 2023),
        TaxEvent(T, "AAA", "withheld", 210.0, 2.10, 2023),
        TaxEvent(T, "AAA", "disposal", 14.0, 4.37, 2023),
        TaxEvent(T, "AAA", "withheld", 84.0, 0.84, 2023),
    )
    df = trades_frame(replace(_perp((f1, f2)), perp=False, taxes=ev))
    assert df["event"].to_list() == ["fill", "tax", "tax", "fill", "tax", "tax"]
    assert df["tag"].to_list() == [
        "",
        "disposal",
        "withheld",
        "",
        "disposal",
        "withheld",
    ]
    assert df["notional"].to_list()[1::3] == pytest.approx([35.0, 14.0], abs=1e-12)
