"""trades cash_flow pays Fill.charges (ticket T118)."""

from dataclasses import replace

import polars as pl
import pytest

from bt.core.types import Side
from bt.runs.frames import trades_frame
from tests.golden.test_golden_spot import run_golden


def test_cash_flow_subtracts_charges() -> None:
    """Every fill given 2.5 of charges pays 2.5 more; the fee column is unchanged."""
    result = run_golden()
    before = trades_frame(result).filter(pl.col("event") == "fill")
    fills = tuple(replace(f, charges=2.5) for f in result.fills)
    after = trades_frame(replace(result, fills=fills)).filter(pl.col("event") == "fill")
    assert {f.side for f in fills} == {Side.BUY, Side.SELL}
    assert after["fee"].to_list() == before["fee"].to_list()
    assert after.columns == before.columns
    want = [x - 2.5 for x in before["cash_flow"].to_list()]
    assert after["cash_flow"].to_list() == pytest.approx(want, abs=1e-9)
