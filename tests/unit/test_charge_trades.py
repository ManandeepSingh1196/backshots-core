"""trades cash_flow pays Fill.charges (ticket T118)."""

from dataclasses import replace

import polars as pl
import pytest

from bt.core.types import Side
from bt.runs.frames import trades_frame
from tests.golden.test_golden_spot import run_golden


def test_cash_flow_subtracts_charges() -> None:
    """Every golden fill given 2.5 of charges; the fee column is unchanged. In fill order:
    buy 5 @ 102.102:  -(510.51 + 0.51051 + 2.5) = -513.52051
    buy 10 @ 19.8:    -(198 + 0.198 + 2.5) = -200.698
    sell 2 @ 107.892:  215.784 - 0.215784 - 2.5 = 213.068216
    sell 10 @ 21.978:  219.78 - 0.21978 - 2.5 = 217.06022
    buy 1 @ 112.5:    -(112.5 + 0.1125 + 2.5) = -115.1125
    sell 4 @ 113.886:  455.544 - 0.455544 - 2.5 = 452.588456"""
    result = run_golden()
    fills = tuple(replace(f, charges=2.5) for f in result.fills)
    after = trades_frame(replace(result, fills=fills)).filter(pl.col("event") == "fill")
    assert {f.side for f in fills} == {Side.BUY, Side.SELL}
    fees = [0.51051, 0.198, 0.215784, 0.21978, 0.1125, 0.455544]
    assert after["fee"].to_list() == pytest.approx(fees, abs=1e-9)
    assert after.columns == trades_frame(result).columns
    want = [-513.52051, -200.698, 213.068216, 217.06022, -115.1125, 452.588456]
    assert after["cash_flow"].to_list() == pytest.approx(want, abs=1e-9)
