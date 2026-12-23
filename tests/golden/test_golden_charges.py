"""Golden charge run (ticket T122): every number is hand-computed.

Asia/Kolkata calendar, 1d bars, no slippage, no tax, 100_000 cash, flat bars:
03-06 close 1000 (decide buy 10), 03-07 price 1000 (buy fills; decide sell 10 and buy 4),
03-08 price 1100 (sell walks first, then buy).

Rows: brokerage 0.005 max 20 (delivery) or 0.0003 max 20 (intraday); order_fee 5 per order;
dp_fee 13.5 per security sold per day; sales_tax 0.18 on brokerage.
A fill pays the unclamped delivery rate; the clamp is its own line at the same fill.

Fill 1, buy 10 @ 1000 (n = 10000):
  brokerage 50, clamp 20 - 50 = -30, sales_tax 9 and -5.4, order_fee 5
  fee = 50 - 30 + 9 - 5.4 = 23.6, charges = 5, paid 28.6, cash 100000 - 10000 - 28.6 = 89971.4
Fill 2, sell 10 @ 1100 (n = 11000):
  brokerage 55, clamp -35, sales_tax 9.9 and -6.3, order_fee 5, dp_fee 13.5
  fee 23.6, charges 18.5, paid 42.1, cash 89971.4 + 11000 - 42.1 = 100929.3
Fill 3, buy 4 @ 1100 (n = 4400), making 4 of the day intraday:
  brokerage 22, clamp -2, sales_tax 3.96 and -0.36, order_fee 5 (fee 23.6)
  true-up, buy side (4/4 of the order): 0.0003 x 4400 - 20 = -18.68
  true-up, sell side (4/10 of the order): 0.4 x (0.0003 x 11000 - 20) = -6.68
  one brokerage intraday line -25.36, sales_tax on it 0.18 x -25.36 = -4.5648
  charges = 5 - 29.9248 = -24.9248, paid -1.3248, cash 100929.3 - 4400 + 1.3248 = 96530.6248
Fees paid 28.6 + 42.1 - 1.3248 = 69.3752. Equity 96530.6248 + 4 x 1100 = 100930.6248.
By name: brokerage 20 + 20 + 20 - 25.36 = 34.64; sales_tax 0.18 x 34.64 = 6.2352;
order_fee 15; dp_fee 13.5.
"""

from datetime import date
from pathlib import Path

import pytest

from tests.support.charge_runs import AAA, config, row, run, write_data

ABS = 1e-9

ROWS = [
    row("brokerage", rate=0.005, max=20.0, intraday=False),
    row("brokerage", rate=0.0003, max=20.0, intraday=True),
    row("order_fee", "per_order", amount=5.0),
    row("dp_fee", "per_security_sold_per_day", side="sell", amount=13.5),
    row("sales_tax", "charges", of=["brokerage"], rate=0.18),
]
ACTIONS = [
    f"2023-03-06T00 {AAA} buy 10",
    f"2023-03-07T00 {AAA} sell 10",
    f"2023-03-07T00 {AAA} buy 4",
]

# (day, stage, name, has order id, amount)
LINES = [
    (7, "fill", "brokerage", True, 50.0),
    (7, "fill", "sales_tax", True, 9.0),
    (7, "day", "brokerage", True, -30.0),
    (7, "day", "sales_tax", True, -5.4),
    (7, "order", "order_fee", True, 5.0),
    (8, "fill", "brokerage", True, 55.0),
    (8, "fill", "sales_tax", True, 9.9),
    (8, "day", "dp_fee", False, 13.5),
    (8, "day", "brokerage", True, -35.0),
    (8, "day", "sales_tax", True, -6.3),
    (8, "order", "order_fee", True, 5.0),
    (8, "fill", "brokerage", True, 22.0),
    (8, "fill", "sales_tax", True, 3.96),
    (8, "day", "brokerage", True, -2.0),
    (8, "day", "sales_tax", True, -0.36),
    (8, "intraday", "brokerage", False, -25.36),
    (8, "intraday", "sales_tax", False, -4.5648),
    (8, "order", "order_fee", True, 5.0),
]


def test_golden_charge_run(tmp_path: Path) -> None:
    bars = [("2023-03-06", 1000.0), ("2023-03-07", 1000.0), ("2023-03-08", 1100.0)]
    data = write_data(tmp_path / "data", {AAA: bars})
    cal = {"tz": "Asia/Kolkata", "sessions": ["09:15-15:30"]}
    res, got = run(config(ROWS, ACTIONS, calendar=cal), data, tmp_path / "runs")

    charges = got.charges
    assert charges is not None
    lines = [
        (r["day"].day, r["stage"], r["name"], r["order_id"] is not None, r["amount"])
        for r in charges.iter_rows(named=True)
    ]
    # the order of the lines inside one fill is the model's; compare them sorted
    assert sorted(x[:4] for x in lines) == sorted(x[:4] for x in LINES)
    for a, b in zip(sorted(lines), sorted(LINES), strict=True):
        assert a[4] == pytest.approx(b[4], abs=ABS), a
    assert [d.day for d in charges["day"]] == [d.day for d in charges["ts"]]
    assert charges["day"][0] == date(2023, 3, 7)
    assert set(charges["origin"]) == {"config"}

    fills = [r for r in got.trades.iter_rows(named=True) if r["event"] == "fill"]
    assert [r["side"] for r in fills] == ["buy", "sell", "buy"]
    assert [r["fee"] for r in fills] == pytest.approx([23.6, 23.6, 23.6], abs=ABS)
    cash = 100_000.0
    after: list[float] = []
    for r in fills:
        cash += r["cash_flow"]
        after.append(cash)
    assert after == pytest.approx([89971.4, 100929.3, 96530.6248], abs=ABS)

    assert got.equity["cash"].to_list() == pytest.approx([100_000.0, 89971.4, 96530.6248], abs=ABS)
    assert got.equity["fees_paid"].to_list() == pytest.approx([0.0, 28.6, 69.3752], abs=ABS)
    assert got.equity["equity_after_tax"][-1] == pytest.approx(100930.6248, abs=ABS)

    m = res.metrics
    assert m["cost_fees_usdt"] == pytest.approx(69.3752, abs=ABS)
    assert m["charges_by_name.brokerage"] == pytest.approx(34.64, abs=ABS)
    assert m["charges_by_name.sales_tax"] == pytest.approx(6.2352, abs=ABS)
    assert m["charges_by_name.order_fee"] == pytest.approx(15.0, abs=ABS)
    assert m["charges_by_name.dp_fee"] == pytest.approx(13.5, abs=ABS)
    assert m["charges_intraday_by_name.brokerage"] == pytest.approx(-25.36, abs=ABS)
    assert m["charges_intraday_by_name.dp_fee"] == pytest.approx(0.0, abs=ABS)
    assert m["intraday_adjustment_usdt"] == pytest.approx(-29.9248, abs=ABS)

    report = got.report
    assert "Charges (USDT)" in report
    assert "intraday adjustment total: -29.92 USDT" in report
    assert "benchmark pays the venue's taker fee" not in report  # no BTCUSDT: no benchmark
