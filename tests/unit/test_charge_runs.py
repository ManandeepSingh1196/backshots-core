"""Charge runs end to end (ticket T122): dated rows, trading days, refusals, rejected
close-outs, sizing, run files and the fee identity.

Unless said otherwise: 1d flat bars, no slippage, gap_buffer 0, 100_000 cash.
"""

import shutil
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from bt.cli.main import app
from bt.core.calendar import ALWAYS_OPEN
from bt.core.errors import ConfigError, DataError, InvariantError, RunError
from bt.data.validate import Timeframe
from bt.engine.backtest import (
    _trading_day,  # pyright: ignore[reportPrivateUsage]
    run_backtest,
)
from bt.runs.config import CalendarSection, config_to_toml, load_run_layers
from bt.runs.packs import load_pack
from bt.runs.reader import RunData, read_run
from bt.runs.writer import DETERMINISTIC_FILES, RunArtifacts, write_run
from tests.support.charge_runs import AAA, BBB, config, row, run, write_data

ABS = 1e-9
DAYS = [("2023-03-06", 1000.0), ("2023-03-07", 1000.0), ("2023-03-08", 1100.0)]
BUY = f"2023-03-06T00 {AAA} buy 10"
SELL = f"2023-03-07T00 {AAA} sell 10"
FLAT = row("flat", "per_order", amount=2.5)
DP = row("dp", "per_security_sold_per_day", side="sell", amount=13.5)


def data_dir(tmp_path: Path) -> Path:
    return write_data(tmp_path / "data", {AAA: DAYS})


def charge_rows(got: RunData, name: str) -> list[tuple[date, str, float]]:
    assert got.charges is not None
    return [
        (r["day"], r["origin"], r["amount"])
        for r in got.charges.iter_rows(named=True)
        if r["name"] == name
    ]


# --- dated rows: pack, profile ---------------------------------------------------------------


def make_pack(root: Path, name: str = "dated") -> Path:
    """brokerage 0.0003 to 03-07, 0.0005 from 03-08."""
    root.mkdir()
    (root / "pack.toml").write_text(
        f'[pack]\nname = "{name}"\nversion = "1.0.0"\nbase_currency = "USDT"\n'
        'markets = ["XTST"]\nlast_reviewed = 2023-01-01\nmaintainers = ["t"]\n'
    )
    head = '[[charges]]\nname = "brokerage"\napplies_to = ["spot"]\nside = "both"\n'
    head += 'on = "notional"\nsource = "https://example.org/x"\n'
    (root / "charges.toml").write_text(
        f"{head}rate = 0.0003\neffective_from = 2020-01-01\neffective_to = 2023-03-07\n"
        f"{head}rate = 0.0005\neffective_from = 2023-03-08\n"
    )
    (root / "SOURCES.md").write_text("made up\n")
    return root


@pytest.mark.parametrize(
    ("profile", "origin", "amounts"),
    [
        (False, "pack", [3.0, 5.5]),  # 10000 x 0.0003, then 11000 x 0.0005
        (True, "profile", [10.0, 11.0]),  # the profile's 0.001 replaces both pack rows
    ],
)
def test_dated_pack_rows_through_config_load_and_run(
    tmp_path: Path, profile: bool, origin: str, amounts: list[float]
) -> None:
    pack_dir = make_pack(tmp_path / "pack")
    f = tmp_path / "c.toml"
    f.write_text(
        '[run]\nstrategy = "test_charge_script"\nstart = 2023-03-06\nend = 2023-03-08\n'
        "close_at_end = false\ninitial_equity = 100000\n"
        f'[universe]\nsymbols = ["{AAA}"]\n'
        f'[params]\nactions = ["{BUY}", "2023-03-07T00 {AAA} buy 10"]\n'
        f"[market]\npack = '{pack_dir}'\n"
        '[costs]\nfees = "charges"\nslippage = { model = "fixed_bps", bps = 0 }\n'
    )
    sets: list[str] = []
    if profile:
        prof = tmp_path / "p.toml"
        prof.write_text(
            '[[costs.charges]]\nname = "brokerage"\napplies_to = ["spot"]\nside = "both"\n'
            'on = "notional"\nrate = 0.001\neffective_from = 2020-01-01\n'
        )
        sets = [f"market.profile='{prof}'"]
    cfg, sources, pack = load_run_layers(f, sets)
    res = run_backtest(
        cfg, data_dir=data_dir(tmp_path), runs_dir=tmp_path / "runs", sources=sources, pack=pack
    )
    lines = charge_rows(read_run(res.run_dir), "brokerage")
    assert [(d, o) for d, o, _ in lines] == [
        (date(2023, 3, 7), origin),
        (date(2023, 3, 8), origin),
    ]
    assert [a for _, _, a in lines] == pytest.approx(amounts, abs=ABS)


# --- trading day -----------------------------------------------------------------------------


def hourly(tmp_path: Path, stamps: list[str]) -> Path:
    return write_data(tmp_path / "data", {AAA: [(t, 100.0) for t in stamps]}, "1h")


def dp_days(tmp_path: Path, stamps: list[str], actions: list[str], tz: str, session: str) -> object:
    cfg = config(
        [DP],
        actions,
        start=stamps[0][:10],
        end=stamps[-1][:10],
        run={"timeframe": "1h"},
        calendar={"tz": tz, "sessions": [session], "weekdays": ["mon", "tue", "wed"]},
    )
    _, got = run(cfg, hourly(tmp_path, stamps), tmp_path / "runs")
    return [d for d, _, _ in charge_rows(got, "dp")]


def test_sells_either_side_of_local_midnight_are_two_days(tmp_path: Path) -> None:
    """18:00Z is 23:30 on 03-06 in Kolkata, 19:00Z is 00:30 on 03-07."""
    stamps = [f"2023-03-06T{h}:00" for h in (15, 16, 17, 18, 19)]
    acts = [f"2023-03-06T{h} {AAA} {a}" for h, a in ((15, "buy 10"), (17, "sell 5"))]
    acts.append(f"2023-03-06T18 {AAA} sell 5")
    days = dp_days(tmp_path, stamps, acts, "Asia/Kolkata", "00:00-23:59")
    assert days == [date(2023, 3, 6), date(2023, 3, 7)]


def test_a_session_past_midnight_is_one_day(tmp_path: Path) -> None:
    """18:00-02:00: sells at 23:00 and at 01:00 the next date share one per-security amount."""
    stamps = [f"2023-03-06T{h}:00" for h in (20, 21, 22, 23)]
    stamps += ["2023-03-07T00:00", "2023-03-07T01:00"]
    acts = [f"2023-03-06T20 {AAA} buy 10", f"2023-03-06T22 {AAA} sell 5"]
    acts.append(f"2023-03-07T00 {AAA} sell 5")
    days = dp_days(tmp_path, stamps, acts, "UTC", "18:00-02:00")
    assert days == [date(2023, 3, 6)]


def test_a_daily_bar_keeps_its_own_date_in_new_york(tmp_path: Path) -> None:
    """A 00:00Z stamp is the previous evening in New York, but it is a date-only daily bar."""
    cal = {"tz": "America/New_York", "sessions": ["09:30-16:00"]}
    cfg = config([DP], [BUY, SELL], calendar=cal)
    _, got = run(cfg, data_dir(tmp_path), tmp_path / "runs")
    assert [d for d, _, _ in charge_rows(got, "dp")] == [date(2023, 3, 8)]


def test_a_ts_outside_every_session_is_never_guessed() -> None:
    cal = CalendarSection(tz="UTC", sessions=("09:00-10:00",)).build()
    with pytest.raises(InvariantError, match="no trading day"):
        _trading_day(cal, "1h")(datetime(2023, 3, 6, 12, tzinfo=UTC))
    assert _trading_day(ALWAYS_OPEN, "1h")(datetime(2023, 3, 6, 12, tzinfo=UTC)) == date(2023, 3, 6)


# --- refusals --------------------------------------------------------------------------------


@pytest.mark.parametrize("mixed", [False, True])
def test_a_traded_perp_is_refused_before_data_is_read(tmp_path: Path, mixed: bool) -> None:
    raw = config([FLAT], []).model_dump(mode="json")
    if not mixed:
        raw["universe"] = {"symbols": ["BTCUSDT"], "kind": "perp"}
    else:
        raw["universe"] = {"spot": [AAA], "perp": ["BTCUSDT"]}
        raw["engine"]["perp_wallet"] = 1000
    cfg = type(config([FLAT], [])).model_validate(raw)
    with pytest.raises(ConfigError, match="spot only"):
        run_backtest(cfg, data_dir=tmp_path / "none", runs_dir=tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


def test_a_perp_signal_is_not_refused(tmp_path: Path) -> None:
    raw = config([FLAT], []).model_dump(mode="json")
    raw["universe"] = {"symbols": [AAA], "kind": "spot", "signals": ["BTCUSDT-PERP"]}
    cfg = type(config([FLAT], [])).model_validate(raw)
    with pytest.raises(DataError):  # it got as far as the (empty) data directory
        run_backtest(cfg, data_dir=tmp_path / "none", runs_dir=tmp_path / "runs")


def test_a_missing_or_different_pack_is_refused(tmp_path: Path) -> None:
    mine = load_pack(str(make_pack(tmp_path / "mine")))
    other = load_pack(str(make_pack(tmp_path / "other", "other")))
    raw = config([FLAT], []).model_dump(mode="json")
    raw["market"] = {"pack_id": mine.pack_id}
    cfg = type(config([FLAT], [])).model_validate(raw)
    for pack, given in ((None, "None"), (other, other.pack_id)):
        with pytest.raises(ConfigError) as err:
            run_backtest(cfg, data_dir=tmp_path / "none", runs_dir=tmp_path / "runs", pack=pack)
        assert mine.pack_id in str(err.value)
        assert given in str(err.value)
    # a pack the config does not name would add rows the run hash never saw
    with pytest.raises(ConfigError, match="pack_id is None"):
        run_backtest(config([FLAT], []), data_dir=tmp_path / "none", pack=mine)


def test_of_errors_on_merged_rows_say_where_each_row_is_from(tmp_path: Path) -> None:
    pack = load_pack(str(make_pack(tmp_path / "pack")))
    clash = row("brokerage_tax", "charges", of=["nothing"], rate=0.1)
    raw = config([FLAT], []).model_dump(mode="json")
    raw["market"] = {"pack_id": pack.pack_id}
    raw["costs"]["charges"] = [{**clash, "effective_from": "2020-01-01"}]
    cfg = type(config([FLAT], [])).model_validate(raw)
    with pytest.raises(
        ConfigError,
        match=r"\(brokerage_tax\): of names 'nothing', which is not a row \(config row\)",
    ):
        run_backtest(cfg, data_dir=tmp_path / "none", pack=pack)


# --- states the loop must handle -------------------------------------------------------------


def test_a_rejected_close_at_end_sell_keeps_the_position_and_defers_its_tax(
    tmp_path: Path,
) -> None:
    """The sell cannot pay 1e6 per security. Bought 10 @ 1000, last price 1100, no buy charges:
    deferred tax 0.3 x 1000 = 300, the same as without close_at_end."""
    rows = [row("dp", "per_security_sold_per_day", side="sell", amount=1e6)]
    tax = {"tax": {"model": "per_disposal", "rate": 0.3}}
    data = data_dir(tmp_path)
    res, got = run(config(rows, [BUY], costs=tax, run={"close_at_end": True}), data, tmp_path / "a")
    _, open_ = run(config(rows, [BUY], costs=tax), data, tmp_path / "b")
    assert got.messages["message"].to_list().count("close_at_end_rejected") == 1
    assert got.trades.filter(pl.col("event") == "fill")["side"].to_list() == ["buy"]
    assert res.metrics["deferred_tax_usdt"] == pytest.approx(300.0, abs=ABS)
    assert res.metrics["deferred_tax_usdt"] == pytest.approx(
        open_.metrics["deferred_tax_usdt"], abs=ABS
    )
    assert res.metrics["final_equity_usdt_after_tax_liquidation"] == pytest.approx(
        101_000.0 - 300.0, abs=ABS
    )


def test_a_kill_order_that_cannot_pay_is_retried(tmp_path: Path) -> None:
    """Buy 90 @ 1000; at 700 the drawdown is 27% and the kill sells. The 1e6 charge is in force
    to 03-09, so the 03-09 fill is rejected and the retry fills on 03-10."""
    bars = [("2023-03-06", 1000.0), ("2023-03-07", 1000.0), ("2023-03-08", 700.0)]
    bars += [("2023-03-09", 700.0), ("2023-03-10", 700.0)]
    data = write_data(tmp_path / "data", {AAA: bars})
    rows = [
        row(
            "dp",
            "per_security_sold_per_day",
            side="sell",
            amount=1e6,
            effective_to=date(2023, 3, 9),
        )
    ]
    cfg = config(
        rows,
        [f"2023-03-06T00 {AAA} buy 90"],
        end="2023-03-10",
        engine={"max_drawdown_kill": 0.2},
    )
    res, got = run(cfg, data, tmp_path / "runs")
    kills = got.orders.filter(pl.col("order_id").str.starts_with("bt-kill"))
    done = kills.filter(pl.col("status") != "new")
    assert done["status"].to_list() == ["rejected", "filled"]
    assert done["reason"].to_list() == ["insufficient_cash_at_fill", ""]
    assert [t.day for t in done["ts"]] == [9, 10]
    assert res.metrics["killed"] == pytest.approx(1.0, abs=ABS)
    assert got.equity["cash"][-1] == pytest.approx(10_000.0 + 63_000.0, abs=ABS)


# --- sizing ----------------------------------------------------------------------------------


def test_target_weights_leave_room_for_the_charges(tmp_path: Path) -> None:
    """Weight 1.0 of 100_000 at 1000 with 2000 per order: 98 units fit, 100 would not."""
    cfg = config([row("big", "per_order", amount=2000.0)], [f"2023-03-06T00 {AAA} weight 1.0"])
    _, got = run(cfg, data_dir(tmp_path), tmp_path / "runs")
    assert got.orders["status"].to_list() == ["new", "filled"]
    assert got.orders["qty"].to_list() == pytest.approx([98.0, 98.0], abs=ABS)


STEP_FEE = [
    row("fee", "per_order", amount=0.0, effective_to=date(2023, 3, 6)),
    row("fee", "per_order", amount=2000.0, effective_from=date(2023, 3, 7)),
]


@pytest.mark.parametrize(
    ("timeframe", "session", "decide", "stamps"),
    [
        # the next trading day
        ("1d", None, "2023-03-06T00", ["2023-03-06", "2023-03-07"]),
        # the next bar is outside every session: the step's day or the next trading day
        ("1h", "10:00-15:00", "2023-03-06T14", ["2023-03-06T14:00", "2023-03-07T10:00"]),
        # the next bar is known, and on the next day
        ("1h", None, "2023-03-06T23", ["2023-03-06T23:00", "2023-03-07T00:00"]),
    ],
)
def test_sizing_reserves_at_the_rate_of_the_fill_day(
    tmp_path: Path, timeframe: Timeframe, session: str | None, decide: str, stamps: list[str]
) -> None:
    """Per order 0 to 03-06 and 2000 from 03-07: at 1000 a unit, 98 of 100_000 fit, not 100."""
    data = write_data(tmp_path / "data", {AAA: [(t, 1000.0) for t in stamps]}, timeframe)
    cfg = config(
        STEP_FEE,
        [f"{decide} {AAA} weight 1.0"],
        end="2023-03-07",
        run={"timeframe": timeframe},
        calendar=None if session is None else {"tz": "UTC", "sessions": [session]},
    )
    _, got = run(cfg, data, tmp_path / "runs")
    assert got.orders["status"].to_list() == ["new", "filled"]
    assert got.orders["qty"].to_list() == pytest.approx([98.0, 98.0], abs=ABS)


def test_a_tax_plugin_without_deferred_tax_is_refused_even_with_close_at_end(
    tmp_path: Path,
) -> None:
    tax = {"model": "plugin", "target": "tests.support.tax_plugin:flat_tax_no_deferred"}
    cfg = config(
        [FLAT], [BUY], run={"close_at_end": True}, costs={"tax": {**tax, "params": {"rate": 0.3}}}
    )
    with pytest.raises(ConfigError, match="closing sell can be rejected"):
        run(cfg, data_dir(tmp_path), tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


def test_long_and_unprintable_charge_names_are_reported_whole(tmp_path: Path) -> None:
    long = "x" * 45
    names = [long + "_a", long + "_b", "bad\x1b[31m\nname"]
    cfg = config([row(n, "per_order", amount=1.0) for n in names], [BUY])
    _, got = run(cfg, data_dir(tmp_path), tmp_path / "runs")
    lines = got.report.splitlines()
    first = [i for i, ln in enumerate(lines) if ln.startswith("x" * 40)]
    assert [lines[i + 1].split(" |")[0].rstrip() for i in first] == ["xxxxx_a", "xxxxx_b"]
    assert ascii(names[2]) in got.report
    assert "\x1b" not in got.report
    assert max(len(ln) for ln in lines) <= 100


@pytest.mark.parametrize("bench", [False, True])
def test_the_benchmark_note_needs_a_benchmark(tmp_path: Path, bench: bool) -> None:
    bars = {AAA: DAYS, "BTCUSDT": DAYS} if bench else {AAA: DAYS}
    data = write_data(tmp_path / "data", bars)
    _, got = run(config([FLAT], [BUY]), data, tmp_path / "runs")
    assert ("benchmark pays the venue's taker fee" in got.report) is bench


def test_pending_buys_reserve_their_charges(tmp_path: Path) -> None:
    """55 and 40 units at 1000 are 95_000; with 3000 per order they need 101_000 > 100_000."""
    data = write_data(tmp_path / "data", {AAA: DAYS, BBB: DAYS})
    acts = [f"2023-03-06T00 {AAA} buy 55", f"2023-03-06T00 {BBB} buy 40"]
    cfg = config([row("big", "per_order", amount=3000.0)], acts, symbols=(AAA, BBB))
    _, got = run(cfg, data, tmp_path / "runs")
    first = got.orders.filter(pl.col("symbol") == BBB)
    assert first["status"].to_list() == ["rejected"]
    assert first["reason"].to_list() == ["insufficient_cash"]


def test_sale_credit_is_net_of_the_charges(tmp_path: Path) -> None:
    """10 units at 1000 less the 13.5 per-security amount."""
    acts = [BUY, f"2023-03-07T00 {AAA} credit 10"]
    _, got = run(config([DP], acts), data_dir(tmp_path), tmp_path / "runs")
    credit = got.messages.filter(pl.col("message") == "credit")["fields"].to_list()
    assert credit == ['{"value":9986.5}']


# --- run files -------------------------------------------------------------------------------


def test_twice_is_the_same_hash_and_bytes(tmp_path: Path) -> None:
    data = data_dir(tmp_path)
    a, _ = run(config([FLAT, DP], [BUY, SELL]), data, tmp_path / "a")
    b, _ = run(config([FLAT, DP], [BUY, SELL]), data, tmp_path / "b")
    assert a.run_dir.name.split("_")[-1] == b.run_dir.name.split("_")[-1]
    for name in (*DETERMINISTIC_FILES, "charges.parquet"):
        assert (a.run_dir / name).read_bytes() == (b.run_dir / name).read_bytes(), name


def test_a_run_that_never_trades_writes_an_empty_charges_file(tmp_path: Path) -> None:
    res, got = run(config([FLAT], []), data_dir(tmp_path), tmp_path / "runs")
    assert got.charges is not None
    assert got.charges.height == 0
    assert res.metrics["intraday_adjustment_usdt"] == pytest.approx(0.0, abs=ABS)
    assert "No charges." in got.report


def test_a_venue_run_writes_no_charges_file(tmp_path: Path) -> None:
    cfg = config([], [BUY], costs={"fees": "venue"})
    res, got = run(cfg, data_dir(tmp_path), tmp_path / "runs")
    assert got.charges is None
    assert not (res.run_dir / "charges.parquet").exists()
    assert not any(k.startswith(("charges_", "intraday_")) for k in res.metrics)
    assert "Charges (USDT)" not in got.report


def artifacts(got: RunData, charges: pl.DataFrame | None) -> RunArtifacts:
    return RunArtifacts(
        got.config,
        got.meta,
        got.metrics,
        got.equity,
        got.trades,
        got.orders,
        got.messages,
        got.report,
        charges=charges,
    )


def test_the_writer_needs_a_charges_frame_exactly_for_charges_runs(tmp_path: Path) -> None:
    data = data_dir(tmp_path)
    _, got = run(config([FLAT], [BUY]), data, tmp_path / "a")
    _, venue = run(config([], [BUY], costs={"fees": "venue"}), data, tmp_path / "b")
    assert got.charges is not None
    out = tmp_path / "out"
    write_run(out, got.meta.run_id, artifacts(got, got.charges))
    assert read_run(out / got.meta.run_id).charges is not None
    for bad in (
        artifacts(got, None),
        artifacts(venue, got.charges),
        artifacts(got, got.charges.drop("origin")),
    ):
        with pytest.raises(RunError, match="charges"):
            write_run(tmp_path / "bad", bad.meta.run_id, bad)
    assert not (tmp_path / "bad").exists()
    meta = replace(got.meta, run_id="other")
    write_run(out, "other", replace(artifacts(got, got.charges), meta=meta))


@pytest.mark.parametrize(
    "change",
    [
        pl.lit(float("nan")).alias("amount"),
        pl.lit(float("inf")).alias("amount"),
        pl.lit(None, pl.Float64).alias("amount"),
        pl.lit("later").alias("stage"),
        pl.lit("me").alias("origin"),
        pl.lit(None, pl.String).alias("symbol"),
        pl.lit(1).alias("amount"),  # wrong type
        pl.lit(None, pl.String).alias("order_id"),  # on an order line
        [pl.lit("fill").alias("stage"), pl.lit(None, pl.String).alias("order_id")],
        pl.lit("intraday").alias("stage"),  # with an order id
        pl.lit("").alias("name"),
    ],
)
def test_the_reader_refuses_a_corrupt_charges_file(
    tmp_path: Path, change: pl.Expr | list[pl.Expr]
) -> None:
    res, got = run(config([FLAT], [BUY]), data_dir(tmp_path), tmp_path / "runs")
    assert got.charges is not None
    got.charges.with_columns(change).write_parquet(res.run_dir / "charges.parquet")
    with pytest.raises(RunError, match=r"charges\.parquet"):
        read_run(res.run_dir)


def test_the_reader_refuses_a_missing_extra_or_unreadable_file(tmp_path: Path) -> None:
    data = data_dir(tmp_path)
    res, _ = run(config([FLAT], [BUY]), data, tmp_path / "a")
    venue, _ = run(config([], [BUY], costs={"fees": "venue"}), data, tmp_path / "b")
    path = res.run_dir / "charges.parquet"
    shutil.copy(path, venue.run_dir / "charges.parquet")
    with pytest.raises(RunError, match="did not use charges"):
        read_run(venue.run_dir)
    path.write_bytes(b"not parquet")
    with pytest.raises(RunError, match=r"charges\.parquet"):
        read_run(res.run_dir)
    path.unlink()
    with pytest.raises(RunError, match=r"missing charges\.parquet"):
        read_run(res.run_dir)


def test_bt_run_works_on_a_charges_config(tmp_path: Path) -> None:
    f = tmp_path / "c.toml"
    f.write_text(config_to_toml(config([FLAT], [BUY])))
    args = ["run", "--config", str(f), "--data-dir", str(data_dir(tmp_path))]
    res = CliRunner().invoke(app, [*args, "--runs-dir", str(tmp_path / "runs")])
    assert res.exit_code == 0, res.output
    assert "Charges (USDT)" in res.output


# --- identity --------------------------------------------------------------------------------


@pytest.mark.parametrize("tax", [False, True])
def test_fees_plus_charges_is_fees_paid_is_the_sum_of_lines(tmp_path: Path, tax: bool) -> None:
    rows = [
        row("brokerage", rate=0.005, max=20.0, intraday=False),
        row("brokerage", rate=0.0003, max=20.0, intraday=True),
        FLAT,
        DP,
        row("sales_tax", "charges", of=["brokerage", "flat"], rate=0.18),
    ]
    costs = {"tax": {"model": "per_disposal", "rate": 0.3, "withholding_rate": 0.01}}
    acts = [BUY, SELL, f"2023-03-07T00 {AAA} buy 4"]
    cfg = config(rows, acts, run={"close_at_end": True}, costs=costs if tax else None)
    res, got = run(cfg, data_dir(tmp_path), tmp_path / "runs")
    assert got.charges is not None
    fills = got.trades.filter(pl.col("event") == "fill")
    assert fills.height == 4
    paid = [
        -r["cash_flow"] - r["notional"] if r["side"] == "buy" else r["notional"] - r["cash_flow"]
        for r in fills.iter_rows(named=True)
    ]
    not_fee = [p - fee for p, fee in zip(paid, fills["fee"].to_list(), strict=True)]
    fees_paid = got.equity["fees_paid"][-1]
    assert sum(fills["fee"].to_list()) + sum(not_fee) == pytest.approx(fees_paid, rel=1e-9)
    assert sum(got.charges["amount"].to_list()) == pytest.approx(fees_paid, rel=1e-9)
    assert res.metrics["cost_fees_usdt"] == pytest.approx(fees_paid, rel=1e-9)
    by_name = [v for k, v in res.metrics.items() if k.startswith("charges_by_name.")]
    assert sum(by_name) == pytest.approx(fees_paid, rel=1e-9)
