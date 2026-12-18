"""A charges run end to end (ticket T116): pack rows, profile replacement, artefacts, report."""

import hashlib
import shutil
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from bt.core.errors import ConfigError
from bt.engine.backtest import run_backtest
from bt.runs.config import load_run_layers
from bt.runs.fingerprint import canonical_json
from bt.runs.reader import read_run
from bt.runs.writer import DETERMINISTIC_FILES
from tests.integration.test_calendar_run import TRADING, _catalog  # pyright: ignore[reportPrivateUsage]
from tests.support.examples import EXAMPLES_SOURCE

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "packs" / "example"
SETS = [
    "run.strategy=ma_cross",
    f'run.strategies=["{EXAMPLES_SOURCE}"]',
    "run.start=2025-06-30",
    "run.end=2025-07-11",
    "run.timeframe=1h",
    'universe.symbols=["AAAUSDT","BBBUSDT","CCCUSDT"]',
    "universe.kind=spot",
    "costs.slippage.model=fixed_bps",
    "costs.tax.model=none",
    "params.fast=3",
    "params.slow=8",
]
TOL = 1e-9


def _pack(tmp_path: Path) -> Path:
    pack = tmp_path / "pack-src"
    if pack.exists():
        return pack
    shutil.copytree(FIXTURE, pack)
    (pack / "pack.toml").write_text((pack / "pack.toml").read_text().replace("USD", "USDT"))
    (pack / "calendar.toml").write_text(
        'tz = "America/New_York"\nsessions = ["10:00-16:00"]\nholidays = [2025-07-04]\n'
    )
    # a per-order amount and a clamp, so every stage has lines
    with (pack / "charges.toml").open("a") as fh:
        fh.write(
            '\n[[charges]]\nname = "ticket"\napplies_to = ["spot"]\nside = "both"\n'
            'on = "per_order"\namount = 0.5\neffective_from = 2020-01-01\nsource = "s"\n'
        )
    return pack


def _go(tmp_path: Path, runs: str, *extra: str, profile: Path | None = None) -> Path:
    sets = [*SETS, f"market.pack={_pack(tmp_path)}", "costs.fees=charges", *extra]
    if profile is not None:
        sets.append(f"market.profile={profile}")
    cfg, sources, pack = load_run_layers(None, sets)
    res = run_backtest(
        cfg,
        data_dir=tmp_path / "data",
        runs_dir=tmp_path / runs,
        sources=sources,
        pack=pack,
    )
    return res.run_dir


def test_charges_run_writes_every_line_and_the_fee_total_matches(tmp_path: Path) -> None:
    _catalog(tmp_path / "data", TRADING)
    run_dir = _go(tmp_path, "runs")
    data = read_run(run_dir)
    assert data.charges is not None
    assert data.charges.height > 0
    ch = data.charges
    assert set(ch["origin"].to_list()) == {"pack"}
    assert set(ch["stage"].to_list()) >= {"fill", "order"}
    assert ch.columns == ["ts", "day", "stage", "name", "origin", "symbol", "order_id", "amount"]
    # fees in the metrics include every line, fills' fee column the fill-stage ones
    total = ch["amount"].sum()
    assert data.metrics["cost_fees_usdt"] == pytest.approx(total, abs=1e-7)
    fills = ch.filter(pl.col("stage") == "fill")["amount"].sum()
    assert data.trades.filter(pl.col("event") == "fill")["fee"].sum() == pytest.approx(
        fills, abs=1e-7
    )
    # per-name metrics and the report's Charges table
    by_name = ch.group_by("name").agg(pl.col("amount").sum())
    for name, amount in by_name.iter_rows():
        assert data.metrics[f"charges_by_name.{name}"] == pytest.approx(amount, abs=1e-7)
    assert data.metrics["intraday_adjustment_usdt"] == pytest.approx(
        ch.filter(pl.col("stage") == "intraday")["amount"].sum(), abs=1e-7
    )
    assert "Charges (USDT)" in data.report
    assert "brokerage" in data.report.split("Charges (USDT)")[1]
    assert "costs fees=charges" in data.report
    # the days are New York days: a line's day is its ts's date in that zone
    first = ch.row(0, named=True)
    assert first["day"] == first["ts"].astimezone(ZoneInfo("America/New_York")).date()


def test_the_saved_config_reproduces_the_run_hash_input(tmp_path: Path) -> None:
    _catalog(tmp_path / "data", TRADING)
    data = read_run(_go(tmp_path, "runs"))
    assert data.config.costs.fees == "charges"
    digest = hashlib.sha256(
        canonical_json(data.config.model_dump(mode="json")).encode()
    ).hexdigest()
    assert digest == data.meta.config_sha256


def test_two_runs_are_identical_down_to_the_charges_file(tmp_path: Path) -> None:
    _catalog(tmp_path / "data", TRADING)
    a, b = _go(tmp_path, "r1"), _go(tmp_path, "r2")
    for name in (*DETERMINISTIC_FILES, "charges.parquet"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    assert read_run(a).meta.hash8 == read_run(b).meta.hash8


def test_a_profile_row_replaces_the_pack_row_by_name_and_has_profile_origin(
    tmp_path: Path,
) -> None:
    _catalog(tmp_path / "data", TRADING)
    prof = tmp_path / "profile.toml"
    prof.write_text(
        '[costs]\nfees = "charges"\n[[costs.charges]]\nname = "brokerage"\n'
        'applies_to = ["spot"]\nside = "both"\non = "notional"\nrate = 0.002\n'
        "effective_from = 2020-01-01\n"
    )
    plain = read_run(_go(tmp_path, "r1"))
    run_dir = _go(tmp_path, "r2", profile=prof)
    data = read_run(run_dir)
    assert data.charges is not None
    assert plain.charges is not None
    origins = dict(data.charges.select("name", "origin").unique().iter_rows())
    assert origins["brokerage"] == "profile"
    assert origins["sales_tax"] == "pack"
    assert origins["ticket"] == "pack"
    assert data.sources is not None
    assert data.sources["costs.charges"] == "profile"
    # a fill-stage brokerage line is 0.002 of its fill's notional
    f = data.trades.filter(pl.col("event") == "fill").row(0, named=True)
    line = data.charges.filter(
        (pl.col("stage") == "fill")
        & (pl.col("name") == "brokerage")
        & (pl.col("order_id") == f["order_id"])
    ).row(0, named=True)
    assert line["amount"] == pytest.approx(0.002 * f["notional"], abs=1e-9)
    assert data.metrics["cost_fees_usdt"] != pytest.approx(
        plain.metrics["cost_fees_usdt"], abs=1e-6
    )


def test_venue_runs_write_no_charges_file_and_no_charge_metrics(tmp_path: Path) -> None:
    _catalog(tmp_path / "data", TRADING)
    cfg, sources, _ = load_run_layers(None, SETS)
    run_dir = run_backtest(
        cfg, data_dir=tmp_path / "data", runs_dir=tmp_path / "runs", sources=sources
    ).run_dir
    assert not (run_dir / "charges.parquet").exists()
    data = read_run(run_dir)
    assert data.charges is None
    assert not [k for k in data.metrics if k.startswith(("charges_", "intraday_adjustment"))]
    assert "Charges (USDT)" not in data.report
    assert "charges" not in (run_dir / "config.toml").read_text()


def test_charges_with_a_pack_id_but_no_pack_is_refused_before_any_data(tmp_path: Path) -> None:
    cfg, sources, _ = load_run_layers(
        None, [*SETS, f"market.pack={_pack(tmp_path)}", "costs.fees=charges"]
    )
    with pytest.raises(ConfigError, match="needs that pack"):
        run_backtest(
            cfg, data_dir=tmp_path / "no-data", runs_dir=tmp_path / "runs", sources=sources
        )


def test_a_pack_that_is_not_the_configs_pack_is_refused_before_any_data(tmp_path: Path) -> None:
    cfg, sources, pack = load_run_layers(
        None, [*SETS, f"market.pack={_pack(tmp_path)}", "costs.fees=charges"]
    )
    assert pack is not None
    from dataclasses import replace

    wrong = replace(pack, version="9.9.9")
    with pytest.raises(ConfigError, match="needs that pack"):
        run_backtest(
            cfg,
            data_dir=tmp_path / "no-data",
            runs_dir=tmp_path / "runs",
            sources=sources,
            pack=wrong,
        )


def test_fixed_prices_known_orders_and_hand_computed_amounts(tmp_path: Path) -> None:
    """Golden-fixture bars (daily AAAUSDT 2024-01-01..05), BuyOnce 5 AAA, slippage 10 bps, one
    pack row brokerage 0.0004 on notional. Hand-computed:
      buy decided day 1, filled day 2 at open 102 * 1.001 = 102.102: notional 510.51,
        brokerage 0.0004 * 510.51 = 0.204204
      closed at the end (day 5) at close 114 * 0.999 = 113.886: notional 569.43,
        brokerage 0.0004 * 569.43 = 0.227772
      fees 0.431976; cash 1000 - 510.51 - 0.204204 + 569.43 - 0.227772 = 1058.488024
    """
    from datetime import UTC, datetime

    from tests.support.buy_once import BuyOnce  # registers test_buy_once
    from tests.support.make_golden_fixture import FIXTURE_DIR

    assert BuyOnce is not None
    pack = tmp_path / "pack"
    shutil.copytree(FIXTURE, pack)
    (pack / "pack.toml").write_text((pack / "pack.toml").read_text().replace("USD", "USDT"))
    (pack / "charges.toml").write_text(
        '[[charges]]\nname = "brokerage"\napplies_to = ["spot"]\nside = "both"\n'
        'on = "notional"\nrate = 0.0004\neffective_from = 2020-01-01\nsource = "s"\n'
    )
    cfg_file = tmp_path / "run.toml"
    cfg_file.write_text(
        '[run]\nstrategy = "test_buy_once"\nstart = 2024-01-01\nend = 2024-01-05\n'
        'initial_equity = 1000\n[universe]\nsymbols = ["BBBUSDT", "AAAUSDT"]\nkind = "spot"\n'
        "[params]\nbuys = { AAAUSDT = 5.0 }\n"
        '[costs]\nfees = "charges"\n[costs.slippage]\nmodel = "fixed_bps"\nbps = 10\n'
        f'[market]\npack = "{pack}"\n'
    )
    cfg, sources, loaded = load_run_layers(cfg_file, ())
    res = run_backtest(
        cfg, data_dir=FIXTURE_DIR, runs_dir=tmp_path / "runs", sources=sources, pack=loaded
    )
    data = read_run(res.run_dir)
    assert data.charges is not None
    lines = list(data.charges.iter_rows(named=True))
    assert [(r["ts"], r["stage"], r["name"], r["origin"]) for r in lines] == [
        (datetime(2024, 1, 2, tzinfo=UTC), "fill", "brokerage", "pack"),
        (datetime(2024, 1, 5, tzinfo=UTC), "fill", "brokerage", "pack"),
    ]
    assert [r["amount"] for r in lines] == pytest.approx([0.204204, 0.227772], abs=1e-9)
    assert data.metrics["cost_fees_usdt"] == pytest.approx(0.431976, abs=1e-9)
    assert data.metrics["charges_by_name.brokerage"] == pytest.approx(0.431976, abs=1e-9)
    assert data.metrics["final_equity_usdt_after_tax"] == pytest.approx(1058.488024, abs=1e-9)
    assert data.equity["cash"].to_list()[-1] == pytest.approx(1058.488024, abs=1e-9)
    assert data.trades.filter(pl.col("event") == "fill")["fee"].to_list() == pytest.approx(
        [0.204204, 0.227772], abs=1e-9
    )
