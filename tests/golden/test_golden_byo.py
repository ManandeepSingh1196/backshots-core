"""Plug-and-play exit test: own CSV + own instruments file + own strategy folder, end to end.

Every expected number is hand-computed from the literals below, never read from engine output.

Data (tests/fixtures/byo/ohlcv.csv), daily bars 2023-01-01..06, ms epoch open times:
  open  300 400 420 450 480 490
  close 300 410 430 460 490 500
Instrument MYCOINUSDT: spot, qty_step 1e-8 (default), taker_fee 0.002.
Slippage 10 bps, equity 10000.

Strategy buy_half decides on d1 (close 300): qty = floor_8(10000 * 0.5 / 300) = 16.66666666
  (5000/300 = 16.666666666...). The order fills at the d2 open 400 plus 10 bps = 400.4:
  buy notional   16.66666666 * 400.4  = 6673.333330664
  buy fee        0.002 * 6673.333330664 = 13.346666661328
  buy slippage   16.66666666 * 0.4    = 6.666666664
close_at_end sells everything at the d6 close 500 minus 10 bps = 499.5:
  sell notional  16.66666666 * 499.5  = 8324.99999667
  sell fee       0.002 * 8324.99999667 = 16.64999999334
  sell slippage  16.66666666 * 0.5    = 8.33333333
Totals: fees 29.996666654668; slippage 14.999999994; n_fills 2.
Final equity (pre-tax) = 10000 - 6673.333330664 - 13.346666661328 + 8324.99999667 - 16.64999999334
                       = 11621.669999351332.
per_disposal (30% + 4% surcharge = 31.2%, fees not deductible): gain = 16.66666666 * (499.5 - 400.4)
  = 16.66666666 * 99.1 = 1651.666666006; tax = 0.312 * 1651.666666006 = 515.319999793872.
  withholding 1% of gross = 83.2499999667 is withheld and not yet released (fiscal year ends
  2023-03-31),
  so after-tax equity = 11621.669999351332 - 515.319999793872 = 11106.34999955746.
"""

import json
import re
import socket
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from bt.cli.main import app
from bt.runs.reader import read_run
from bt.strategy import registry
from tests.support.tax_settings import PER_DISPOSAL_SET

TOL = 1e-9
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "byo"
runner = CliRunner()

FEES = 29.996666654668
SLIPPAGE = 14.999999994
FINAL_PRE_TAX = 11621.669999351332
TAX = 515.319999793872
FINAL_AFTER_TAX = 11106.34999955746

RUN_SETS = (
    "run.start=2023-01-01",
    "run.end=2023-01-06",
    "run.close_at_end=true",
    'run.strategy="buy_half"',
    'universe.symbols=["MYCOINUSDT"]',
    'universe.kind="spot"',
    'data.source="mysrc"',
    'costs.slippage={model="fixed_bps",bps=10}',
    'costs.tax={model="none"}',
    'costs.ramp={model="none"}',
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise AssertionError("network access in a golden test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The user strategy must not stay registered or imported after the test."""
    reg = dict(registry._REGISTRY)  # pyright: ignore[reportPrivateUsage]
    loaded = dict(registry._LOADED)  # pyright: ignore[reportPrivateUsage]
    hashes = dict(registry._HASHES)  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(registry, "_REGISTRY", reg)
    monkeypatch.setattr(registry, "_LOADED", loaded)
    monkeypatch.setattr(registry, "_HASHES", hashes)
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith("bt_user_"):
            del sys.modules[name]


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A cwd with no strategies/ directory, holding the imported catalog."""
    cwd = tmp_path / "work"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    data = cwd / "data"
    res = runner.invoke(
        app,
        [
            "data",
            "import",
            str(FIXTURE / "ohlcv.csv"),
            "--symbol",
            "MYCOINUSDT",
            "--market",
            "spot",
            "--timeframe",
            "1d",
            "--source",
            "mysrc",
            "--columns",
            "ts=time_ms,open=o,high=h,low=l,close=c,volume=vol",
            "--ts-unit",
            "ms",
            "--data-dir",
            str(data),
        ],
    )
    assert res.exit_code == 0, res.output
    res = runner.invoke(
        app,
        ["data", "instruments-import", str(FIXTURE / "instruments.toml"), "--data-dir", str(data)],
    )
    assert res.exit_code == 0, res.output
    assert not (cwd / "strategies").exists()
    return cwd


def run_cli(cwd: Path, runs: str, *extra: str) -> Path:
    args = ["run", "--strategies", str(FIXTURE / "strategies")]
    for s in (*RUN_SETS, *extra):
        args += ["--set", s]
    args += ["--data-dir", str(cwd / "data"), "--runs-dir", str(cwd / runs)]
    res = runner.invoke(app, args)
    assert res.exit_code == 0, res.output
    match = re.search(r"^run dir: (.+)$", res.stdout, flags=re.MULTILINE)
    assert match is not None, res.stdout
    run_dir = Path(match.group(1).strip())
    assert run_dir.is_dir()
    return run_dir


def test_byo_run_matches_hand_numbers(workspace: Path) -> None:
    data = read_run(run_cli(workspace, "runs"))
    m = data.metrics
    assert m["cost_fees_usdt"] == pytest.approx(FEES, abs=TOL)
    assert m["cost_slippage_usdt"] == pytest.approx(SLIPPAGE, abs=TOL)
    assert m["n_fills"] == pytest.approx(2.0, abs=TOL)
    assert m["cost_tax_usdt"] == pytest.approx(0.0, abs=TOL)
    assert data.equity["equity_pre_tax"][-1] == pytest.approx(FINAL_PRE_TAX, abs=TOL)
    assert data.equity["equity_after_tax"][-1] == pytest.approx(FINAL_PRE_TAX, abs=TOL)
    buy, sell = data.trades.row(0, named=True), data.trades.row(1, named=True)
    assert buy["price"] == pytest.approx(400.4, abs=TOL)
    assert buy["notional"] == pytest.approx(6673.333330664, abs=TOL)
    assert sell["price"] == pytest.approx(499.5, abs=TOL)
    assert sell["notional"] == pytest.approx(8324.99999667, abs=TOL)
    meta = json.loads((data.run_dir / "meta.json").read_text(encoding="utf-8"))
    assert [
        Path(f["path"]).name
        for f in meta["strategy_files"]
        if not f["module"].startswith("bt.examples")
    ] == ["buy_half.py"]


def test_byo_per_disposal_tax_matches_hand_numbers(workspace: Path) -> None:
    data = read_run(run_cli(workspace, "runs", PER_DISPOSAL_SET))
    m = data.metrics
    assert m["cost_tax_usdt"] == pytest.approx(TAX, abs=TOL)
    assert m["cost_tax_usdt"] > 0.0
    assert data.equity["equity_pre_tax"][-1] == pytest.approx(FINAL_PRE_TAX, abs=TOL)
    assert data.equity["equity_after_tax"][-1] == pytest.approx(FINAL_AFTER_TAX, abs=TOL)
    pre, after = data.equity["equity_pre_tax"][-1], data.equity["equity_after_tax"][-1]
    assert pre - after == pytest.approx(TAX, abs=TOL)
    assert m["withheld_held_end_usdt"] == pytest.approx(83.2499999667, abs=TOL)


def test_byo_rerun_is_identical(workspace: Path) -> None:
    a = run_cli(workspace, "runs_a")
    b = run_cli(workspace, "runs_b")
    assert a.name == b.name
    names = sorted(p.name for p in a.iterdir())
    assert names == sorted(p.name for p in b.iterdir())
    clock = ("started_at", "finished_at", "wall_seconds")
    meta_a = json.loads((a / "meta.json").read_text(encoding="utf-8"))
    meta_b = json.loads((b / "meta.json").read_text(encoding="utf-8"))
    for key in clock:
        meta_a.pop(key)
        meta_b.pop(key)
    assert meta_a == meta_b
    for name in names:
        if name == "meta.json":
            continue
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_fixture_strategy_is_not_copied_into_cwd(workspace: Path) -> None:
    run_cli(workspace, "runs")
    assert not (workspace / "strategies").exists()
