"""`bt run` with a market pack (ticket T113)."""

import hashlib
import shutil
from pathlib import Path

from typer.testing import CliRunner

from bt.cli.main import app
from bt.runs.config import load_config
from bt.runs.fingerprint import canonical_json
from bt.runs.reader import read_run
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
runner = CliRunner()


def _pack(tmp_path: Path) -> Path:
    pack = tmp_path / "pack-src"
    shutil.copytree(FIXTURE, pack)
    (pack / "pack.toml").write_text((pack / "pack.toml").read_text().replace("USD", "USDT"))
    (pack / "calendar.toml").write_text(
        'tz = "America/New_York"\nsessions = ["10:00-16:00"]\nholidays = [2025-07-04]\n'
    )
    return pack


def _run(tmp_path: Path, *extra: str) -> Path:
    args = ["run", "--data-dir", str(tmp_path / "data"), "--runs-dir", str(tmp_path / "runs")]
    for s in [*SETS, *extra]:
        args += ["--set", s]
    res = runner.invoke(app, args)
    assert res.exit_code == 0, res.output
    (run_dir,) = (tmp_path / "runs").iterdir()
    return run_dir


def test_run_copies_pack_and_reproduces_from_saved_config(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    _catalog(tmp_path / "data", TRADING)
    run_dir = _run(tmp_path, f"market.pack={pack}")
    for name in ("pack.toml", "calendar.toml", "SOURCES.md"):
        assert (run_dir / "pack" / name).read_bytes() == (pack / name).read_bytes()
    assert sorted(p.name for p in (run_dir / "pack").iterdir()) == [
        "SOURCES.md",
        "calendar.toml",
        "charges.toml",
        "pack.toml",
    ]
    data = read_run(run_dir)
    assert data.sources is not None
    assert data.sources["market.pack_id"] == "set"
    assert data.config.market.pack_id is not None
    assert str(pack) not in (run_dir / "config.toml").read_text()
    # the saved config alone gives the same hash input
    again = load_config(run_dir / "config.toml")
    assert again.model_dump_json() == data.config.model_dump_json()
    digest = hashlib.sha256(canonical_json(again.model_dump(mode="json")).encode()).hexdigest()
    assert digest == data.meta.config_sha256  # meta.json's hash input, from the saved config alone


def test_run_without_pack_has_no_pack_dir(tmp_path: Path) -> None:
    _catalog(tmp_path / "data", TRADING)
    run_dir = _run(tmp_path)
    assert not (run_dir / "pack").exists()
    assert "pack" not in (run_dir / "config.toml").read_text()
