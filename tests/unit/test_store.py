"""write_research: atomic directory, naming, error mapping (ticket T058)."""

import json
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from bt.core.errors import RunError
from bt.research.store import VOLATILE_FILES, write_research
from bt.runs.config import RunConfig, load_config

T0 = datetime(2024, 5, 6, 7, 8, tzinfo=UTC)


def cfg() -> RunConfig:
    return load_config(
        None,
        [
            "run.strategy=ma_cross",
            "run.start=2023-03-01",
            "run.end=2023-12-31",
            'universe.symbols=["BTCUSDT"]',
            "universe.kind=spot",
        ],
    )


def write(root: Path, key: int = 1) -> Path:
    return write_research(
        root,
        "sweep",
        cfg(),
        {"k": key},
        "ab" * 32,
        T0,
        frames={"results": pl.DataFrame({"index": [0, 1]})},
        summary={"n": 1},
        report="hi\n",
    )


def test_success_layout_and_no_tmp(tmp_path: Path) -> None:
    p = write(tmp_path)
    assert p.parent == tmp_path
    assert p.name.startswith("2024-05-06T0708_sweep-ma_cross_")
    assert sorted(f.name for f in p.iterdir()) == [
        "config.toml",
        "meta.json",
        "report.txt",
        "results.parquet",
        "summary.json",
    ]
    assert not [f for f in tmp_path.iterdir() if f.name.endswith(".tmp")]
    meta = json.loads((p / "meta.json").read_text())
    assert meta["kind"] == "sweep"
    assert meta["hash8"] in p.name
    assert VOLATILE_FILES == ("meta.json",)
    assert (p / "summary.json").read_text() == '{"n":1}\n'


def test_same_minute_gets_suffix_and_key_changes_hash(tmp_path: Path) -> None:
    a, b, c = write(tmp_path), write(tmp_path), write(tmp_path, key=2)
    assert b.name == a.name + "-2"
    assert c.name.split("_")[-1] != a.name.split("_")[-1]


def test_oserror_becomes_run_error(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(RunError):
        write(blocker)
