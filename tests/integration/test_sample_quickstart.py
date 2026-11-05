"""Bundled synthetic sample data: reproducible bytes and an offline quick start."""

import importlib.util
import socket
from pathlib import Path

import pytest
from typer.testing import CliRunner

from bt.cli.main import app

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
runner = CliRunner()


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise AssertionError("network access in the quick-start test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def test_regenerated_sample_bytes_equal_committed_files() -> None:
    spec = importlib.util.spec_from_file_location(
        "generate_sample", EXAMPLES / "generate_sample.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rendered: dict[str, str] = module.render()
    assert len(rendered) == 2
    for name, text in rendered.items():
        assert (EXAMPLES / "data" / name).read_bytes() == text.encode("utf-8")
        assert "synthetic" in text.splitlines()[1]


def test_quick_start_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for symbol in ("SAMPLEAUSDT", "SAMPLEBUSDT"):
        res = runner.invoke(
            app,
            [
                "data",
                "import",
                str(EXAMPLES / "data" / f"{symbol}_1d.csv"),
                "--symbol",
                symbol,
                "--market",
                "spot",
                "--timeframe",
                "1d",
                "--source",
                "sample",
                "--columns",
                "ts=time_ms,open=open,high=high,low=low,close=close,volume=volume",
                "--ts-unit",
                "ms",
            ],
        )
        assert res.exit_code == 0, res.output
    res = runner.invoke(
        app, ["data", "instruments-import", str(EXAMPLES / "data/instruments.toml")]
    )
    assert res.exit_code == 0, res.output
    res = runner.invoke(app, ["run", "--config", str(EXAMPLES / "sample.toml")])
    assert res.exit_code == 0, res.output
    runs = [p for p in (tmp_path / "runs").iterdir() if not p.name.startswith(".")]
    assert len(runs) == 1
    assert (runs[0] / "meta.json").is_file()
