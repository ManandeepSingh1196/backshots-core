"""`bt run` with a user profile (ticket T114)."""

from pathlib import Path

import pytest

from bt.runs.config import load_config
from bt.runs.reader import read_run
from tests.integration.test_calendar_run import TRADING, _catalog  # pyright: ignore[reportPrivateUsage]
from tests.integration.test_packs_run import _run  # pyright: ignore[reportPrivateUsage]


def test_run_saves_profile_values_not_its_path(tmp_path: Path) -> None:
    prof = tmp_path / "me.toml"
    prof.write_text("[run]\ninitial_equity = 4321\n")
    _catalog(tmp_path / "data", TRADING)
    run_dir = _run(tmp_path, f"market.profile={prof}")
    data = read_run(run_dir)
    assert data.config.run.initial_equity == pytest.approx(4321.0, abs=1e-9)
    assert data.sources is not None
    assert data.sources["run.initial_equity"] == "profile"
    assert "me.toml" not in (run_dir / "config.toml").read_text()
    assert load_config(run_dir / "config.toml").model_dump_json() == data.config.model_dump_json()
