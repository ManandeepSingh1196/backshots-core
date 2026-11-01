"""Stress scenario table and run_stress argument checks (ticket T060)."""

from pathlib import Path

import pytest

import bt.research.stress as stress_mod
from bt.core.errors import ConfigError, DataSplitError
from bt.research.simulate import BASELINE, StressScenario
from bt.research.stress import (
    GATE_SCENARIO,
    GATE_SCENARIOS,
    SCENARIOS,
    get_scenario,
    run_stress,
    stress_folds,
)
from bt.runs.config import RunConfig, load_config

CFG_ARGS = [
    "run.strategy=ma_cross",
    "run.start=2023-01-01",
    "run.end=2023-12-31",
    'universe.symbols=["BTCUSDT"]',
    "universe.kind=spot",
]


def cfg(*extra: str) -> RunConfig:
    return load_config(None, [*CFG_ARGS, *extra])


def test_scenarios_table() -> None:
    expected = (
        StressScenario("fees_2x", fee_mult=2.0),
        StressScenario("slippage_2x", slippage_mult=2.0),
        StressScenario("fees_slippage_2x", fee_mult=2.0, slippage_mult=2.0),
        StressScenario("delay_1bar", extra_delay_bars=1),
        StressScenario("volume_slippage", volume_slippage=True),
        StressScenario("taker_limit_fills", taker_only=True),
    )
    assert expected == SCENARIOS


def test_gate_scenarios() -> None:
    assert GATE_SCENARIOS == (
        "fees_2x",
        "slippage_2x",
        "fees_slippage_2x",
        "delay_1bar",
        "volume_slippage",
    )
    assert GATE_SCENARIO in GATE_SCENARIOS
    s = get_scenario(GATE_SCENARIO)
    assert s.fee_mult == 2.0
    assert s.slippage_mult == 2.0


def test_get_scenario() -> None:
    assert get_scenario("delay_1bar").extra_delay_bars == 1
    with pytest.raises(ConfigError):
        get_scenario("nope")


def test_baseline_and_duplicate_names_rejected(tmp_path: Path) -> None:
    for bad in ((BASELINE,), (SCENARIOS[0], SCENARIOS[0])):
        with pytest.raises(ConfigError):
            run_stress(cfg(), scenarios=bad, data_dir=tmp_path / "x", research_dir=tmp_path / "o")
    assert not (tmp_path / "o").exists()


def test_budget_before_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def spy(*a: object, **k: object) -> list[object]:
        calls.append(1)
        return []

    monkeypatch.setattr(stress_mod, "run_jobs", spy)
    with pytest.raises(ConfigError):
        run_stress(cfg(), data_dir=tmp_path / "x", research_dir=tmp_path / "o", max_runs=6)
    assert calls == []
    assert not (tmp_path / "o").exists()


def test_run_stress_default_access_rejects_late_window(tmp_path: Path) -> None:
    with pytest.raises(DataSplitError):
        run_stress(cfg("run.end=2024-01-31"), data_dir=tmp_path / "x", research_dir=tmp_path / "o")
    assert not (tmp_path / "o").exists()


def test_stress_folds_rejects_late_window_before_any_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def spy(*a: object, **k: object) -> list[object]:
        calls.append(1)
        return []

    monkeypatch.setattr(stress_mod, "run_jobs", spy)
    ok = cfg()
    late = cfg("run.start=2025-06-01", "run.end=2026-01-01")
    with pytest.raises(DataSplitError):
        stress_folds([ok, late], [BASELINE], data_dir=tmp_path)
    assert calls == []
