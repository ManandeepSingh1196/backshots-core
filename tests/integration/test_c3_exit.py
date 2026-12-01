"""C3 exit: each downstream request maps to the tests that prove it.

The proofs already exist as goldens and integration tests. Each test here re-runs them by node id
in a fresh pytest process, so a renamed or deleted proof fails this file instead of passing quietly.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PROOFS: dict[str, tuple[str, ...]] = {
    "1_perp_tax": (
        "tests/golden/test_golden_perp_tax.py",
        "tests/integration/test_gate_run_e2e.py::test_perp_gate_with_tax_runs_end_to_end",
        "tests/integration/test_perp_run.py::test_perp_per_disposal_run_taxes_the_close_and_splits_the_report",
        "tests/golden/test_golden_tax.py",
        "tests/integration/test_tax_runs.py",
    ),
    "2_intraday": (
        "tests/integration/test_cli_data.py::test_fetch_intraday_timeframes_concurrency_is_byte_identical",
        "tests/golden/test_golden_intraday.py",
        "tests/unit/test_metrics.py::test_annualisation_per_timeframe",
        "tests/property/test_engine_props.py::test_history_and_funding_never_after_now_at_every_timeframe",
        "tests/property/test_engine_props.py::test_lookahead_canary_at_intraday_timeframes",
        "tests/integration/test_gate_intraday.py::test_gate_runs_end_to_end",
    ),
    "3_listing_delisting": ("tests/golden/test_golden_listing.py",),
    "4_same_step_proceeds": ("tests/golden/test_golden_same_step.py",),
    "5_signals": ("tests/integration/test_signals_run.py",),
    "6_opened_at": (
        "tests/unit/test_portfolio.py::test_opened_at_spot_lifecycle",
        "tests/unit/test_portfolio_perps.py::test_opened_at_perp_lifecycle_and_flip",
    ),
    "7_mixed_book": ("tests/golden/test_golden_mixed.py",),
    "8_liquidation_value": (
        "tests/integration/test_tax_runs.py::test_open_positions_report_the_liquidation_value",
        "tests/unit/test_research_report.py::test_gate_says_after_tax_is_the_liquidation_value_when_positions_stay_open",
        "tests/unit/test_gate_run.py::test_judged_after_tax_curve_ends_at_the_liquidation_value",
    ),
}


def _run(key: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *PROOFS[key]],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]


def test_request_1_perp_tax() -> None:
    _run("1_perp_tax")


def test_request_2_intraday_timeframes() -> None:
    _run("2_intraday")


def test_request_3_listing_and_delisting() -> None:
    _run("3_listing_delisting")


def test_request_4_same_step_proceeds() -> None:
    _run("4_same_step_proceeds")


def test_request_5_signals() -> None:
    _run("5_signals")


def test_request_6_opened_at() -> None:
    _run("6_opened_at")


def test_request_7_mixed_book() -> None:
    _run("7_mixed_book")


def test_request_8_liquidation_value() -> None:
    _run("8_liquidation_value")


def test_every_request_has_a_test() -> None:
    assert len(PROOFS) == 8
    for paths in PROOFS.values():
        for node in paths:
            assert (ROOT / node.split("::")[0]).is_file(), node
