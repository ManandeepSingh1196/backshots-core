"""Deflated Sharpe: hand-computed fixture and edge cases."""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bt.core.errors import InvariantError
from bt.research.deflated import (
    EULER_GAMMA,
    _psr,  # pyright: ignore[reportPrivateUsage]
    deflated_sharpe,
)

R = [0.02, -0.01, 0.03, 0.00, 0.01, -0.02, 0.04, 0.01]
TOL = 1e-9


def test_euler_gamma() -> None:
    assert pytest.approx(0.5772156649015329, abs=1e-15) == EULER_GAMMA


def test_sharpe_annual_and_moments() -> None:
    out = deflated_sharpe(R, [], 1, 365)
    assert out.sharpe_annual == pytest.approx(0.5 * math.sqrt(365), abs=TOL)
    assert out.skew == pytest.approx(0.0, abs=TOL)
    assert out.kurtosis == pytest.approx(2.0, abs=TOL)
    assert out.n_obs == 8


def test_psr() -> None:
    out = deflated_sharpe(R, [1.0, 1.5, 2.0], 3, 365)
    assert out.psr == pytest.approx(0.9003201429, abs=TOL)


def test_dsr_three_trials() -> None:
    out = deflated_sharpe(R, [1.0, 1.5, 2.0], 3, 365)
    assert out.deflated
    assert out.n_trials == 3
    assert out.sr0_annual == pytest.approx(0.4264022481, abs=TOL)
    assert out.dsr == pytest.approx(0.8899177265, abs=TOL)


def test_dsr_28_trials_lower() -> None:
    a = deflated_sharpe(R, [1.0, 1.5, 2.0], 3, 365)
    b = deflated_sharpe(R, [1.0, 1.5, 2.0], 28, 365)
    assert b.sr0_annual == pytest.approx(1.0223988648, abs=TOL)
    assert b.dsr == pytest.approx(0.8741062444, abs=TOL)
    assert b.dsr < a.dsr


def test_single_trial_not_deflated() -> None:
    out = deflated_sharpe(R, [1.0], 1, 365)
    assert not out.deflated
    assert out.sr0_annual == 0.0
    assert out.dsr == out.psr == pytest.approx(0.9003201429, abs=TOL)


def test_fewer_than_two_finite_not_deflated() -> None:
    out = deflated_sharpe(R, [1.0, math.nan], 5, 365)
    assert not out.deflated
    assert out.n_trials == 5
    assert out.dsr == out.psr


def test_nan_trial_dropped_but_counted() -> None:
    out = deflated_sharpe(R, [1.0, math.nan, 2.0], 3, 365)
    ref = deflated_sharpe(R, [1.0, 2.0], 3, 365)
    assert out.n_trials == 3
    assert out.deflated
    assert out.dsr == pytest.approx(ref.dsr, abs=TOL)
    assert out.sr0_annual == pytest.approx(ref.sr0_annual, abs=TOL)
    # V = 0.5 / 365 differs from the three-value case
    three = deflated_sharpe(R, [1.0, 1.5, 2.0], 3, 365)
    assert out.sr0_annual != pytest.approx(three.sr0_annual, abs=1e-6)


def test_zero_variance_trials() -> None:
    out = deflated_sharpe(R, [1.0, 1.0, 1.0], 3, 365)
    assert out.deflated
    assert out.sr0_annual == 0.0
    assert out.dsr == pytest.approx(out.psr, abs=TOL)


def test_short_returns_nan() -> None:
    out = deflated_sharpe([0.01, 0.02], [1.0, 2.0], 2, 365)
    assert math.isnan(out.psr)
    assert math.isnan(out.dsr)


def test_constant_returns_nan() -> None:
    out = deflated_sharpe([0.01] * 6, [1.0, 2.0], 2, 365)
    assert math.isnan(out.psr)
    assert math.isnan(out.dsr)
    assert math.isnan(out.skew)
    assert math.isnan(out.kurtosis)


def test_non_positive_radicand_nan() -> None:
    # Unreachable from real data (g4 >= g3^2 + 1 keeps it >= 0 except degenerate
    # two-point cases), so exercise the guard directly.
    assert math.isnan(_psr(1.0, 0.0, 10, 2.0, 1.0))
    assert math.isnan(_psr(1.0, 0.0, 10, 3.0, 1.0))


def test_errors() -> None:
    with pytest.raises(InvariantError):
        deflated_sharpe(R, [1.0], 0, 365)
    with pytest.raises(InvariantError):
        deflated_sharpe(R, [1.0, 2.0, 3.0], 2, 365)
    with pytest.raises(InvariantError):
        deflated_sharpe([*R, math.nan], [1.0], 1, 365)
    with pytest.raises(InvariantError):
        deflated_sharpe(R, [1.0], 1, 0)


@given(
    n1=st.integers(min_value=3, max_value=500),
    n2=st.integers(min_value=3, max_value=500),
)
def test_dsr_non_increasing_in_trials(n1: int, n2: int) -> None:
    lo, hi = sorted((n1, n2))
    a = deflated_sharpe(R, [1.0, 1.5, 2.0], lo, 365)
    b = deflated_sharpe(R, [1.0, 1.5, 2.0], hi, 365)
    assert b.dsr <= a.dsr + 1e-12


def test_float_periods_per_year() -> None:
    out = deflated_sharpe(R, [1.0, 1.5, 2.0], 3, 251.5)
    assert out.sharpe_annual == pytest.approx(
        deflated_sharpe(R, [1.0, 1.5, 2.0], 3, 365).sharpe_annual * math.sqrt(251.5 / 365),
        rel=1e-12,
    )
