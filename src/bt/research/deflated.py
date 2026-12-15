"""Deflated Sharpe ratio (Bailey and Lopez de Prado). Pure maths, no I/O."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Final

from bt.core.errors import InvariantError

EULER_GAMMA: Final = 0.5772156649015329
_REL_SPREAD_TOL: Final = 1e-12


@dataclass(frozen=True, slots=True)
class DeflatedSharpe:
    """Sharpe of one return series, deflated for the number of trials.

    Invariants: `n_trials >= 1`; `sr0_annual == 0.0` and `dsr == psr` when
    `deflated` is False; `psr` and `dsr` are NaN together with undefined moments.
    """

    sharpe_annual: float
    sr0_annual: float
    psr: float
    dsr: float
    n_trials: int
    n_obs: int
    skew: float
    kurtosis: float
    deflated: bool


def _psr(sr: float, x: float, t: int, g3: float, g4: float) -> float:
    radicand = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr
    if not radicand > 0.0:
        return math.nan
    return NormalDist().cdf((sr - x) * math.sqrt(t - 1) / math.sqrt(radicand))


def _sr0(finite: list[float], n_trials: int, periods_per_year: float) -> float:
    scale = math.sqrt(periods_per_year)
    per = [s / scale for s in finite]
    mean = sum(per) / len(per)
    var = sum((s - mean) ** 2 for s in per) / (len(per) - 1)
    if var == 0.0:
        return 0.0
    nd = NormalDist()
    return math.sqrt(var) * (
        (1.0 - EULER_GAMMA) * nd.inv_cdf(1.0 - 1.0 / n_trials)
        + EULER_GAMMA * nd.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    )


def deflated_sharpe(
    returns: Sequence[float],
    trial_sharpes: Sequence[float],
    n_trials: int,
    periods_per_year: float,
) -> DeflatedSharpe:
    """Probabilistic and deflated Sharpe of `returns` given `n_trials` tried."""
    finite = [s for s in trial_sharpes if math.isfinite(s)]
    if n_trials < 1:
        raise InvariantError(f"n_trials must be >= 1, got {n_trials}")
    if n_trials < len(finite):
        raise InvariantError(f"n_trials {n_trials} below finite trial count {len(finite)}")
    if periods_per_year < 1:
        raise InvariantError(f"periods_per_year must be >= 1, got {periods_per_year}")
    if not all(math.isfinite(r) for r in returns):
        raise InvariantError("returns must all be finite")

    t = len(returns)
    nan = math.nan
    if t < 3:
        return DeflatedSharpe(nan, 0.0, nan, nan, n_trials, t, nan, nan, False)
    m = sum(returns) / t
    ss = sum((r - m) ** 2 for r in returns)
    s0 = math.sqrt(ss / t)
    s1 = math.sqrt(ss / (t - 1))
    if s0 <= _REL_SPREAD_TOL * abs(m) or s0 == 0.0:
        return DeflatedSharpe(nan, 0.0, nan, nan, n_trials, t, nan, nan, False)
    sr = m / s1
    g3 = sum((r - m) ** 3 for r in returns) / t / s0**3
    g4 = sum((r - m) ** 4 for r in returns) / t / s0**4
    sharpe_annual = sr * math.sqrt(periods_per_year)

    psr = _psr(sr, 0.0, t, g3, g4)
    deflated = n_trials > 1 and len(finite) >= 2
    if not deflated:
        return DeflatedSharpe(sharpe_annual, 0.0, psr, psr, n_trials, t, g3, g4, False)
    sr0 = _sr0(finite, n_trials, periods_per_year)
    dsr = _psr(sr, sr0, t, g3, g4)
    return DeflatedSharpe(
        sharpe_annual, sr0 * math.sqrt(periods_per_year), psr, dsr, n_trials, t, g3, g4, True
    )
