"""Promotion gate evaluation (DESIGN §8, INTERFACES §17.6).

Pure: turns evidence into seven gate items and a verdict. The thresholds live
here and nowhere else in ``bt.research``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Literal

from bt.core.errors import ConfigError, ResearchError


@dataclass(frozen=True, slots=True)
class GateThresholds:
    """Gate thresholds. Immutable and validated; the field values are defaults, not mandates.

    Invariants: all finite; ``max_oos_drawdown`` in (0, 1]; ``stability_tolerance`` >= 0;
    ``n_regimes`` >= 1; ``0 <= min_positive_regimes <= n_regimes``;
    ``max_btc_correlation`` in [-1, 1].
    """

    min_oos_sharpe: float = 0.8
    max_oos_drawdown: float = 0.35
    min_stress_sharpe: float = 0.4
    max_btc_correlation: float = 0.5
    stability_tolerance: float = 0.30
    min_positive_regimes: int = 3
    n_regimes: int = 4

    def __post_init__(self) -> None:
        floats = (
            self.min_oos_sharpe,
            self.max_oos_drawdown,
            self.min_stress_sharpe,
            self.max_btc_correlation,
            self.stability_tolerance,
        )
        if not all(math.isfinite(v) for v in floats):
            raise ConfigError(f"gate thresholds must be finite, got {self}")
        if not 0.0 < self.max_oos_drawdown <= 1.0:
            raise ConfigError(f"max_oos_drawdown must be in (0, 1], got {self.max_oos_drawdown}")
        if self.stability_tolerance < 0.0:
            raise ConfigError(f"stability_tolerance must be >= 0, got {self.stability_tolerance}")
        if self.n_regimes < 1:
            raise ConfigError(f"n_regimes must be >= 1, got {self.n_regimes}")
        if not 0 <= self.min_positive_regimes <= self.n_regimes:
            raise ConfigError(
                f"min_positive_regimes must be in [0, {self.n_regimes}], "
                f"got {self.min_positive_regimes}"
            )
        if not -1.0 <= self.max_btc_correlation <= 1.0:
            raise ConfigError(
                f"max_btc_correlation must be in [-1, 1], got {self.max_btc_correlation}"
            )


GATE_THRESHOLDS: Final = GateThresholds()

GateStatus = Literal["pass", "fail", "n/a"]
GateItemId = Literal[
    "no_liquidation",
    "oos_sharpe",
    "oos_max_drawdown",
    "stress_sharpe",
    "btc_relative",
    "stability",
    "regimes",
]


@dataclass(frozen=True, slots=True)
class Measure:
    """A pre-tax and an after-tax reading of one quantity."""

    pre_tax: float
    after_tax: float


@dataclass(frozen=True, slots=True)
class GateEvidence:
    """Everything the gate judges. ``selection_sharpe`` is carried, never judged."""

    tax_model: str
    n_runs: int
    n_perp_runs: int
    n_liquidated_runs: int
    oos_sharpe: Measure
    oos_max_drawdown: Measure
    selection_sharpe: Measure
    stress_sharpe: Measure
    btc_sharpe: float
    btc_correlation: Measure
    stability_passed: Measure
    regime_returns: tuple[Measure, ...]


@dataclass(frozen=True, slots=True)
class GateItem:
    """One gate item: its status, the judged value and the threshold text."""

    id: GateItemId
    status: GateStatus
    value: float
    threshold: str
    note: str


@dataclass(frozen=True, slots=True)
class GateResult:
    """Seven items in DESIGN §8 order, the verdict, and the scope of the evidence."""

    items: tuple[GateItem, ...]
    verdict: Literal["pass", "fail"]
    scope: str


def _no_liquidation(ev: GateEvidence) -> GateItem:
    if ev.n_liquidated_runs > 0:
        status: GateStatus = "fail"
        note = f"{ev.n_liquidated_runs} of {ev.n_runs} runs liquidated"
    elif ev.n_perp_runs > 0:
        status = "pass"
        note = f"no liquidation in {ev.n_runs} runs"
    else:
        status = "n/a"
        note = "spot cannot liquidate; this proves nothing about perps"
    return GateItem("no_liquidation", status, float(ev.n_liquidated_runs), "== 0", note)


def _eval(ev: GateEvidence, th: GateThresholds) -> list[GateItem]:
    """Items 2-7 judged on the after-tax readings (equal to pre-tax under tax ``none``)."""

    def pick(m: Measure) -> float:
        return m.after_tax

    sharpe = pick(ev.oos_sharpe)
    dd = pick(ev.oos_max_drawdown)
    stress = pick(ev.stress_sharpe)
    corr = pick(ev.btc_correlation)
    stab = pick(ev.stability_passed)
    n_pos = sum(1 for r in ev.regime_returns if pick(r) > 0.0)
    rows: list[tuple[GateItemId, float, bool, str]] = [
        ("oos_sharpe", sharpe, sharpe >= th.min_oos_sharpe, f">= {th.min_oos_sharpe:.2f}"),
        (
            "oos_max_drawdown",
            dd,
            dd <= th.max_oos_drawdown,
            f"<= {th.max_oos_drawdown:.2f}",
        ),
        (
            "stress_sharpe",
            stress,
            stress >= th.min_stress_sharpe,
            f">= {th.min_stress_sharpe:.2f}",
        ),
        (
            "btc_relative",
            sharpe,
            sharpe >= ev.btc_sharpe or corr <= th.max_btc_correlation,
            f"sharpe >= btc sharpe or correlation <= {th.max_btc_correlation:.2f}",
        ),
        ("stability", stab, stab == 1.0, "== 1"),
        (
            "regimes",
            float(n_pos),
            n_pos >= th.min_positive_regimes,
            f">= {th.min_positive_regimes} of {th.n_regimes} positive",
        ),
    ]
    return [
        GateItem(item_id, "pass" if ok else "fail", value, threshold, "after tax")
        for item_id, value, ok, threshold in rows
    ]


def evaluate_gate(
    evidence: GateEvidence, thresholds: GateThresholds = GATE_THRESHOLDS
) -> GateResult:
    """Evaluate the seven gate items. Pure and deterministic.

    Invariants: thresholds inclusive; NaN never passes; any tax model name is accepted and
    items 2-7 are judged on after-tax values; ``selection_sharpe`` is never read.
    """

    if evidence.n_runs < 1:
        raise ResearchError(f"gate evidence has n_runs={evidence.n_runs}; need at least 1")
    if len(evidence.regime_returns) != thresholds.n_regimes:
        raise ResearchError(
            f"gate evidence has {len(evidence.regime_returns)} regimes; "
            f"expected {thresholds.n_regimes}"
        )
    items = (_no_liquidation(evidence), *_eval(evidence, thresholds))
    verdict: Literal["pass", "fail"] = "fail" if any(i.status == "fail" for i in items) else "pass"
    scope = "spot only" if evidence.n_perp_runs == 0 else "spot and perps"
    return GateResult(items=items, verdict=verdict, scope=scope)
