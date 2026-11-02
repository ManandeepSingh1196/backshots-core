"""Promotion gate evaluation (DESIGN §8, INTERFACES §17.6).

Pure: turns evidence into seven gate items and a verdict. The thresholds live
here and nowhere else in ``bt.research``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Literal

from bt.core.errors import ResearchError


@dataclass(frozen=True, slots=True)
class GateThresholds:
    """DESIGN §8 gate thresholds. Immutable; defaults are the DESIGN values."""

    min_oos_sharpe: float = 0.8
    max_oos_drawdown: float = 0.35
    min_stress_sharpe: float = 0.4
    max_btc_correlation: float = 0.5
    stability_tolerance: float = 0.30
    min_positive_regimes: int = 3
    n_regimes: int = 4


GATE_THRESHOLDS: Final = GateThresholds()
GATE_THRESHOLDS_CONFIRMED: Final = True  # user confirmed DESIGN §8 as written, 2026-11-02

GATE_TAX_MODELS: Final[tuple[str, ...]] = ("india_vda",)

GateStatus = Literal["pass", "fail", "pending", "n/a"]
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
    """One gate item. ``pre_tax_ok`` is set only when ``status`` is pending."""

    id: GateItemId
    status: GateStatus
    value: float
    threshold: str
    pre_tax_ok: bool | None
    note: str


@dataclass(frozen=True, slots=True)
class GateResult:
    """Seven items in DESIGN §8 order, the verdict, and the scope of the evidence."""

    items: tuple[GateItem, ...]
    verdict: Literal["pass", "fail", "pending"]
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
    return GateItem("no_liquidation", status, float(ev.n_liquidated_runs), "== 0", None, note)


def _eval(
    ev: GateEvidence,
    th: GateThresholds,
    pick: Callable[[Measure], float],
    tax_on: bool,
) -> list[GateItem]:
    """Items 2-7 using ``pick`` to choose the pre-tax or after-tax reading."""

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
    items: list[GateItem] = []
    for item_id, value, ok, threshold in rows:
        if tax_on:
            items.append(
                GateItem(item_id, "pass" if ok else "fail", value, threshold, None, "after tax")
            )
        else:
            items.append(
                GateItem(
                    item_id,
                    "pending",
                    value,
                    threshold,
                    ok,
                    "pre-tax reading; no tax model, cannot pass",
                )
            )
    return items


def evaluate_gate(
    evidence: GateEvidence, thresholds: GateThresholds = GATE_THRESHOLDS
) -> GateResult:
    """Evaluate the seven gate items. Pure and deterministic.

    Invariants: thresholds inclusive; NaN never passes; with ``tax_model ==
    "none"`` items 2-7 are pending and the verdict can never be ``pass``;
    ``selection_sharpe`` is never read.
    """

    if evidence.n_runs < 1:
        raise ResearchError(f"gate evidence has n_runs={evidence.n_runs}; need at least 1")
    if len(evidence.regime_returns) != thresholds.n_regimes:
        raise ResearchError(
            f"gate evidence has {len(evidence.regime_returns)} regimes; "
            f"expected {thresholds.n_regimes}"
        )
    if evidence.tax_model == "none":
        tax_on = False
    elif evidence.tax_model in GATE_TAX_MODELS:
        tax_on = True
    else:
        raise ResearchError(
            f"unknown tax model {evidence.tax_model!r}; expected 'none' or one of {GATE_TAX_MODELS}"
        )

    def pick(m: Measure) -> float:
        return m.after_tax if tax_on else m.pre_tax

    items = (_no_liquidation(evidence), *_eval(evidence, thresholds, pick, tax_on))
    statuses = {i.status for i in items}
    verdict: Literal["pass", "fail", "pending"]
    if "fail" in statuses:
        verdict = "fail"
    elif "pending" in statuses:
        verdict = "pending"
    else:
        verdict = "pass"
    scope = "spot only" if evidence.n_perp_runs == 0 else "spot and perps"
    return GateResult(items=items, verdict=verdict, scope=scope)
