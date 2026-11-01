"""Gate run plan and result containers (INTERFACES section 17.6). T063 adds the functions."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from bt.research.curves import RegimeRow
from bt.research.deflated import DeflatedSharpe
from bt.research.gate import GateEvidence, GateResult
from bt.research.grid import StabilityResult
from bt.research.splits import VALIDATION_END, ResearchAccess
from bt.research.stress import StressedCurve
from bt.research.walkforward import WalkForwardResult


@dataclass(frozen=True, slots=True)
class GatePlan:
    """Walk-forward window and fold lengths for a gate run.

    Invariants: frozen; defaults end at the validation boundary.
    """

    walk_start: date = date(2022, 1, 1)
    walk_end: date = VALIDATION_END
    train_months: int = 24
    test_months: int = 6


@dataclass(frozen=True, slots=True)
class GateRun:
    """Everything a gate run produced.

    Invariants: frozen; run_dir is None only on a draft and a returned result always has an
    existing directory; oos_costs is fixed.costs; result judges only the fixed config.
    """

    run_dir: Path | None
    access: ResearchAccess
    tax_model: str
    evidence: GateEvidence
    result: GateResult
    deflated: DeflatedSharpe
    stability: StabilityResult
    walkforward: WalkForwardResult
    fixed: StressedCurve
    stressed: tuple[StressedCurve, ...]
    regimes: tuple[RegimeRow, ...]
    oos_costs: Mapping[str, float]
    n_trials: int
    any_killed: bool
