from __future__ import annotations

import ast
import math
from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

import bt.research
from bt.core.errors import ResearchError
from bt.research.gate import (
    GATE_TAX_MODELS,
    GATE_THRESHOLDS,
    GATE_THRESHOLDS_CONFIRMED,
    GateEvidence,
    GateResult,
    GateThresholds,
    Measure,
    evaluate_gate,
)

NAN = float("nan")


def _m(after: float, pre: float | None = None) -> Measure:
    return Measure(pre_tax=after + 0.5 if pre is None else pre, after_tax=after)


def _regimes(*vals: float) -> tuple[Measure, ...]:
    return tuple(_m(v, v + 0.05) for v in vals)


E = GateEvidence(
    tax_model="india_vda",
    n_runs=10,
    n_perp_runs=0,
    n_liquidated_runs=0,
    oos_sharpe=_m(1.0),
    oos_max_drawdown=Measure(pre_tax=0.15, after_tax=0.20),
    selection_sharpe=_m(0.7),
    stress_sharpe=_m(0.6),
    btc_sharpe=0.9,
    btc_correlation=Measure(pre_tax=0.6, after_tax=0.7),
    stability_passed=_m(1.0, 1.0),
    regime_returns=_regimes(0.1, -0.1, 0.2, 0.1),
)


def _status(r: GateResult) -> dict[str, str]:
    return {i.id: i.status for i in r.items}


def test_base_passes() -> None:
    r = evaluate_gate(E)
    s = _status(r)
    assert s["no_liquidation"] == "n/a"
    assert all(v == "pass" for k, v in s.items() if k != "no_liquidation")
    assert len(r.items) == 7
    assert r.verdict == "pass"
    assert r.scope == "spot only"


def _no_tax(**kw: object) -> GateEvidence:
    return replace(E, tax_model="none", **kw)  # type: ignore[arg-type]


def test_never_pass_without_tax() -> None:
    for ev in (
        _no_tax(),
        _no_tax(oos_sharpe=_m(99.0, 99.0)),
        _no_tax(oos_sharpe=Measure(1.0, 1.0)),
    ):
        r = evaluate_gate(ev)
        s = _status(r)
        assert all(v == "pending" for k, v in s.items() if k != "no_liquidation")
        assert "pass" not in s.values()
        assert r.verdict == "pending"


_f = st.floats(allow_nan=True, allow_infinity=True)
_meas = st.builds(Measure, _f, _f)


@given(
    oos=_meas,
    dd=_meas,
    sel=_meas,
    stress=_meas,
    btc=_f,
    corr=_meas,
    stab=_meas,
    regs=st.tuples(_meas, _meas, _meas, _meas),
    n_perp=st.integers(0, 10),
)
def test_hypothesis_no_tax_pending(
    oos: Measure,
    dd: Measure,
    sel: Measure,
    stress: Measure,
    btc: float,
    corr: Measure,
    stab: Measure,
    regs: tuple[Measure, ...],
    n_perp: int,
) -> None:
    ev = GateEvidence("none", 10, n_perp, 0, oos, dd, sel, stress, btc, corr, stab, regs)
    r = evaluate_gate(ev)
    assert r.verdict == "pending"
    for i in r.items[1:]:
        assert i.status == "pending"
        assert isinstance(i.pre_tax_ok, bool)


@pytest.mark.parametrize("model", ["India_VDA", "", "flat"])
def test_bad_tax_model_raises(model: str) -> None:
    with pytest.raises(ResearchError):
        evaluate_gate(replace(E, tax_model=model))
    assert GATE_TAX_MODELS == ("india_vda",)


@pytest.mark.parametrize("tax", ["none", "india_vda"])
@pytest.mark.parametrize("sel", [99.0, 0.0])
def test_selection_sharpe_ignored(tax: str, sel: float) -> None:
    base = evaluate_gate(replace(E, tax_model=tax))
    other = evaluate_gate(replace(E, tax_model=tax, selection_sharpe=Measure(sel, sel)))
    assert base == other


def test_pending_carries_reading() -> None:
    lo = evaluate_gate(_no_tax(oos_sharpe=Measure(0.5, 5.0))).items[1]
    assert lo.value == pytest.approx(0.5, abs=1e-12)
    assert lo.pre_tax_ok is False
    assert lo.status == "pending"
    hi = evaluate_gate(_no_tax(oos_sharpe=Measure(1.2, 0.0))).items[1]
    assert hi.value == pytest.approx(1.2, abs=1e-12)
    assert hi.pre_tax_ok is True


def test_exact_boundaries_pass() -> None:
    ev = replace(
        E,
        oos_sharpe=_m(0.8),
        oos_max_drawdown=_m(0.35),
        stress_sharpe=_m(0.4),
        btc_sharpe=0.9,
        btc_correlation=_m(0.5),
        regime_returns=_regimes(0.1, 0.1, 0.1, -0.1),
    )
    r = evaluate_gate(ev)
    assert r.verdict == "pass"


@pytest.mark.parametrize(
    ("field", "val", "item"),
    [
        ("oos_sharpe", 0.7999, "oos_sharpe"),
        ("oos_max_drawdown", 0.3501, "oos_max_drawdown"),
        ("stress_sharpe", 0.3999, "stress_sharpe"),
    ],
)
def test_just_outside_fails(field: str, val: float, item: str) -> None:
    r = evaluate_gate(replace(E, **{field: _m(val)}))
    assert _status(r)[item] == "fail"
    assert r.verdict == "fail"


def test_regimes_just_outside_and_zero_nan() -> None:
    for regs in (
        (0.1, 0.1, -0.1, -0.1),
        (0.1, 0.1, 0.0, -0.1),
        (0.1, 0.1, NAN, -0.1),
    ):
        r = evaluate_gate(replace(E, regime_returns=_regimes(*regs)))
        assert _status(r)["regimes"] == "fail"


@pytest.mark.parametrize(
    ("sharpe", "btc", "corr", "expected"),
    [
        (1.0, 0.9, 0.9, "pass"),
        (0.8, 0.9, 0.5, "pass"),
        (0.8, 0.9, 0.51, "fail"),
        (0.8, NAN, NAN, "fail"),
    ],
)
def test_btc_relative(sharpe: float, btc: float, corr: float, expected: str) -> None:
    r = evaluate_gate(replace(E, oos_sharpe=_m(sharpe), btc_sharpe=btc, btc_correlation=_m(corr)))
    assert _status(r)["btc_relative"] == expected


def test_stability_zero_fails() -> None:
    r = evaluate_gate(replace(E, stability_passed=Measure(1.0, 0.0)))
    assert _status(r)["stability"] == "fail"


@pytest.mark.parametrize("tax", ["none", "india_vda"])
def test_liquidation_fails(tax: str) -> None:
    r = evaluate_gate(replace(E, tax_model=tax, n_liquidated_runs=1))
    assert _status(r)["no_liquidation"] == "fail"
    assert r.verdict == "fail"


def test_perp_runs_pass_and_scope() -> None:
    r = evaluate_gate(replace(E, n_perp_runs=2))
    assert _status(r)["no_liquidation"] == "pass"
    assert r.scope == "spot and perps"


def test_fail_beats_pending() -> None:
    r = evaluate_gate(_no_tax(n_liquidated_runs=1))
    assert r.verdict == "fail"
    assert _status(r)["oos_sharpe"] == "pending"


def test_bad_shapes_raise() -> None:
    with pytest.raises(ResearchError):
        evaluate_gate(replace(E, regime_returns=_regimes(0.1, 0.1, 0.1)))
    with pytest.raises(ResearchError):
        evaluate_gate(replace(E, n_runs=0))


@pytest.mark.parametrize(
    ("kw", "item"),
    [
        ({"min_oos_sharpe": 1.5}, "oos_sharpe"),
        ({"max_oos_drawdown": 0.1}, "oos_max_drawdown"),
        ({"min_stress_sharpe": 1.5}, "stress_sharpe"),
        ({"max_btc_correlation": 0.1, "min_oos_sharpe": 0.1}, "btc_relative"),
        ({"min_positive_regimes": 4}, "regimes"),
    ],
)
def test_thresholds_are_parameters(kw: dict[str, float], item: str) -> None:
    ev = E
    if item == "btc_relative":
        ev = replace(E, oos_sharpe=_m(0.95), btc_sharpe=2.0)
    r = evaluate_gate(ev, GateThresholds(**kw))  # type: ignore[arg-type]
    assert _status(r)[item] == "fail"


# Literals allowed outside gate.py, with a reason: none at present.
_ALLOWED: dict[tuple[str, float], str] = {}


def test_threshold_literals_only_in_gate() -> None:
    root = Path(bt.research.__file__).parent
    banned = {0.8, 0.35, 0.4, 0.3}
    found: list[str] = []
    for path in sorted(root.glob("*.py")):
        if path.name == "gate.py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, float)
                and node.value in banned
                and (path.name, node.value) not in _ALLOWED
            ):
                found.append(f"{path.name}:{node.lineno}:{node.value}")
    assert found == []


def test_default_thresholds() -> None:
    t = GATE_THRESHOLDS
    assert t == GateThresholds(0.8, 0.35, 0.4, 0.5, 0.30, 3, 4)
    assert math.isclose(t.stability_tolerance, 0.30, abs_tol=1e-12)
    assert GATE_THRESHOLDS_CONFIRMED is False
