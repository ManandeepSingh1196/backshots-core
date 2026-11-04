"""equal_weight: weights, cadence, missing bars, spot/perp gross validation."""

from datetime import UTC, datetime

import numpy as np
import pytest

from bt.core.errors import StrategyError
from bt.core.types import Instrument, InstrumentKind
from bt.strategy.base import NoAction, TargetWeights
from bt.strategy.registry import build_params, get_strategy
from strategies.equal_weight import EqualWeight, EqualWeightParams

NOW = datetime(2024, 1, 1, tzinfo=UTC)


def inst(sym: str, kind: InstrumentKind = InstrumentKind.SPOT) -> Instrument:
    perp = kind == InstrumentKind.PERP
    return Instrument(
        sym, sym, kind, sym[:1], "USDT", 0.001, 0.001, 5.0, 0.01, 0.001, 0.001,
        max_leverage=5.0 if perp else 1.0, maint_margin_rate=0.025 if perp else 0.0,
    )  # fmt: skip


class _Hist:
    def __init__(self, ts: np.ndarray) -> None:
        self.ts = ts


class FakeCtx:
    """Just enough of Context for this strategy: symbols, now, history(sym, 1).ts."""

    def __init__(self, symbols: list[str], with_bar: set[str]) -> None:
        self._symbols = symbols
        self.with_bar = with_bar
        self.now = NOW

    def symbols(self) -> list[str]:
        return sorted(self._symbols)

    def history(self, symbol: str, n: int) -> _Hist:
        if symbol in self.with_bar:
            return _Hist(np.array([NOW.replace(tzinfo=None)], dtype="datetime64[us]"))
        return _Hist(np.empty(0, dtype="datetime64[us]"))


def make(
    gross: float, every: int = 1, kind: InstrumentKind = InstrumentKind.SPOT, n: int = 3
) -> EqualWeight:
    syms = ["A", "B", "C", "D"][:n]
    params = build_params(EqualWeight, {"gross": gross, "rebalance_every": every})
    return EqualWeight(params, [inst(s, kind) for s in syms])


def test_three_spot_first_call() -> None:
    out = make(0.9).on_bar(FakeCtx(["A", "B", "C"], {"A", "B", "C"}))  # pyright: ignore[reportArgumentType]
    assert isinstance(out, TargetWeights)
    assert dict(out.weights) == pytest.approx({"A": 0.3, "B": 0.3, "C": 0.3}, abs=1e-12)


def test_rebalance_every_two() -> None:
    s = make(1.0, every=2)
    ctx = FakeCtx(["A", "B", "C"], {"A", "B", "C"})
    kinds = [type(s.on_bar(ctx)) for _ in range(4)]  # pyright: ignore[reportArgumentType]
    assert kinds == [TargetWeights, NoAction, TargetWeights, NoAction]


def test_partial_bars_and_no_bars_retry() -> None:
    s = make(1.0)
    out = s.on_bar(FakeCtx(["A", "B", "C"], {"A", "B"}))  # pyright: ignore[reportArgumentType]
    assert isinstance(out, TargetWeights)
    assert dict(out.weights) == pytest.approx({"A": 0.5, "B": 0.5}, abs=1e-12)
    s = make(1.0, every=3)
    assert isinstance(s.on_bar(FakeCtx(["A", "B", "C"], set())), NoAction)  # pyright: ignore[reportArgumentType]
    again = s.on_bar(FakeCtx(["A", "B", "C"], {"A", "B", "C"}))  # pyright: ignore[reportArgumentType]
    assert isinstance(again, TargetWeights)  # rebalance was not consumed by the empty call


@pytest.mark.parametrize("gross", [1.5, -0.5])
def test_spot_gross_out_of_range(gross: float) -> None:
    with pytest.raises(StrategyError):
        make(gross)


def test_perp_short() -> None:
    out = make(-1.0, kind=InstrumentKind.PERP).on_bar(FakeCtx(["A", "B", "C"], {"A", "B", "C"}))  # pyright: ignore[reportArgumentType]
    assert isinstance(out, TargetWeights)
    assert dict(out.weights) == pytest.approx({s: -1 / 3 for s in "ABC"}, abs=1e-12)


def test_registered_and_params_rejected() -> None:
    assert get_strategy("equal_weight") is EqualWeight
    assert EqualWeight.Params is EqualWeightParams
    with pytest.raises(StrategyError):
        build_params(EqualWeight, {"bogus": 1})
    with pytest.raises(StrategyError):
        build_params(EqualWeight, {"rebalance_every": 0})
    for bad in (0.0, float("nan"), float("inf")):
        with pytest.raises(StrategyError):
            build_params(EqualWeight, {"gross": bad})
