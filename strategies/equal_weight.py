"""Equal weight: every `rebalance_every` bars, target `gross / n` in each instrument with a bar."""

import math
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator

from bt.core.errors import StrategyError
from bt.core.types import Instrument, InstrumentKind
from bt.strategy.base import Intent, NoAction, Strategy, TargetWeights
from bt.strategy.context import Context
from bt.strategy.helpers import has_bar_now
from bt.strategy.registry import register


class EqualWeightParams(BaseModel):
    """gross: finite, non-zero total weight (negative = short, perp only); rebalance_every >= 1."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gross: float = 1.0
    rebalance_every: int = Field(default=1, ge=1)

    @field_validator("gross", mode="before")
    @classmethod
    def _no_bool(cls, v: object) -> object:
        if isinstance(v, bool):
            raise ValueError("gross must be a number, not a bool")
        return v

    @field_validator("gross")
    @classmethod
    def _finite_nonzero(cls, v: float) -> float:
        if not math.isfinite(v) or v == 0.0:
            raise ValueError(f"gross must be finite and non-zero, got {v!r}")
        return v


@register("equal_weight")
class EqualWeight(Strategy):
    """Equal split of `gross` over the instruments that have a closed bar now.

    Invariants: no randomness; the only state is the call counter; a rebalance call with no
    bars returns NoAction without consuming the rebalance; a spot universe needs
    0 < gross <= 1.
    """

    Params = EqualWeightParams

    def __init__(self, params: BaseModel, instruments: Sequence[Instrument]) -> None:
        super().__init__(params, instruments)
        assert isinstance(params, EqualWeightParams)
        if any(i.kind == InstrumentKind.SPOT for i in self.instruments) and not (
            0.0 < params.gross <= 1.0
        ):
            raise StrategyError(
                f"equal_weight: spot universe needs 0 < gross <= 1, got {params.gross!r}"
            )
        self._calls = 0

    def warmup_bars(self) -> int:
        return 0

    def on_bar(self, ctx: Context) -> Intent:
        p = self.params
        assert isinstance(p, EqualWeightParams)
        if self._calls % p.rebalance_every != 0:
            self._calls += 1
            return NoAction()
        live = [s for s in ctx.symbols() if has_bar_now(ctx, s)]
        if not live:
            return NoAction()  # retry next call: the rebalance is not consumed
        self._calls += 1
        return TargetWeights({s: p.gross / len(live) for s in live})
