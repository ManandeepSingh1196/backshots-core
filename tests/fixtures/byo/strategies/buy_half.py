"""Test strategy: on the first bar, buy half of equity at the bar's close price, then hold."""

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from bt.core.rounding import floor_to_step
from bt.core.types import Instrument, Order, Side
from bt.strategy.base import Intent, NoAction, Orders, Strategy
from bt.strategy.context import Context
from bt.strategy.registry import register


class BuyHalfParams(BaseModel):
    """fraction: share of equity to buy on the first bar."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fraction: float = 0.5


@register("buy_half")
class BuyHalf(Strategy):
    """Buys `fraction * equity / close` of the first symbol once; qty floored to its qty_step."""

    Params = BuyHalfParams

    def __init__(self, params: BaseModel, instruments: Sequence[Instrument]) -> None:
        super().__init__(params, instruments)
        self._done = False

    def on_bar(self, ctx: Context) -> Intent:
        p = self.params
        assert isinstance(p, BuyHalfParams)
        if self._done:
            return NoAction()
        self._done = True
        sym = ctx.symbols()[0]
        close = float(ctx.history(sym, 1).close[-1])
        qty = floor_to_step(ctx.equity * p.fraction / close, ctx.instrument(sym).qty_step)
        return Orders([Order(f"bh-{sym}", sym, Side.BUY, qty)])
