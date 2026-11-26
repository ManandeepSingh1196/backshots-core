"""Test-support strategy: market orders from a script of "B<qty>" / "S<qty>" / "" entries.

Not registered at import (the registry must not leak test names); a test patches it in."""

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from bt.core.errors import StrategyError
from bt.core.types import Instrument, Order, Side
from bt.strategy.base import Intent, NoAction, Orders, Strategy
from bt.strategy.context import Context


class ScriptParams(BaseModel):
    """Params of ScriptOrders: entry i is the order of the i-th on_bar call ("" = none)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    script: list[str] = []


class ScriptOrders(Strategy):
    """The i-th on_bar call market-orders the i-th script entry on the run's only symbol."""

    Params = ScriptParams

    def __init__(self, params: BaseModel, instruments: Sequence[Instrument]) -> None:
        super().__init__(params, instruments)
        p = self.params
        if not isinstance(p, ScriptParams):
            raise StrategyError("ScriptOrders: wrong params type")
        if len(instruments) != 1:
            raise StrategyError("ScriptOrders: exactly one instrument")
        self._symbol = instruments[0].symbol
        self._script = list(p.script)
        self._i = 0

    def warmup_bars(self) -> int:
        return 0

    def on_bar(self, ctx: Context) -> Intent:
        i = self._i
        self._i += 1
        entry = self._script[i] if i < len(self._script) else ""
        if not entry:
            return NoAction()
        side = {"B": Side.BUY, "S": Side.SELL}[entry[0]]
        return Orders([Order(f"s{i}", self._symbol, side, float(entry[1:]))])
