"""Test-support strategies for mixed spot + perp runs.

`ScriptMixed`: the i-th on_bar call sends the i-th script entry, a list of tokens "B<qty> SYM",
"S<qty> SYM" (market orders) and "T<amount> <book>" (a transfer into that book). `HedgeOnce`: at
its first on_bar, buys spot and shorts the perp for `frac` of equity each. Neither is registered
at import (the registry must not leak test names); a test patches them in.
"""

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from bt.core.errors import StrategyError
from bt.core.rounding import floor_to_step
from bt.core.types import Book, Instrument, InstrumentKind, Order, Side
from bt.strategy.base import Intent, NoAction, Orders, Strategy, Transfer
from bt.strategy.context import Context


class ScriptMixedParams(BaseModel):
    """Params of ScriptMixed: entry i is the list of tokens of the i-th on_bar call."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    script: list[list[str]] = []


class ScriptMixed(Strategy):
    """Scripted market orders and transfers across both books."""

    Params = ScriptMixedParams

    def __init__(self, params: BaseModel, instruments: Sequence[Instrument]) -> None:
        super().__init__(params, instruments)
        p = self.params
        if not isinstance(p, ScriptMixedParams):
            raise StrategyError("ScriptMixed: wrong params type")
        self._script = [list(e) for e in p.script]
        self._i = 0

    def warmup_bars(self) -> int:
        return 0

    def on_bar(self, ctx: Context) -> Intent:
        i = self._i
        self._i += 1
        entry = self._script[i] if i < len(self._script) else []
        orders: list[Order] = []
        moves: list[Transfer] = []
        for n, token in enumerate(entry):
            head, _, arg = token.partition(" ")
            if head[0] == "T":
                book: Book = "perp" if arg == "perp" else "spot"
                moves.append(Transfer(float(head[1:]), book))
            else:
                side = {"B": Side.BUY, "S": Side.SELL}[head[0]]
                orders.append(Order(f"s{i}-{n}", arg, side, float(head[1:])))
        if not orders and not moves:
            return NoAction()
        return Orders(orders, tuple(moves))


class HedgeParams(BaseModel):
    """Params of HedgeOnce: the fraction of equity put in each leg."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    frac: float = 0.2


class HedgeOnce(Strategy):
    """Buys the spot symbol and sells the perp one for `frac` of equity each, once."""

    Params = HedgeParams

    def __init__(self, params: BaseModel, instruments: Sequence[Instrument]) -> None:
        super().__init__(params, instruments)
        p = self.params
        if not isinstance(p, HedgeParams):
            raise StrategyError("HedgeOnce: wrong params type")
        self._frac = p.frac
        self._done = False

    def warmup_bars(self) -> int:
        return 0

    def on_bar(self, ctx: Context) -> Intent:
        if self._done:
            return NoAction()
        self._done = True
        orders: list[Order] = []
        for inst in sorted(self.instruments, key=lambda i: i.symbol):
            price = float(ctx.history(inst.symbol, 1).close[-1])
            qty = floor_to_step(self._frac * ctx.equity / price, inst.qty_step)
            side = Side.SELL if inst.kind == InstrumentKind.PERP else Side.BUY
            orders.append(Order(f"h-{inst.symbol}", inst.symbol, side, qty))
        return Orders(orders)
