"""Signal delay: a strategy wrapper that submits each intent some bars late (INTERFACES-core C7)."""

from collections import deque

from pydantic import BaseModel

from bt.core.errors import ConfigError
from bt.core.types import Fill
from bt.strategy.base import Intent, NoAction, Strategy
from bt.strategy.context import Context


class DelayedStrategy(Strategy):
    """Wraps a built strategy and emits each of its intents `delay_bars` steps late.

    Invariants: inner.on_bar runs on every bar with the unchanged Context, so the wrapper
    adds no data access; NoAction is returned until the delay has passed; warmup_bars,
    on_start and on_fill are forwarded; delay_bars == 0 behaves as the inner strategy.
    """

    Params = BaseModel

    def __init__(self, inner: Strategy, delay_bars: int) -> None:
        if isinstance(delay_bars, bool) or not isinstance(delay_bars, int) or delay_bars < 0:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ConfigError(
                f"DelayedStrategy: delay_bars must be an int >= 0, got {delay_bars!r}"
            )
        super().__init__(inner.params, inner.instruments)
        self._inner = inner
        self._bars = delay_bars
        self._pending: deque[Intent] = deque()

    def warmup_bars(self) -> int:
        return self._inner.warmup_bars()

    def on_start(self, ctx: Context) -> None:
        self._inner.on_start(ctx)

    def on_fill(self, fill: Fill, ctx: Context) -> None:
        self._inner.on_fill(fill, ctx)

    def on_bar(self, ctx: Context) -> Intent:
        intent = self._inner.on_bar(ctx)
        if self._bars == 0:
            return intent
        self._pending.append(intent)
        if len(self._pending) > self._bars:
            return self._pending.popleft()
        return NoAction()
