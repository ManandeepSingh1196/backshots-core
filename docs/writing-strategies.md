# Writing strategies

This guide covers how a bot plugs into backshots, why it's set up the way it is, and the things that most often trip people up.

## Basic structure

A bot is a class that subclasses `Strategy`, declares its parameters as a pydantic model, and registers itself under a name:

```python
from pydantic import BaseModel, ConfigDict, Field

from bt.strategy.base import Intent, Strategy, TargetWeights
from bt.strategy.context import Context
from bt.strategy.registry import register


class BreakoutParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    window: int = Field(default=55, ge=2)
    weight: float = Field(default=0.45, gt=0, le=1)


@register("breakout")
class Breakout(Strategy):
    """Long a coin when it closes at a `window`-bar high, flat when it closes at a `window`-bar low."""

    Params = BreakoutParams

    def warmup_bars(self) -> int:
        assert isinstance(self.params, BreakoutParams)
        return self.params.window

    def on_bar(self, ctx: Context) -> Intent:
        p = self.params
        assert isinstance(p, BreakoutParams)
        weights: dict[str, float] = {}
        for sym in ctx.symbols():
            close = ctx.history(sym, p.window).close
            held = ctx.position(sym).qty > 0
            if close[-1] >= close.max():
                held = True
            elif close[-1] <= close.min():
                held = False
            if held:
                weights[sym] = p.weight
        return TargetWeights(weights)
```

`on_bar` is called once per bar, after the bar closes. It returns one of three things:

- `TargetWeights({symbol: fraction_of_equity})` says where you want to be. Any symbol left out goes to zero, and the engine works out the trades.
- `Orders([...])` is the exact list of orders you want sent.
- `NoAction()` means nothing to do this bar.

Whatever you return gets sent at the next bar's open. Nothing fills on the same bar it was decided.

There are three optional hooks:

- `warmup_bars()` says how much history you need. `on_bar` won't be called until every symbol has that many bars, and they're loaded from before `run.start` if the data's there.
- `on_start(ctx)` runs once before the first bar.
- `on_fill(fill, ctx)` runs for every fill you get.

## Why it's designed this way

The main idea is that a bot can't see the future, because there's nothing it could call to get it. `ctx` is the bot's only view of the market, and it stops at the bar that just closed. `ctx.history(sym, n)` gives you the last `n` closed bars as read-only numpy arrays. There's no method that takes a date, no access to the data files and no clock. The engine also checks every array before it hands it over, and stops the run with a `LookAheadError` if anything is dated after `ctx.now`. Look-ahead leaks are the most common reason a backtest looks too good, so I wanted that ruled out by the structure itself.

Bots decide and the engine executes. Your code never touches cash, fills or fees directly. It says what it wants, and the simulated exchange decides what actually happens. That covers rounding to the lot step, refusing orders under the minimum notional, charging fees, applying slippage, and rejecting buys you can't afford at the open. Every refusal is saved in `orders.parquet` with a reason, so if a bot is quietly doing nothing, you'll see why.

Parameters are a pydantic model, so you can set them from the CLI (`--set params.window=40`), sweep them on a grid, and see exactly which values a run used. Every field needs a default. Use `extra="forbid"` so that a typo in a config throws an error instead of being ignored.

The same inputs should always give the same output. Don't read the clock, the network or files from inside a bot. If you need randomness, seed it from a parameter.

## Weights or orders?

Go with `TargetWeights` unless you need control over individual orders. Given weights, the engine:

- turns each weight into a target value (`weight × equity`) and trades the difference
- skips any trade smaller than `engine.rebalance_band × equity` (2% by default), so small drifts don't rack up fees
- sends sells before buys, and scales buys down to fit the cash you'll actually have
- rounds to each instrument's lot step, and drops and logs anything under the minimums

On spot, a negative weight is an error. Weights that add up to more than 1 just get scaled down to fit your cash. On perps, negative weights mean short, and total exposure is capped by `engine.global_max_leverage`.

Use `Orders` when the order itself matters: stops, limits, scaling in, or exits you don't want rebalanced.

- `Order(id, symbol, side, qty)` is a market order.
- For a limit order, add `type=OrderType.LIMIT, limit_price=...`.
- For a stop, add `type=OrderType.STOP, stop_price=...`.

Orders that don't fill expire after `engine.order_ttl_bars` bars. Give every order a unique id that comes out the same on every run, like the symbol plus `ctx.now`.

## Sizing buys

Most rejected orders come from bad sizing. You decide on the close, but you pay the next open plus slippage. If you size a buy to use all your cash at today's close and the next bar opens 1% higher, the order gets rejected.

`bt.strategy.helpers` has functions for this:

```python
from bt.strategy.helpers import affordable_qty, buy_notional, order_cost

budget = ctx.equity * 0.99 / len(ctx.symbols())
reserved = 0.0
for sym in to_buy:
    price, inst = float(ctx.history(sym, 1).close[-1]), ctx.instrument(sym)
    qty = affordable_qty(buy_notional(ctx, budget, reserved), price, inst)
    if qty == 0.0:
        continue  # below the exchange minimums
    reserved += order_cost(qty, price, inst)
    orders.append(Order(f"x-{sym}-{ctx.now:%Y%m%d}", sym, Side.BUY, qty))
```

- `affordable_qty(notional, price, inst)` returns the largest quantity on the lot grid you can buy with that notional, fee included. It returns 0 if that's below the minimums.
- `buy_notional(ctx, budget, reserved)` returns your budget, unless cash is the limit. In that case it holds back `ctx.buy_buffer` (slippage plus a gap allowance) so the fill still goes through.
- `order_cost` is what the engine checks a buy against when it's submitted. Add it to `reserved`, so the next buy in the same bar doesn't count the same cash twice.
- `spendable_cash(ctx, reserved, reserve)` is the lower-level version, if you'd rather do the maths yourself.

Money from a sale only arrives after the fill. On spot, a sell and a buy sent on the same bar can't fund each other. `TargetWeights` handles this for you.

## Keeping state

Bots can keep state on `self`, like a counter, a last signal or an entry price. Two things to watch:

- Set it up in `__init__` (call `super().__init__(params, instruments)` first) or in `on_start`. Don't use class attributes, because a sweep creates lots of instances.
- Read positions from `ctx.position(sym)` instead of tracking what you think you bought. Orders get rejected, rounded or expire, and the position is what actually happened.

The bundled `ma_cross` and `buy_hold` don't keep any state at all. They decide everything from history and current positions, which makes them easy to follow and stops them getting out of sync.

## Symbols with gaps

With several coins, not every symbol has a bar on every step. A coin might list later than the rest, or the exchange might have had an outage. In that case `ctx.history` ends at that symbol's last bar, which is older than `ctx.now`. Check with `has_bar_now(ctx, sym)` before you act on it.

## Perps

Set `universe.kind = "perp"`. Symbols get a `-PERP` suffix, so you'd use `BTCUSDT-PERP`. Positions use isolated margin at `engine.perp_leverage`, capped by each instrument's `max_leverage`. They pay or receive funding at each funding time, and get liquidated if maintenance margin is breached. If your signal needs past funding rates, use `ctx.funding_history(sym, n)`. With `india_vda` on, each close is taxed on its own gain and funding you receive is taxed too, so a strategy that flips often pays tax on every winning leg while its losing legs offset nothing.

## Delays

`engine.signal_delay_bars = 1` sends each decision one bar late. It's a quick way to see how much your edge depends on reacting instantly. The `delay_1bar` stress scenario does the same thing to a run that's already finished.

## Intraday bars

On 1h and shorter timeframes a few things work differently from daily bars.

- **Stop before take-profit.** If one bar reaches both a protective stop and a take-profit limit on the same holding, the stop fills and the take-profit is rejected with `insufficient_holdings_at_fill`. Inside a bar there's no way to know which was hit first, so the engine assumes the worse one.
- **Order lifetime is counted in bars.** `engine.order_ttl_bars` is a number of bars, so the same value is five minutes of waiting at 5m and five days at 1d. Scale it when you change timeframe.
- **Slippage.** A fixed bps number that is reasonable for daily bars is usually too kind on short bars. Use the `SqrtImpact` slippage model for 1h and below, and look at the `volume_slippage` stress scenario, which reruns the backtest with volume-based slippage.
- **Wall-clock delay.** `delay_1bar` is only 5 minutes on 5m bars. For runs whose bars are shorter than an hour, stress also adds `delay_1h`, which delays decisions by `ceil(1h / bar length)` bars (12 at 5m, 60 at 1m). It is not added at 1h and above, where it would equal or be covered by `delay_1bar`.

## Logging

`ctx.log("reason", symbol=sym, z=1.7)` adds a row to the run's `messages.parquet`, stamped with the bar's time. Values have to be numbers, strings, bools or None. Logging why you skipped something costs nothing and saves a lot of guesswork later.

## Errors

If your code raises, the run stops with a `StrategyError` that says which hook and which bar. Nothing is swallowed. A backtest that silently skipped bars after an exception would be worse than no result at all.

## Where to put your bots

Anywhere you like. Point `bt` at them with `--strategies`, or set it in the config:

```toml
[run]
strategy = "breakout"
strategies = ["my_bots"]          # a folder, a single .py file, or an importable module name
```

A folder loads every `*.py` in it that doesn't start with an underscore. If you don't give a source, `bt` looks for a `strategies/` folder in the current directory. `bt list strategies --strategies my_bots` shows what it found, along with the default parameters. Each run's `meta.json` records the path and SHA-256 of every strategy file it loaded, so you can always tell which version produced a result.

## Testing a bot

You can call `on_bar` without the engine. Build a `StepContext` from `bt.strategy.context` with a small fake history source and portfolio, then check what comes back. Or run it on the sample data and look through `orders.parquet`.

Before trusting a result, I'd check four things:

- Rejected orders. The activity line in the report shows `rejected N`. Anything above zero means your sizing needs work.
- Costs compared to returns. A bot that trades every day can lose a big chunk of its capital to fees and slippage. Run `bt stress <run>` to see what happens when they double.
- How sensitive it is to its parameters. If `window=55` looks great and `window=50` falls apart, that's probably noise. `bt sweep` shows the neighbouring values, and `bt gate` checks this properly.
- The data split. Tune on the design set, only look at validation occasionally, and be honest with `--prior-trials` when you do.
