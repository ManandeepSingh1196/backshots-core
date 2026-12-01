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

Money from a sale only arrives after the fill, but on spot the engine can let a sale pay for a buy sent on the same bar. This is off by default; set `engine.same_step_proceeds = true` to turn it on for rotations (the default keeps older configs reproducible). When it is on and you return `Orders`, it checks your sells first (whatever order you list them in), then your buys. Each market sell, including a market sell still open from an earlier bar, adds its proceeds to the cash the buys are checked against. The credit is deliberately low: quantity times the last close, less the fee, less `ctx.buy_buffer`, less any tax and withholding the sale would trigger. Limit and stop sells are never credited. `TargetWeights` does the same for you.

`ctx.sale_credit(symbol, qty)` tells you what a market sell of `qty` would be credited right now. It is 0.0 if you don't hold that much, if `qty` isn't positive, if the coin has no price yet, or on a perp run. It counts only the free holding (what you hold less open sells), and it does not depend on the setting. To rotate, size the buy with `spendable_cash(ctx, reserved, ctx.buy_buffer)` plus the credit, for example `affordable_qty(spendable_cash(ctx, reserved) + ctx.sale_credit(sym, held), price, inst)`.

The credit is only used to accept the order. At the fill the sale really happens at the next open, and if that open gaps below the haircut the buy is rejected as `insufficient_cash_at_fill` while the sale still goes through. With the setting off, a buy sized from a sale is rejected `insufficient_cash`. On perp runs `Orders` keep the old rule either way.

## Keeping state

Bots can keep state on `self`, like a counter, a last signal or an entry price. Two things to watch:

- Set it up in `__init__` (call `super().__init__(params, instruments)` first) or in `on_start`. Don't use class attributes, because a sweep creates lots of instances.
- Read positions from `ctx.position(sym)` instead of tracking what you think you bought. Orders get rejected, rounded or expire, and the position is what actually happened.

The bundled `ma_cross` and `buy_hold` don't keep any state at all. They decide everything from history and current positions, which makes them easy to follow and stops them getting out of sync.

## Symbols with gaps, listing and delisting

With several coins, not every symbol has a bar on every step. A coin might list later than the rest, or the exchange might have had an outage. In that case `ctx.history` ends at that symbol's last bar, which is older than `ctx.now`. Check with `has_bar_now(ctx, sym)` before you act on it.

A coin can also list after the window starts or stop trading before it ends. Before its first bar, `ctx.history(sym, n)` is empty and `has_bar_now` is false, and a coin with no bar yet doesn't hold up your warmup. Target weights that ask for a coin with no history yet aren't an error: that coin is skipped and logged with the reason `no_price_history`, and the rest are traded as usual.

After its last bar a coin is treated as delisted, from the first step that has any other symbol's bar. At that step its open orders are canceled with reason `symbol_delisted`, and any later order on it is rejected with that reason. Your strategy never sees the date in advance; it finds out from `has_bar_now` going false and from those rejections. What happens to a position you still hold is up to `engine.delisted_mark` (see the configuration page): by default it's written off to zero. With `delisted_mark = "last"` the exit is an engine fill that isn't sent to `on_fill`, the same as a liquidation. The report lists every delisting while held. A coin whose data just stops early because your catalog is stale looks the same as a delisting, so the report warns about that too.

## When a position was opened

`PositionView.opened_at` (from `ctx.position(sym)` or `ctx.positions()`) is the time of the fill that took the position from flat. Adding to it or closing part of it keeps that time; going flat clears it to `None`, and a perp flip sets it to the flip's fill time. That makes "sell after N days" a one-liner: `ctx.now - pos.opened_at >= timedelta(days=N)`.

## Perps

Set `universe.kind = "perp"`. Symbols get a `-PERP` suffix, so you'd use `BTCUSDT-PERP`. Positions use isolated margin at `engine.perp_leverage`, capped by each instrument's `max_leverage`. They pay or receive funding at each funding time, and get liquidated if maintenance margin is breached. If your signal needs past funding rates, use `ctx.funding_history(sym, n)`. With `per_disposal` on, each close is taxed on its own gain and funding you receive is taxed too, so a strategy that flips often pays tax on every winning leg while its losing legs offset nothing.

## Mixed books

A run can hold spot and perps together (`universe.spot` and `universe.perp`, see the configuration guide). `BTCUSDT` and `BTCUSDT-PERP` are then two instruments, so a bot can hold 1 BTC spot and short 1 BTC of perp to hedge it.

The two kinds live in separate books under one equity. The spot book has its cash, the perp book has its wallet, and perp positions use isolated margin out of that wallet. Money moves between them only when your bot asks, with a transfer in the intent:

```python
from bt.strategy.base import Orders, Transfer


def on_bar(self, ctx):
    spot_free = ctx.book_cash("spot")  # that book's available cash
    perp_free = ctx.book_cash("perp")
    return Orders(
        [Order("hedge", "BTCUSDT-PERP", Side.SELL, 1.0)],
        transfers=(Transfer(200.0, "perp"),),
    )
```

Transfers run first, in order, at the time of the bar your bot just saw, so a transfer can pay for an order in the same intent. Each one is logged (a `transfer` row in `messages.parquet` and a table in the report). A transfer larger than the source book's available cash is rejected, with the reason `insufficient_funds`, and the run goes on. Posted margin is not available, and a transfer into a book first pays any tax that book owes.

Things that differ from a single-market run:

- Return `Orders`. `TargetWeights` raises a `StrategyError` ("use Orders in mixed books"), and so does a transfer in a run that is not mixed.
- Each order is checked against its own book. Spot sale proceeds can only pay for spot buys, and closing a perp frees only perp margin. The spot book never tops up margin: if a perp runs short it is liquidated, as in a perp-only run.
- The kill switch and `close_at_end` close both books (spot sells, reduce-only perp closes).
- Tax: one tax model sees every fill. Spot fills follow the spot rules and perp fills the perp rules, each tax is paid from its own book, and nothing offsets across instruments. With `per_disposal`, a perp gain is taxed even while a spot loss sits next to it.
- Metrics, the benchmark and the gate use the combined equity. The report adds each book's balance at the end (spot cash, perp wallet, posted margin).
- `trades.parquet` and `orders.parquet` get a last `book` column ("spot" or "perp") in a mixed run.

## Signals

A spot run can read perp data without trading it. Put the perp in `universe.signals` (with the `-PERP` suffix) and the strategy can read its bars, funding and open interest through `ctx`:

```python
h = ctx.history("BTCUSDT-PERP", 24)  # same bound as any traded symbol
f = ctx.funding_history("BTCUSDT-PERP", 3)
oi = ctx.open_interest("BTCUSDT-PERP", 24)  # oi.ts, oi.open_interest, oi.open_interest_value
```

Signals follow the same look-ahead rule as everything else: nothing after the bar just closed. A signal is not in `ctx.symbols()`, has no position (`ctx.position` raises `StrategyError`), and never touches equity. `ctx.is_signal(sym)` tells them apart, and `ctx.instrument(sym)` returns the perp instrument. If you return an order or a weight for a signal symbol, the run stops with a `StrategyError`: that's a bug in the strategy, not a market rejection.

`ctx.open_interest(sym, n)` works for signals and for perps you trade. It returns read-only arrays, one row per bar, oldest first. Each value is the last open-interest sample taken at or before that bar's close (bar time plus the bar length). It is NaN when that sample is older than the staleness window, which is the larger of the bar length and the sample period (the most common spacing between stored samples, 5 minutes on Binance), or when there is no sample at all. So on 1h bars the window is an hour, and on 1m bars it is 5 minutes, so the bars between two 5-minute samples are not all NaN. A sample taken after the bar's close is never used. If the symbol has no open-interest file, every value is NaN and the report adds one note naming the symbol; the run never fails for that. Fetch the data with `bt data fetch --markets perp --open-interest`.

## Delays

`engine.signal_delay_bars = 1` sends each decision one bar late. It's a quick way to see how much your edge depends on reacting instantly. The `delay_1bar` stress scenario does the same thing to a run that's already finished.

## Intraday bars

On 1h and shorter timeframes a few things work differently from daily bars.

- **Stop before take-profit.** If one bar reaches both a protective stop and a take-profit limit on the same holding, the stop fills and the take-profit is rejected with `insufficient_holdings_at_fill`. Inside a bar there's no way to know which was hit first, so the engine assumes the worse one.
- **Order lifetime is counted in bars.** `engine.order_ttl_bars` is a number of bars, so the same value is five minutes of waiting at 5m and five days at 1d. Scale it when you change timeframe.
- **Slippage.** A fixed bps number that is reasonable for daily bars is usually too kind on short bars. Config only offers `fixed_bps` for now, so raise `costs.slippage.bps` for 1h and below. The `volume_slippage` stress scenario reruns a finished run with the `SqrtImpact` model, which charges more on bigger orders relative to bar volume. Compare the two before you trust a short-bar result.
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
