# How the engine fits together

This is for people working on the engine itself. If you only want to write a bot, [writing-strategies.md](writing-strategies.md) is the place to start.

## The modules

```
src/bt/
  core/        types (Bar, Instrument, Order, Fill, ...), events, errors, margin maths, tax records
  data/        fetch, import, validation, the catalog, and feeds that hand out one step at a time
  strategy/    Strategy, Context, helpers, the strategy registry
  execution/   order rules, the simulated broker, fees, slippage
  portfolio/   positions, cash, margin, FIFO tax lots
  costs/       tax models
  engine/      the event loop, rebalancing, delays, and run_backtest which wires it all up
  analytics/   metrics and the report
  research/    sweep, walk-forward, stress, gate
  runs/        config parsing, run hashes and run folders
  cli/         the bt command
```

`core` imports nothing else from `bt`. Most of the others only import from `core` and the modules beneath them, and a test checks the import rules. One exception: `execution` may import `costs.charges` (and nothing else in `costs`), because the broker prices a run's charge lines inside its funds check.

## One run, start to finish

`bt run` parses the config (`runs/config.py`), loads the strategy, and calls `run_backtest` (`engine/backtest.py`). That builds the feed from the catalog, plus the broker, the portfolio and the tax model, then calls `run_engine` (`engine/loop.py`), which walks the feed one step at a time. A step is every bar that closes at the same timestamp.

At each step, in this order:

1. The tax model is told about the new step, so it can close a tax year.
2. Funding is paid or received on open perps.
3. Symbols whose data has ended are delisted, and anything still held in them is written off or closed at the last price (`engine.delisted_mark`).
4. On perps, any position whose liquidation price is crossed at this bar's open is liquidated, and its open orders are cancelled.
5. The broker processes open orders against this bar, with fees and slippage. Market orders queued at the previous step fill at the open. Limit and stop orders fill only if the bar reaches their price, and otherwise stay open until they fill or expire (`engine.order_ttl_bars`). The fills go to the portfolio and the tax model.
6. On perps, positions are checked again for liquidation against the bar's full range.
7. The portfolio is marked at this bar's close.
8. The drawdown kill switch is checked.
9. The strategy's `on_bar` gets a `Context` that ends at this bar. It returns target weights or orders. Those are checked (lot size, minimums, cash and margin reservations) and queued for the next step.

After the last step, trailing funding is applied. Then either every position is closed at the last close, or the tax due if they were closed is worked out and reported.

The important part is step 9. A strategy only ever sees data up to the bar that just closed, and nothing it decides can fill before the next bar. The look-ahead canary test fails if anything breaks that.

## Run folders and hashes

Each run gets a folder under `runs/` with the resolved config, `meta.json` (code version, data checksums, run hash), metrics, the equity curve, every fill and order, and the strategy's log (and, for a charges run, every charge line). The run hash is a sha256 of the resolved config and the data fingerprint. Two runs with the same config and data get the same hash, and on the same installation their deterministic files (`DETERMINISTIC_FILES` in `runs/writer.py`, which is everything except `meta.json` and `report.txt`, plus `charges.parquet` in a charges run) are byte-identical. The determinism tests check that. `meta.json` and `report.txt` differ between runs because they carry the run id and timestamps.

The hash covers every config field, defaults included. So a new setting changes the hash of every existing run unless its section's serializer drops it while it's at its default (see `EngineSection._serialize` in `runs/config.py` for the pattern). Any new setting needs that, plus a test showing an existing config's hash doesn't change.

## What counts as public

These are the parts other people build on. Changing them needs an issue first.

- The bot API: `Strategy`, `Context`, the intents (`TargetWeights`, `Orders`, `Transfer`, `NoAction`), the order types, and the helpers in `bt.strategy.helpers`.
- The extension protocols: `DataFeed` (`data/feed.py`), `FeeModel` (`execution/fees.py`), `SlippageModel` (`execution/slippage.py`), `Broker`, and `TaxModel`, `PerpTaxModel` and `DeferredTaxModel` (`core/tax.py`).
- Config keys and their defaults ([configuration.md](configuration.md)).
- The run folder layout and the column names in its files.
- The `bt` commands and their flags.

Anything with a leading underscore is private and can change freely.

## Where plugins attach today

- **Strategies:** `bt run --strategies <dir, .py file or module>`. Bots register themselves with `@register("name")`.
- **Tax:** `costs.tax.model = "plugin"` with `target = "package.module:factory"`. The factory returns an object that follows `TaxModel` (and `PerpTaxModel` for perps).
- **Data:** `bt data import` takes CSV or Parquet. It's validated, and stored in the catalog.

The multi-market work adds market packs, user profiles and data adapters on top of these. [multi-market.md](multi-market.md) covers them.

## Tests

```
tests/unit/          one module at a time
tests/golden/        small runs checked against hand-worked numbers
tests/property/      hypothesis tests for invariants (cash never goes missing, and so on)
tests/integration/   whole runs, the CLI, the research tools
tests/support/       fixtures and helpers
```

If your change touches money, add a golden case. Work out the expected numbers by hand, and put the working in the test so a reviewer can follow it.
