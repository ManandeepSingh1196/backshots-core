# backshots

A **back**testing engine for crypto, where your bots call the **shots** on trades.

[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/ManandeepSingh1196/backshots-core/actions/workflows/ci.yml/badge.svg)](https://github.com/ManandeepSingh1196/backshots-core/actions/workflows/ci.yml)

## How this was built

I didn't write the code in this repo. I wanted to see what happens if I only did the design and planning, and left all of the coding to AI.

So I wrote the spec and the milestones, then set up a few Claude agents to build it. One plans tickets and manages branches, one implements each ticket test-first, and one reviews every diff before it can merge. I stepped in only for decisions that were mine to make. The Claude co-author on the commits is intentional, because that's how the project was made.

It worked out better than I expected. There are 2,000+ tests, the accounting is checked against hand-worked numbers, and a test fails if a strategy ever sees a future price.

## What it is

backshots is a plug-n-play engine for crypto bots. You write a bot as a small Python class, give it price data, and backshots runs it the way an exchange would. Orders fill at the next bar's open, fees and slippage are charged, lot sizes and minimums are enforced, and perps pay funding and can be liquidated. The report shows what all of that cost and how many orders would have been rejected. Tax is optional and pluggable.

It supports bars from 1d down to 1m, for spot and USDT perps, and one run can hold both at once (a spot position with a perp hedge, say). Live trading isn't built yet.

## Contents

- [Getting started](#getting-started)
- [Using real data](#using-real-data)
- [Writing a bot](#writing-a-bot)
- [Research tools](#research-tools)
- [Configuration](#configuration)
- [Limitations](#limitations)
- [Project layout](#project-layout)
- [Contributing](#contributing)
- [Disclaimer](#disclaimer)
- [Licence](#licence)

## Getting started

You'll need Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/ManandeepSingh1196/backshots-core
cd backshots-core
uv sync
```

The repo includes three years of synthetic daily prices for two made-up coins, so you can try it without downloading anything:

```sh
uv run bt data import examples/data/SAMPLEAUSDT_1d.csv --symbol SAMPLEAUSDT \
  --market spot --timeframe 1d --source sample --columns ts=time_ms --ts-unit ms
uv run bt data import examples/data/SAMPLEBUSDT_1d.csv --symbol SAMPLEBUSDT \
  --market spot --timeframe 1d --source sample --columns ts=time_ms --ts-unit ms
uv run bt data instruments-import examples/data/instruments.toml

uv run bt run --config examples/sample.toml
```

This runs the bundled moving-average crossover bot and prints a report. Part of it looks like this:

```
strategy ma_cross  params fast=20, slow=100, alloc=0.995
window 2021-01-01 → 2023-12-31 (1095 bars, 1d)
costs fees=venue  slippage=fixed_bps 5  tax=none

metric               |   pre-tax | after-tax
---------------------+-----------+----------
CAGR                 |    64.44% |    64.44%
Sharpe               |      1.38 |      1.38
Max drawdown         |    40.14% |    40.14%

cost                |   USDT | % of initial
--------------------+--------+-------------
Fees                | 264.18 |       2.642%
Slippage            | 132.10 |       1.321%
...
orders 26  rejected 0  canceled 0  skipped 0
```

The returns don't mean anything since the prices are made up. It's just there to show what a run looks like.

Each run gets its own folder under `runs/`. It holds:

- the full config
- the code version and data checksums
- the metrics and equity curve
- every fill and every order, including the rejected ones
- anything your bot logged

`bt show <run>` prints the report again later.

## Using real data

```sh
uv run bt data fetch --symbols BTCUSDT,ETHUSDT --markets spot --timeframes 1d
uv run bt data instruments
uv run bt run buy_hold --set run.start=2022-01-01 --set run.end=2023-12-31 \
  --set 'universe.symbols=["BTCUSDT","ETHUSDT"]'
```

`bt data fetch` downloads from Binance's public archives. `bt data instruments` grabs each symbol's fees, lot sizes and leverage limits. Neither needs an API key.

You can also import your own CSV or Parquet files. They're validated first, and nothing gets patched. If a file has bad rows, it isn't stored and you're told which rows failed. [docs/bringing-data.md](docs/bringing-data.md) covers the details.

## Writing a bot

```python
from pydantic import BaseModel

from bt.strategy.base import Intent, Strategy, TargetWeights
from bt.strategy.context import Context
from bt.strategy.helpers import has_bar_now
from bt.strategy.registry import register


class TrendParams(BaseModel):
    lookback: int = 30


@register("trend")
class Trend(Strategy):
    """Equal weight in every coin that's up over the last `lookback` bars. Cash otherwise."""

    Params = TrendParams

    def warmup_bars(self) -> int:
        assert isinstance(self.params, TrendParams)
        return self.params.lookback + 1

    def on_bar(self, ctx: Context) -> Intent:
        assert isinstance(self.params, TrendParams)
        n = self.params.lookback + 1
        up = [
            s
            for s in ctx.symbols()
            if has_bar_now(ctx, s) and (c := ctx.history(s, n).close)[-1] > c[0]
        ]
        return TargetWeights({s: 0.98 / len(up) for s in up})
```

Save it as `my_bots/trend.py` and run it:

```sh
uv run bt run trend --strategies my_bots --config examples/sample.toml --set params.lookback=60
```

Every bar, your bot gets a `ctx` with prices up to the bar that just closed, and nothing after. It returns either target weights, and the engine works out the trades, or a list of orders. Either way they fill at the next bar's open.

If you run that example, check the costs section. It trades so often that fees and slippage come to about 25% of the starting capital.

[docs/writing-strategies.md](docs/writing-strategies.md) goes into how bots are meant to be structured: sizing buys so they don't get rejected, keeping state, perps, delays, and testing.

## Research tools

```sh
uv run bt sweep       --grid grid.toml --config run.toml
uv run bt walkforward --grid grid.toml --config run.toml
uv run bt stress latest
uv run bt gate        --grid grid.toml --config run.toml --dataset validation --prior-trials 4
```

- `sweep` runs every combination on a parameter grid. A grid file is a `[params]` table of lists, like `lookback = [20, 40, 60, 90]`.
- `walkforward` picks the best parameters on one window and tests them on the next.
- `stress` reruns a finished run with doubled fees, doubled slippage, a bar of delay, and so on.
- `gate` combines all of these into a single pass or fail. With `close_at_end = false` it judges the after-tax liquidation value, the after-tax equity minus the tax due if every open position were closed at the last close. It also adds a regime breakdown, a parameter stability check, and a deflated Sharpe that adjusts for how many variants you've tried. You can set the thresholds in `[research.gate]`.

All four commands work on perp configs too, with tax on, and report the after-tax numbers. The benchmark stays BTCUSDT spot. The gate also counts liquidations.

### Runtimes

Research commands run their jobs in parallel by default (`--workers auto`: the smaller of your cores, the number of runs and 8). `scripts/bench_intraday.py` builds a synthetic random-walk catalog (BTCUSDT, ETHUSDT and SOLUSDT at 5m, 2019 to 2025, 736,416 bars each) and times two things. I measured these on a 12-core i5-12450H laptop (the gate used 8 workers):

| What | Time |
| --- | --- |
| One `ma_cross` backtest, BTCUSDT 5m, 2024 | 9.5 s (13.9 s before the speed-up) |
| `bt gate`, 9-point grid, 3 symbols, 5m, 2019 to 2025 | 549 s on 8 workers |

The numbers are for this laptop; the benchmark prints your CPU and core count, so run it to see yours. A 1d or 1h gate is a small fraction of the 5m time.

Data is split into three periods by date: a design set to experiment on, a validation set to check against now and then, and a holdout you don't touch until the end. The defaults are up to 2023, 2024–2025, and 2026 onwards, and you can change them in the config. The research commands won't run on the holdout. `bt run` only does with `--holdout`.

## Configuration

A run is a TOML file. Apart from the strategy name and the dates, everything has a default:

```toml
[run]
strategy = "ma_cross"
start = 2022-01-01
end = 2023-12-31

[universe]
symbols = ["BTCUSDT", "ETHUSDT"]
kind = "spot"
```

You can override any setting from the command line with `--set section.key=value`. [docs/configuration.md](docs/configuration.md) lists them all.

## Limitations

- No paper or live trading yet.
- There's no order book data, so slippage is estimated rather than simulated.
- The universe is whatever symbols you give it. A coin that lists late or stops trading early is handled (a held position in a delisted coin is written off by default, and the report lists it), but I can't fetch coins that were delisted before today. If your list only has coins that still trade, results look better than they were. The report notes this.

## Project layout

```
src/bt/
  core/        types, events, errors, margin and tax records
  data/        fetch, import, validation, catalog, feeds
  strategy/    Strategy, Context, helpers, registry
  examples/    buy_hold, ma_cross, equal_weight
  execution/   order rules, simulated broker, fees, slippage
  portfolio/   positions, cash, margin, FIFO lots
  costs/       tax models
  engine/      event loop, rebalancing, delays
  analytics/   metrics and the report
  research/    sweep, walk-forward, stress, gate
  runs/        config and run folders
  cli/         the bt command
examples/      sample config and synthetic data
docs/          guides
tests/         unit, golden, property and integration tests
```

## Contributing

Issues and PRs are welcome. The next big step is making backshots work for markets other than crypto (stocks, futures, options, commodities), and I'm hoping a lot of that comes from people who trade them.

- [CONTRIBUTING.md](CONTRIBUTING.md) covers setup, the rules, and how to claim something to work on.
- [ROADMAP.md](ROADMAP.md) lists what's planned and in what order.
- [docs/architecture.md](docs/architecture.md) explains how the engine fits together.
- [docs/multi-market.md](docs/multi-market.md) has the design for the new markets.

If you're reporting a bug, attach the run's `config.toml` and `meta.json`. Between them they pin down the code version and the data that was used.

## Disclaimer

backshots is a research tool. Nothing it outputs is financial, investment or tax advice. Tax and market rules are applied the way you configure them, and it's up to you to check they fit your situation.

## Licence

[GPL-3.0](LICENSE). You can use it for your own trading with private strategies without any obligations. If you distribute a modified version, or something built on top of it, that has to be GPL-3.0 as well.
