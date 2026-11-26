# Configuration

A run is described by one TOML file. Every setting has a default except `run.strategy`, `run.start` and `run.end`. Any key can be overridden from the command line:

```sh
uv run bt run --config run.toml --set run.start=2024-01-01 --set params.fast=10
```

`--set` values are read as TOML, so lists and strings work too: `--set 'universe.symbols=["BTCUSDT"]'`. Misspelled keys are errors, not silently ignored.

The resolved config, with every default filled in, is saved to each run's folder as `config.toml`. You can rerun it as-is.

Here's every section with its defaults.

## [run]

```toml
[run]
strategy = "ma_cross"          # required, the name a bot registered under
start = 2022-01-01             # required, first day (inclusive)
end = 2023-12-31               # required, last day (inclusive)
strategies = []                # where to load bots from: folders, .py files or module names
timeframe = "1d"               # "1d", "4h", "1h", "30m", "15m", "5m" or "1m"
initial_equity = 10000         # starting cash, in the quote currency (USDT)
report_currency = "USDT"       # currency used for amounts in the report
report_fx = 1.0                # report currency per 1 USDT, fixed for the run
close_at_end = true            # sell everything on the last bar so the results are realised
seed = 7                       # seed for anything random
```

With `close_at_end = false` the positions stay open at the end. With a tax model on, the run still reports the after-tax equity it has realised, and also a liquidation value: the after-tax equity minus the tax that would be due if every open position were closed at the last close (no fee on that hypothetical close). The report adds a row for it, the metrics have `deferred_tax_usdt` and `final_equity_usdt_after_tax_liquidation`, and `bt gate` judges the liquidation value. A tax plugin needs a `deferred_tax(positions, lots)` method for this; without one the run stops with a config error (or set `close_at_end = true`).

Sharpe, volatility and Sortino are computed on daily returns whatever the timeframe (the equity curve is sampled once per UTC day, annualised with 365), so a 1h run and a 1d run compare directly. Total return, CAGR, drawdown and Calmar use every bar. The BTC benchmark is built from bars at the run's own timeframe and its correlation is also measured on daily returns.

`report_currency` and `report_fx` only change how the report is shown. Internally everything stays in USDT. For a report in rupees, set `report_currency = "INR"` and `report_fx` to the rate you want to use.

## [universe]

```toml
[universe]
symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]
kind = "spot"                  # "spot" or "perp"
```

Use venue symbols here. For a perp run, the engine adds the `-PERP` suffix itself.

A spot run can also list perp symbols as read-only signals. Here you write the `-PERP` suffix yourself:

```toml
[universe]
symbols = ["BTCUSDT"]
kind = "spot"
signals = ["BTCUSDT-PERP"]     # readable through ctx, never traded
```

Each signal must be a perp in your instrument snapshot, and it needs perp klines at the run's timeframe (and funding, if you read it). `signals` only works with `kind = "spot"`, and it is left out of the saved config when empty. See "Signals" in the strategy guide.

A run can also hold spot and perps together. List the two markets apart (venue symbols, no `-PERP` suffix; the perp is `BTCUSDT-PERP` in your bot):

```toml
[universe]
spot = ["BTCUSDT"]
perp = ["BTCUSDT"]             # trade BTCUSDT-PERP too

[engine]
perp_wallet = 1000             # USDT of initial_equity that starts in the perp book
```

With `spot` or `perp` set, `symbols` and `kind` must not be. If only one of the two lists is given, the config is read as the usual `kind` + `symbols` form (and gets the same run hash). `signals` does not combine with a mixed universe. See "Mixed books" in the strategy guide.

## [params]

Your bot's parameters, passed to its `Params` model. Anything you leave out uses the model's default.

```toml
[params]
fast = 20
slow = 100
```

## [costs]

```toml
[costs]
fees = "venue"                 # each instrument's maker/taker fee

[costs.slippage]
model = "fixed_bps"
bps = 5.0                      # charged against you on every fill

[costs.tax]
model = "none"                 # "none", "india_vda", "india_spec_business" or "plugin"

[costs.ramp]
model = "none"                 # "none" or "assumed"
```

### Tax

Tax is off by default. When it's off, after-tax results equal pre-tax ones, and the report says tax wasn't modelled.

`india_vda` applies India's rules for crypto (VDA) on spot and on perps:

```toml
[costs.tax]
model = "india_vda"
rate = 0.30                    # flat tax on gains
cess = 0.04                    # on top of the tax
tds_rate = 0.01                # withheld on each spot sale
perp_tds_rate = 0.0            # withheld on the notional of each perp close
funding_taxable = true         # perps: funding received is a taxable gain
fees_deductible = false
```

To use your own rules, write a plugin:

```toml
[costs.tax]
model = "plugin"
target = "my_tax.uk:make_model"    # module:function
params = { rate = 0.2 }            # passed to the function as keyword arguments
```

The function has to return an object with `on_fill`, `on_funding`, `on_period_end` and `sale_withholding` methods (plus `on_liquidation` for perp runs). See the `TaxModel` protocol in `bt.core.tax`. The plugin's file is recorded in the run's `meta.json` along with the strategy files.

On perps, every close is a disposal taxed on its own gain (first in, first out, long or short), a flip closes the whole position first, and a liquidation is a loss disposal at the liquidation price. Funding you receive is taxed when it's credited; funding you pay is never deducted. Losses never offset other gains and nothing is carried forward. `perp_tds_rate` defaults to 0 because an exchange that margins in rupees often withholds nothing; set it if yours does. `tds_rate` only ever applies to spot. `perp_taxed_as_vda = false` on a perp run is refused, because `india_vda` only models the strict reading; use `india_spec_business` or a plugin for anything else.

`india_spec_business` is for sensitivity runs only. It reads perp profit as business income, which is a contested reading of the law, so it is never a default and the report labels it that way:

```toml
[costs.tax]
model = "india_spec_business"
rate = 0.30
cess = 0.04
tds_rate = 0.01                # spot only; there is no perp TDS
carry_forward_years = 4
```

Spot is taxed exactly as in `india_vda`. On perps, the realised profit of every close and liquidation, plus funding received, minus funding paid and minus perp fees, is added up for each Indian financial year (1 April to 31 March). A positive total is taxed at `rate * (1 + cess)`. A negative total is carried forward for `carry_forward_years` years and used, oldest first, against later perp profit only. Perp losses never offset spot gains and spot losses never offset perp profit. The report's effective rate is tax divided by (positive spot gains + positive yearly perp nets). Tax is accrued as the year goes: after every perp fill, funding payment or liquidation the model charges the change in that year's liability, which can be negative when a later loss releases tax charged earlier.

A plugin used on a perp run also needs an `on_liquidation(symbol, ts, qty, price)` method (see `PerpTaxModel` in `bt.core.tax`); a run without one fails before it starts.

### Ramp

The cost of moving money between your bank and the exchange. It's shown in the report but isn't part of the equity curve.

```toml
[costs.ramp]
model = "assumed"
on_bps = 100.0                 # 1% going in
off_bps = 100.0                # 1% coming out
```

## [engine]

```toml
[engine]
rebalance_band = 0.02          # skip target-weight trades smaller than this share of equity
order_ttl_bars = 3             # unfilled orders expire after this many bars
global_max_leverage = 2.0      # cap on total exposure / equity
max_drawdown_kill = "off"      # or a fraction like 0.5: close everything and stop past this drawdown
gap_buffer = 0.005             # extra cash held back on buys in case the next open gaps up
perp_leverage = 2.0            # isolated margin leverage, capped by each instrument's max_leverage
signal_delay_bars = 0          # send each decision this many bars late
delisted_mark = "zero"         # "zero" or "last": what a held position of a delisted coin is worth
same_step_proceeds = false     # spot Orders: let market sells sent with a buy count towards paying for it
perp_wallet = 0.0              # mixed runs only: USDT of initial_equity that starts in the perp book
```

Slippage (in bps) plus `gap_buffer` is what bots see as `ctx.buy_buffer`.

`delisted_mark` decides what happens to a position you still hold when its coin stops trading before the window ends. With `"zero"` (the default, and the harsh choice) a spot position is written off: its whole cost is a realised loss, no tax is charged for it and nothing is withheld. A perp is closed at its bankruptcy price like a liquidation, so you lose its posted margin. With `"last"` the position is sold at the coin's last close with no fee and no slippage, like any other sale, so tax and TDS apply. Either way the report lists the event.

`same_step_proceeds` only matters when a strategy returns `Orders` (target weights always work this way). It is off by default so that configs saved before it existed reproduce exactly, with the same run id. Turn it on for rotations that sell one coin and buy another in the same bar. With it on, the intent's sells are checked before its buys, and every market sell, including one still open from an earlier bar, is credited to the buys at a haircut: last close less fee, less `buy_buffer`, less tax and TDS. Limit and stop sells are never credited. Perp runs are unaffected. When it is off, a buy that depends on a sale in the same step is rejected `insufficient_cash`. The key is only written to the saved config when it is on, so switching it on gives the run a different hash.

`perp_wallet` is only for mixed spot + perp runs, where it must be above 0 and below `initial_equity`: the spot book starts with the rest. In every other run it must be 0, and it is left out of the saved config while it is 0, so older configs keep their hash.

## [data]

```toml
[data]
source = "binance"             # which source in the data folder; can be left out if there's only one
```

## [research]

These settings are used by `sweep`, `walkforward`, `stress` and `gate`.

Worker processes are not a config setting but a command-line option, `--workers`. It defaults to `auto`, which means the smaller of your core count, the number of runs and 8. Pass an integer (1 up to your core count) to choose; `--workers 1` runs everything in the one process. The results are the same for any worker count.

```toml
[research.splits]
design_end = 2023-12-31        # validation starts the next day
validation_end = 2025-12-31    # holdout starts the next day

[research.walk]
walk_start = 2022-01-01        # the walk-forward ends at validation_end
train_months = 24
test_months = 6

[research.gate]
min_oos_sharpe = 0.8           # out-of-sample Sharpe, after tax
max_oos_drawdown = 0.35
min_stress_sharpe = 0.4        # Sharpe under 2x fees and 2x slippage
max_btc_correlation = 0.5
stability_tolerance = 0.30     # how far neighbouring parameters may fall off
min_positive_regimes = 3       # regimes that have to end positive

[[research.regimes]]
name = "2020-21 bull"
start = 2020-01-01
end = 2021-12-31
# ...plus "2022 bear", "2023-24 recovery" and "2025" by default
```

If you set `regimes`, your list replaces the defaults entirely, and `min_positive_regimes` can't be more than the number of regimes you list. Regimes and the walk-forward can't reach past `validation_end`. The holdout stays untouched.

Every run and gate report prints the splits it used, so you can always tell if a result came from custom splits.
