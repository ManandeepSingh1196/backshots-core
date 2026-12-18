# Configuration

A run is described by one TOML file. Every setting has a default except `run.strategy`, `run.start` and `run.end`. Any key can be overridden from the command line:

```sh
uv run bt run --config run.toml --set run.start=2024-01-01 --set params.fast=10
```

`--set` values are read as TOML, so lists and strings work too: `--set 'universe.symbols=["BTCUSDT"]'`. Misspelled keys are errors, not silently ignored.

The resolved config, with every default filled in, is saved to each run's folder as `config.toml`. You can rerun it as-is.

Settings come in layers, each overriding the one before: engine defaults, a market pack, a user profile, the config file, then `--set`. Tables merge key by key; a list or a plain value replaces what was there. `bt run` saves which layer set each key in `sources.json` in the run folder (`default`, `pack`, `profile`, `config` or `set`). A list or an inline table such as `costs.tax` counts as one key. A market pack is loaded with `market.pack` (see [packs.md](packs.md)); a profile with `market.profile` (below).

### Profiles

`market.profile = "<path>"` (in the config or `--set`) loads a TOML file of personal settings as the profile layer, between the pack and the config file. `~` is expanded and a relative path is relative to the current directory. A profile may set only `run.initial_equity`, `run.report_currency`, `run.report_fx`, and anything under `costs` and `engine`; any other key is a `ConfigError`. The values are saved with the run (sources say `profile`); the path is not.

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
# base_currency = "USDT"      # optional, exact quote currency required for every instrument
```

Set `run.base_currency` to require every traded and signal instrument to use that quote currency. An automatic benchmark with a different quote is omitted. `bt gate` requires a usable BTCUSDT benchmark for its BTC-relative check. If the benchmark is excluded because of its quote, that check fails and the gate report names both currencies. The setting is saved and hashed when present. Omitting it preserves the existing behavior and run hash. Amounts use the existing report conventions.

With `close_at_end = false` the positions stay open at the end. With a tax model on, the run still reports the after-tax equity it has realised, and also a liquidation value: the after-tax equity minus the tax that would be due if every open position were closed at the last close (no fee on that hypothetical close). The report adds a row for it, the metrics have `deferred_tax_usdt` and `final_equity_usdt_after_tax_liquidation`, and `bt gate` judges the liquidation value. A tax plugin needs a `deferred_tax(positions, lots)` method for this; without one the run stops with a config error (or set `close_at_end = true`).

Sharpe, volatility and Sortino are computed on daily returns whatever the timeframe (the equity curve is sampled once per UTC day, annualised with 365), so a 1h run and a 1d run compare directly. Total return, CAGR, drawdown and Calmar use every bar. The BTC benchmark is built from bars at the run's own timeframe and its correlation is also measured on daily returns.

`report_currency` and `report_fx` only change how the report is shown. Internally everything stays in USDT. For a report in euros, set `report_currency = "EUR"` and `report_fx` to the rate you want to use.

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
fees = "venue"                 # "venue": each instrument's maker/taker fee; "charges": charge rows

[costs.slippage]
model = "fixed_bps"
bps = 5.0                      # charged against you on every fill

[costs.tax]
model = "none"                 # "none", "per_disposal", "yearly_net" or "plugin"

[costs.ramp]
model = "none"                 # "none" or "assumed"
```

### Charge lines (`costs.fees = "charges"`)

With `fees = "charges"` a fill's fee is the sum of its charge lines, not the venue rate. The rows are a pack's `charges.toml` (see `packs.md`) plus any `[[costs.charges]]` rows you add, which use the same keys:

```toml
[costs]
fees = "charges"

[[costs.charges]]              # replaces the pack's rows named "brokerage"
name = "brokerage"
applies_to = ["spot"]
side = "both"
on = "notional"
rate = 0.0002
effective_from = 2025-04-01
```

- A row in `costs.charges` replaces every pack row with the same `name`; rows never merge. A row set by a profile has origin `profile`, one set in the config file or `--set` has origin `config`.
- `costs.charges` with `fees = "venue"`, or `fees = "charges"` with no rows at all (pack and config), is a `ConfigError`. So are overlapping rows and bad `of` names.
- The trading day of a fill is its time in the calendar's `tz` (UTC without a calendar). Lines hit cash at three points: with the fill (in `Fill.fee`), when its order is no longer open (`per_order` amounts), and at the first step of a later trading day or at the end of the run (clamps to `min`/`max`, `per_security_sold_per_day`, and the intraday adjustment), before the strategy is called. A day-end line is never posted before its day has ended. A charge can take cash below zero; it is applied anyway and the run logs a `charge_overdraft` message. While cash is below zero, a spot tax that cannot be paid waits as tax payable and is paid when cash returns (as a perp book already does), and a release of withholding goes through. Withholding on a sale is only taken from cash that is there: what cannot be taken is logged as `withholding_shortfall` and later subtracted from the release, as for perp. The broker accepts no buys while cash is negative.
- Cash is reserved for an order with an upper bound from the rows in force on the deciding step's day (`ChargeSchedule.upper_bound`; the largest over that day and every later day on which a row takes effect, however far ahead, since the order fills on a later bar; a rate rise already in the schedule makes the reservation conservative from now on): the larger of `rate * notional` and `min` per name, plus `per_order` amounts, times one plus the rates of the `charges` rows that tax it.
- Liquidation and delisting fills (the engine's own, not the broker's) carry no charges.
- The tax model's withholding estimate for a sale still uses the instrument's venue taker fee, not the charge lines.
- Lines other than fill-stage ones are costs only. They do not change positions or lots, and the tax model does not see them (tax treatment of them is not modelled yet). Fill-stage lines are deductible exactly as fees are.
- A charges run also writes `charges.parquet` (`ts`, `day`, `stage`, `name`, `origin`, `symbol`, `order_id`, `amount`) and adds `charges_by_name.<name>`, `charges_intraday_by_name.<name>` and `intraday_adjustment_usdt` to the metrics; the report gets a Charges table. Fees in the metrics include every line. Both the taxed pass and the pre-tax shadow pass use charges. `bt research` and `bt gate` do not support `fees = "charges"` yet and refuse it with a `ConfigError` (once the first pass is built, after the data is read).

### Tax

Tax is off by default. When it's off, after-tax results equal pre-tax ones, and the report says tax wasn't modelled.

`per_disposal` taxes each disposal's gain on its own, on spot and on perps. Losses are ignored, and optional withholding is taken from each sale:

```toml
[costs.tax]
model = "per_disposal"
rate = 0.30                    # required: flat tax on gains
surcharge = 0.04               # tax = gain * rate * (1 + surcharge); default 0
withholding_rate = 0.01        # withheld on each spot sale; default 0
perp_withholding_rate = 0.0    # withheld on the notional of each perp close; default 0
funding_taxable = true         # perps: funding received is a taxable gain
fees_deductible = false
tax_year_start = "01-01"       # "MM-DD", the day a tax year starts; default "01-01"
tax_year_tz = "UTC"            # IANA time zone of that day; default "UTC"
```

`rate` has no default, because a default would silently change your results. The tax year is a setting: a tax year is named by the calendar year in which it starts (in `tax_year_tz`), so `tax_year_start = "04-01"` makes 2024 the year from 1 April 2024 to 31 March 2025. Withholding is held per tax year and symbol, counted in the after-tax equity as a receivable, and released at the first bar after the tax year ends. In reports a year is labelled `2024` when it starts on 1 January and `2024-25` otherwise. An invalid date or time zone is a config error.

To use your own rules, write a plugin:

```toml
[costs.tax]
model = "plugin"
target = "my_tax.uk:make_model"    # module:function
params = { rate = 0.2 }            # passed to the function as keyword arguments
```

The function has to return an object with `on_fill`, `on_funding`, `on_period_end` and `sale_withholding` methods (plus `on_liquidation` for perp runs). See the `TaxModel` protocol in `bt.core.tax`. The plugin's file is recorded in the run's `meta.json` along with the strategy files.

On perps, every close is a disposal taxed on its own gain (first in, first out, long or short), a flip closes the whole position first, and a liquidation is a loss disposal at the liquidation price. Funding you receive is taxed when it's credited; funding you pay is never deducted. Losses never offset other gains and nothing is carried forward. `perp_withholding_rate` defaults to 0 because many exchanges withhold nothing on perps; set it if yours does. `withholding_rate` only ever applies to spot.

`yearly_net` is for sensitivity runs only. It nets perp profit per tax year, which is a contested reading in some countries, so it is never a default and the report labels it that way:

```toml
[costs.tax]
model = "yearly_net"
rate = 0.30                    # required
surcharge = 0.04
withholding_rate = 0.01        # spot only; there is no perp withholding
carry_forward_years = 4        # required
tax_year_start = "01-01"
tax_year_tz = "UTC"
```

Spot is taxed exactly as in `per_disposal`. On perps, the realised profit of every close and liquidation, plus funding received, minus funding paid and minus perp fees, is added up for each tax year. A positive total is taxed at `rate * (1 + surcharge)`. A negative total is carried forward for `carry_forward_years` years and used, oldest first, against later perp profit only. Perp losses never offset spot gains and spot losses never offset perp profit. The report's effective rate is tax divided by (positive spot gains + positive yearly perp nets). Tax is accrued as the year goes: after every perp fill, funding payment or liquidation the model charges the change in that year's liability, which can be negative when a later loss releases tax charged earlier.

A plugin tax model may have a `tax_year` attribute (a `bt.core.tax.TaxYear`). Without one, the report groups its events by calendar year in UTC. The event kinds are `disposal`, `funding`, `withheld`, `withholding_released` and `business_accrual`.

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

`delisted_mark` decides what happens to a position you still hold when its coin stops trading before the window ends. With `"zero"` (the default, and the harsh choice) a spot position is written off: its whole cost is a realised loss, no tax is charged for it and nothing is withheld. A perp is closed at its bankruptcy price like a liquidation, so you lose its posted margin. With `"last"` the position is sold at the coin's last close with no fee and no slippage, like any other sale, so tax and withholding apply. Either way the report lists the event.

`same_step_proceeds` only matters when a strategy returns `Orders` (target weights always work this way). It is off by default so that configs saved before it existed reproduce exactly, with the same run id. Turn it on for rotations that sell one coin and buy another in the same bar. With it on, the intent's sells are checked before its buys, and every market sell, including one still open from an earlier bar, is credited to the buys at a haircut: last close less fee, less `buy_buffer`, less tax and withholding. Limit and stop sells are never credited. Perp runs are unaffected. When it is off, a buy that depends on a sale in the same step is rejected `insufficient_cash`. The key is only written to the saved config when it is on, so switching it on gives the run a different hash.

`perp_wallet` is only for mixed spot + perp runs, where it must be above 0 and below `initial_equity`: the spot book starts with the rest. In every other run it must be 0, and it is left out of the saved config while it is 0, so older configs keep their hash.

## [data]

```toml
[data]
source = "binance"             # which source in the data folder; can be left out if there's only one
```

## [market]

| Key | Default | Meaning |
| --- | --- | --- |
| `profile` | none | Path of a user profile file, loaded as the "profile" layer, then dropped. Never saved. See Profiles above |
| `pack` | none | A market pack: an installed pack's name, or a folder path (contains `/`, or starts with `.` or `~`). Loaded as the "pack" layer, then dropped. Never saved. See [packs.md](packs.md) |
| `pack_id` | set by loading | `name version sha256:...` of the pack used. Saved and hashed, so a saved config reproduces the run without the pack |

## [market.calendar]

Optional. Leave it out and a run trades 24/7 on UTC days, as before (and the section is not saved to the run's config or hashed).

```toml
[market.calendar]
tz = "America/New_York"                        # IANA name
sessions = ["09:30-16:00"]                     # local times; several parts a day are allowed
weekdays = ["mon", "tue", "wed", "thu", "fri"] # the default
holidays = ["2025-01-01", "2025-07-04"]
half_days = { "2025-11-28" = ["09:30-13:00"] } # replaces that day's sessions
```

`sessions` is required. A part must close after it opens (none may cross midnight) and the parts of a day must not overlap. A holiday wins over a half day. A bad timezone, time, date or weekday name, or an unknown key, is a `ConfigError`.

With a calendar, every intraday bar must open inside a session part (`[open, close)`). It may run past the part's close only as the part's last bar. Bars are stored on the UTC timeframe grid, so hourly data for a `09:30-16:00` New York session opens on the UTC hour, at 10:00 through 15:00 local; the hour from 09:00 starts before the open and stops the run with a `DataError`, like any other bar outside the sessions. Use 30-minute bars to keep the first half hour. Daily bars are stamped 00:00 UTC and belong to the trading day of their UTC date. Time between sessions, weekends and holidays are not counted as missing bars. The run window is still `run.start` to `run.end` in UTC dates, and the report's "data covers..." warning compares against the first and last grid bars of the sessions inside it. Daily sampling (Sharpe, volatility, correlation) takes the last in-session bar of each trading day, for the benchmark too, and a session's last bar counts for its session's day even if it closes after midnight.

Annualisation follows the calendar. Sharpe, volatility and Sortino (and the benchmark's Sharpe and the gate's deflated Sharpe) use the square root of the calendar's trading days a year, about 252 for New York, instead of 365. CAGR and the report's `years` come from the wall-clock time between the first and last timestamps. A calendar with no weekly sessions gives NaN for the ratios. Without a calendar everything is as before.

A date may not be both a holiday and a half day. `weekdays` are saved in Monday-first order. A session part that starts inside a DST gap resolves to the time before the clock change.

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
