# Multi-market design

Status: proposed. This is the design the [roadmap](../ROADMAP.md) follows. If something here turns out to be wrong once you're building it, open an issue and we'll change the doc.

The goal is to backtest markets other than crypto (stocks, dated futures, options, commodities) without building any one exchange, country or person into the engine. Crypto keeps working exactly as it does now.

## Where each kind of fact lives

| Kind of fact | Examples | Where it lives |
| --- | --- | --- |
| How things work | FIFO lots, margin maths, expiry settlement | Engine code |
| True for everyone trading a market | Sessions, holidays, lot sizes, exchange and government charges, which tax rules apply | A **market pack**: data files, every row dated and with a source link. Outside this repo |
| True only for you | Broker fees, your tax rate, losses carried in from earlier years, capital, leverage, slippage | Your **user profile** or the run config |

A simple test: if two people trading the same market could have different values, it's a user setting.

The engine never ships a default for a user setting that changes results. If a run needs one and it isn't set, the run stops with a config error naming it. Costs that can be left out (broker fees, say) default to off, and the report says they weren't modelled, the same way it does for tax today.

## Config layers

Each layer overrides the one before it:

```
engine defaults
  → market pack       [market] pack = "some_package" or "./packs/my-exchange"
  → user profile      [market] profile = "~/.config/backshots/profile.toml"
  → run config        run.toml
  → command line      --set key=value
```

The saved config records which layer set each value, so you can tell a choice you made from a pack default. The pack's name, version and a hash of its contents (the `pack_id`) are saved under `[market]` in the run's `config.toml`, so they are part of the run hash; they are not in `meta.json`. A hash can show that a pack changed but can't bring the old version back, so each run also saves a copy of the pack files it used in its run folder. A run can then be reproduced even after the pack is edited or deleted. The values taken from your profile are saved with the run; the profile's path isn't.

New keys follow the existing rule. The run hash covers every config field, so each new key has to be dropped from the saved config while it's at its default, the way `EngineSection` does it, and needs a test showing existing run hashes don't change.

## Market packs

A pack is a folder, either inside an installed Python package or a local path:

```
<pack>/
  pack.toml        name, version, base currency, calendar, tax year, margin defaults, adapter
  charges.toml     exchange and government charges
  tax.toml         tax buckets and how they offset each other
  calendar.toml    sessions, and holidays if the data adapter doesn't supply them
  contracts.toml   dated lot sizes and multipliers, where the data doesn't have them
  SOURCES.md       every source used, and when it was last checked
```

`pack.toml` has `name`, `version` (semver), `base_currency`, `markets`, `last_reviewed` and `maintainers`.

Packs follow a few rules:
- Every row has an `effective_from` date and a `source` link.
- A rate change adds a new row with a new `effective_from`. Old rows are never edited.
- Each rate change comes with a test on each side of the date.

`bt packs list`, `bt packs show <name> [--on DATE]` and `bt packs check` list packs, show the rules in force on a date, and check for overlapping dates, missing sources and references to charges that don't exist.

## Interfaces

These sketches show the intended shape. Exact signatures get settled in each issue.

### Calendar

```python
class Calendar(Protocol):
    tz: tzinfo

    def is_trading_day(self, d: date) -> bool: ...
    def sessions(self, d: date) -> list[tuple[datetime, datetime]]: ...  # UTC, may be empty
    def next_trading_day(self, d: date) -> date: ...
    def periods_per_year(self, timeframe: Timeframe) -> float: ...
```

`periods_per_year` depends on the timeframe because session length matters: with 252 trading days of 6.25 hours, a 1h series has about 1,575 bars a year, not 252 × 24. CAGR is worked out from the first and last timestamps rather than by counting bars, so gaps between sessions don't distort it. Crypto's calendar is 24/7 with 365 days, which gives the same numbers as today.

Sessions may cross midnight or have more than one part a day (an evening session, for example). Daily sampling uses trading days in the calendar's timezone.

### Contract specs

```python
class ContractSpec(Protocol):
    def spec(self, symbol: str, on: date) -> Instrument: ...  # the spec in force on that date
    def listed(self, on: date, underlying: str | None = None) -> list[Instrument]: ...
```

`listed()` only returns contracts listed on or before `on`. That's what stops a strategy from seeing contracts that don't exist yet.

New instrument fields: `multiplier`, `lot_size`, `expiry`, `underlying`, `strike`, `option_type`, `exercise_style`, `settlement` (`cash` or `physical`), and `segment`, a free label that charges and tax rules use to pick instruments. Existing fields keep their meaning. `lot_size` works alongside `qty_step`, and order quantities round toward zero to whole lots.

### Costs

The existing `FeeModel` stays, and crypto keeps using it. Charge lines are a second cost model, chosen with `costs.fees = "charges"`.

Charges are worked out in three stages, because not everything can be decided from a single fill:

1. **Per fill:** percentage charges on notional, premium or exercise value.
2. **Per order:** fixed per-order amounts, and minimums and caps across all of an order's fills.
3. **End of trading day:** charges per security sold per day, and anything that depends on whether a position was opened and closed on the same day.

Charges on other charges (a sales tax on brokerage, for example) are worked out last at each stage.

Whether a trade is intraday isn't known when it fills, because the position might be closed later the same day. Using it at fill time would be look-ahead. So fills are charged at the non-intraday rate first, and the difference is posted at the end of the trading day once it's known. The report shows these adjustments as their own lines. The end-of-day figures are day totals: a run posts, at each fill, the change that fill makes to them, so `day` and `intraday` lines can be of either sign and add up to the day's total.

```python
class CostModel(Protocol):
    def on_fill(self, f: FillContext) -> list[ChargeLine]: ...
    def on_order_done(self, order_id: str, fills: Sequence[FillContext]) -> list[ChargeLine]: ...
    def on_day_end(self, day: date, fills: Sequence[FillContext]) -> list[ChargeLine]: ...
```

Each `ChargeLine` has a name, an amount, and where it came from (pack, profile or config). For runs that use charge lines, the per-line breakdown goes into `charges.parquet`. `trades.parquet` keeps its current columns: its `fee` column holds the fee part only, and `cash_flow` also pays the other charges (`Fill.charges`).

A charge row looks like this:

| Field | Meaning |
| --- | --- |
| `name` | e.g. `"transaction_tax"`, `"stamp"`, `"exchange"`, `"regulator"`, `"sales_tax"`, `"brokerage"`, `"depository"` |
| `applies_to` | Segments or instrument kinds, or `"*"` |
| `side` | `buy`, `sell` or `both` |
| `on` | `notional`, `premium`, `exercise_value`, `per_order`, `per_security_sold_per_day` or `charges` |
| `rate` or `amount` | A fraction of the base, or a fixed amount in the base currency |
| `of` | With `on = "charges"`: which other charges it applies to |
| `min` / `max` | A floor and a cap, per order |
| `intraday` | `any`, `true` or `false` |
| `effective_from` / `effective_to` | The fill date picks the row in force |
| `source` | A link. Required in packs, optional in profiles |

For example, using a made-up exchange:

```toml
[[charges]]
name = "transaction_tax"
applies_to = ["option"]
side = "sell"
on = "premium"
rate = 0.001
effective_from = 2025-04-01
source = "https://example.org/notice-2025-17"

[[charges]]
name = "sales_tax"
applies_to = ["*"]
side = "both"
on = "charges"
of = ["brokerage", "exchange", "regulator"]
rate = 0.18
effective_from = 2017-07-01
source = "https://example.org/sales-tax-act"
```

Two rows with the same name and scope can't have overlapping dates, and `of` has to name charges that exist.

### Tax

`TaxModel`, `PerpTaxModel` and `DeferredTaxModel` stay as they are, and existing tax plugins keep working. A rules-based tax model is added as a new model, configured from the pack and the profile.

New hooks are optional. The engine only calls them if a model has them, the same way it checks for `on_liquidation` on perps today:

```python
def on_dividend(self, symbol: str, ts: datetime, amount: float) -> list[TaxEvent]: ...
def on_corporate_action(self, event: CorporateAction, lots: LotBook) -> list[TaxEvent]: ...
def on_expiry(self, fill: Fill, inst: Instrument, lots: LotBook) -> list[TaxEvent]: ...
```

The rules-based model is a list of **buckets**:

| Field | Meaning |
| --- | --- |
| `name` | e.g. `"short_term"`, `"long_term"`, `"business"`, `"speculative"` |
| `match` | Which disposals land here: segment or kind, holding period, intraday or not |
| `holding_period` | In months or days, as the rules state it. Months are calendar months, not 30-day blocks |
| `netting` | `per_disposal` (each gain taxed alone, losses ignored) or `per_tax_year` (gains and losses netted over the year) |
| `rate` | A number when it's the same for everyone, or `"profile:<key>"` when it depends on the person |
| `multiplier` | Surcharges and similar on top of the rate. The user can override it |
| `exemption` | A yearly exempt amount, or `"profile:<key>"` |
| `carry_forward_years` | 0 means losses can't be carried forward |
| `includes` | Other flows that count here: funding, fees, dividends |
| `withholding` | An optional tax withheld at the time of sale (rate, base, whether it's refunded) |

An **offset table** says which bucket's losses can reduce which bucket's gains, and in what order. The pack sets the order, because it changes the result when a loss could go against more than one kind of gain.

The tax year comes from the pack: `tax_year = { start = "01-01", tz = "UTC" }`.

Each tax year is worked out in this order:
1. Net within each bucket.
2. Apply this year's offsets, in the order the pack gives.
3. Apply carried losses, oldest first.
4. Apply the exemption.
5. Tax = taxable × rate × multiplier.
6. Carry the remaining losses forward, and drop any that have expired.

Tax can be paid as the year goes (`accrual = "running"`, like crypto today) or at year end (`"year_end"`).

### Corporate actions

The data adapter supplies splits, bonus issues, dividends, symbol changes and delistings. The engine adjusts quantities and prices. How each event changes tax lots is a tax rule, not an engine rule, because countries differ. A split usually keeps the cost basis and holding dates; a bonus issue is often treated as new shares with their own cost and date. So `on_corporate_action` decides what happens to the lots, and the rules-based model reads it from the pack.

Strategies get split- and dividend-adjusted price history for their signals, and fills always happen at the real traded price.

### Price limits

A bar can be flagged as locked at its upper or lower limit, and orders on the locked side don't fill. The flag comes from the data adapter. Treating `high == low` as locked is available as an option, but it's off by default, because a quiet bar can look the same. Set with `engine.locked_bar = "no_fill"` or `"ignore"`.

### Margin

```python
class MarginModel(Protocol):
    def initial(self, book: Mapping[str, PositionView], marks: Mapping[str, float]) -> float: ...
    def maintenance(
        self, book: Mapping[str, PositionView], marks: Mapping[str, float]
    ) -> float: ...
```

The default adds up per-instrument percentages from the pack, with no credit for hedges. Hedge-aware margin can be a plugin. Crypto perps keep their current margin and liquidation rules.

Futures settle daily at the exchange's settlement price, and the variation margin moves cash each day. If equity falls below maintenance, `engine.margin_call = "liquidate"` (the default, which closes at the next bar's open) or `"stop_run"` applies.

At expiry, futures cash-settle at the final settlement price. Options settle at intrinsic value: in-the-money options are exercised automatically and out-of-the-money ones expire worthless. Physical settlement comes later.

### Data adapters

```python
class DataAdapter(Protocol):
    name: str

    def fetch(self, dest: Path, start: date, end: date) -> FetchReport: ...  # the only network call
    def bars(self, root: Path, symbols: Sequence[str], start: date, end: date) -> BarFrame: ...
    def instruments(self, root: Path) -> ContractSpec: ...
    def corporate_actions(self, root: Path) -> list[CorporateAction]: ...
    def settlement_prices(self, root: Path) -> SettlementFrame: ...
    def holidays(self, root: Path) -> set[date]: ...
```

Only `bt data fetch <adapter>` calls `fetch`. Downloaded data goes into your data folder and is never committed. Tests use small synthetic files.

### Base currency

`run.base_currency` is the currency everything is accounted in. When it's set, every instrument's quote currency has to match it. When it isn't, a run behaves exactly as it does today. Holding instruments in more than one currency in the same run is out of scope.

Existing metric and column names that end in `_usdt` stay as they are for crypto runs, so their outputs don't change. How they're named for other base currencies is an open question below.

## User profile

Your profile holds the settings that are only true for you. It lives outside any repo, at `~/.config/backshots/profile.toml` by default or wherever `[market] profile` points. Any key can also be set in the run config or with `--set profile.<key>=...`.

`[profile.broker]`

| Key | Default | Meaning |
| --- | --- | --- |
| `name` | `""` | A label for the report |
| `per_order` | off | Flat brokerage per order, by segment |
| `rate`, `min`, `max` | off | Percentage brokerage, with a floor and a cap per order |
| `per_security_sold_per_day` | off | Depository-style charge |
| `charges` | `[]` | Anything else, as full charge rows |
| `margin_funding_rate` | off | Yearly interest on borrowed money. When it's set, leverage above 1× is allowed on cash stocks |
| `fixed_costs_per_year` | `{}` | Things like a server or filing fees. Reported on their own line, not in the equity curve |

`[profile.tax]`

| Key | Default | Meaning |
| --- | --- | --- |
| `marginal_rate` | required if a bucket uses it | Your rate for buckets marked `"profile:tax.marginal_rate"` |
| `multiplier` | pack value | Overrides the pack's surcharge multiplier |
| `regime` | pack default | If a pack defines more than one |
| `exemptions_available` | pack value | How much of each yearly exemption you have left |
| `classification` | pack value | Override how a segment is taxed, but only into buckets the pack defines |
| `opening_losses` | `[]` | Losses carried in: `{ bucket, year, amount }` |
| `accrual` | pack value | `running` or `year_end` |

`[profile.execution]` covers slippage by segment (in bps, or points for options), `risk_free_rate` (default 0, used for Sharpe), and `locked_bar`. `[profile.account]` can set `initial_equity`, `max_leverage` and `max_drawdown_kill` for every run.

Unknown keys are errors. Rates have to be in [0, 1), and amounts ≥ 0 and finite. Opening losses have to be from before the run starts; ones that would already have expired are flagged.

## The report

Runs that use these features get extra sections: each charge line on its own, tax per bucket per year (gross, offsets used, losses carried, exemption used, tax), and "settings that changed results", which lists every profile value used and every pack value you overrode.

## Acceptance cases

Each is a small, fully hand-worked case with an explicit profile and a made-up pack:

| # | Case | Checks |
| --- | --- | --- |
| G1 | One stock bought and sold | Every charge line, to the smallest currency unit |
| G2 | A year of stock trades with short- and long-term gains and losses and an exemption | Offsets, exemption, carry-forward and tax |
| G3 | A future held for 3 days and through expiry | Daily variation margin, final settlement, charges |
| G4 | An option spread held to expiry with one leg in the money | Premium charges, exercise, settlement |
| G5 | A split and a bonus issue on a held stock, under two different lot rules | Quantity, cost basis, holding dates |
| G6 | A losing year followed by a winning one | Netting, carry-forward used oldest first, expired losses |
| G7 | Same-day buy and sell vs. buy one day, sell the next | The end-of-day intraday adjustment |
| G8 | Every existing crypto test | Unchanged results and run hashes |

## Open questions

- Should metric and column names for non-USDT runs end in the base currency (`_inr`, `_usd`), or in a neutral `_base`?
- Should market packs be discovered through Python entry points, or only by path and module name, the way tax plugins are today?
- How much of a corporate-action feed can be checked automatically against prices, to catch missing events?
