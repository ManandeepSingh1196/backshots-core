# Changelog

## Unreleased

### Added

- Charges in the cash path (spot only): `Fill.charges` is paid with the fee and counted in `fees_paid`; it is not tax-deductible. `BrokerSim(charges=, trading_day=)` prices each fill from a `ChargeLedger` and rejects any fill that cannot pay, including sells and close-at-end sells (logged as `close_at_end_rejected`). `weights_to_orders` and `validate_order` take an optional spot-only `fee_bound`. Perp instruments are refused with charges or a fee bound. A spot sale with charges that would lower cash below zero raises `PortfolioError`. Completed runs without charges are unchanged.
- Charge rows in the config. `costs.fees = "charges"` and `[[costs.charges]]` rows (the `charges.toml` keys, `source` optional) are validated when the config loads, together with the pack's rows. A config row replaces every pack row of the same `name`; rows are never merged. Research commands refuse a charges config. Venue-fee configs and run hashes are unchanged.
- Charge runs. `bt run` works with `costs.fees = "charges"` on spot (a traded perp is refused, and so are the research commands). Orders are sized and reserved with an estimate of their charges, each fill pays its lines, a closing sell that can't pay leaves the position open (its tax is deferred), and a rejected kill-switch order is retried. The run folder gains `charges.parquet`, the metrics `charges_by_name.<name>`, `charges_intraday_by_name.<name>` and `intraday_adjustment_usdt`, and the report a Charges table. A config with a `market.pack_id` needs that pack. Runs without charges are unchanged.
- Rules-based tax maths (`bt.costs.tax_rules`): tax buckets and an offset table parsed from plain tables, holding periods in calendar months or days, and a yearly assessment with netting, offsets, loss carry-forward and expiry, and exemptions. Nothing in the engine, packs or config uses it yet.
- Sessions that cross midnight. A `market.calendar` part whose close is before its open (`"18:00-02:00"`) now ends on the next local date, and its bars belong to the trading day it opens on. A holiday or half day replaces the parts that open on that date, so the previous day's tail still trades. `Calendar.sessions(d)` may return a close on `d + 1`. A close equal to its open is still a `ConfigError`, as are parts that overlap, within a day or into the next one. Exchanges that label an evening session with the next day's date will see it one day earlier. Calendars without such a part, and runs without a calendar, are unchanged.

### Fixed

- Bad input that printed a Python traceback is now a one-line error: very deeply nested or very long `--set` values and keys, very long keys or table headers in config and pack files, integers too large for Python to convert (in `--set` and in config, profile, pack, grid and instruments files), deeply nested grid and instruments files, and dates at the limits of the calendar. `run.start` and `run.end` must now be between 0002-01-01 and 9998-12-31, and `research.splits.validation_end` before 9999-01-01.
- Perp and mixed runs with the built-in `per_disposal` or `yearly_net` tax no longer crash when a close and an open share a step and the tax on the close leaves too little for the open. The open is rejected with `insufficient_margin_at_fill`. Tax plugins are not covered: such a run still stops with an error.
- A `yearly_net` run no longer fails with `tax_paid must be >= 0` because of float rounding after a year's tax is fully refunded.

## 0.4.0

Markets beyond 24/7 crypto: trading calendars, market packs and user profiles, with the config layers that tie them together. Everything is opt-in; runs without these settings give the same results and run hashes as 0.3.0.

### Added

- `run.base_currency` (optional). When it's set, every traded and signal instrument must quote in that currency, or the run stops with a config error naming the instrument. The BTC benchmark is left out if it quotes in another currency, and `bt gate` says why its BTC-relative check fails. Left unset, runs and run hashes are unchanged. Thanks to @mystic-06 (#9).
- Trading calendars. An optional `[market.calendar]` section gives a timezone, weekly sessions, holidays and half days. With it, a bar that does not open inside a session is a `DataError` naming the symbol and timestamp, and daily sampling for Sharpe and correlation uses trading days in the calendar's timezone. Without it nothing changes: runs are 24/7 on UTC days, and run hashes are the same as before. New `bt.core.calendar` with `Calendar`, `AlwaysOpen` and `SessionCalendar`.
- Config layers with provenance. `load_config_layers` merges an optional market pack, an optional user profile, the config file and `--set`, later winning (tables merge, lists and scalars replace), and says which layer set each saved key. `bt run` writes this to `sources.json` in the run folder; `read_run` returns it as `RunData.sources`, or `None` for older runs. `load_config` and run hashes are unchanged.
- Market packs. `market.pack = "<name or folder>"` loads a pack (`pack.toml`, optional `calendar.toml`, `SOURCES.md`) as the pack layer of the config. The run saves `market.pack_id` (name, version, content hash) in its config, so it is part of the run hash, and copies the pack files to `pack/` in the run folder. `bt packs list`, `show` and `check` inspect packs; installed packs are found through the `backshots.packs` entry-point group. Without a pack, nothing changes and run hashes are the same. See `docs/packs.md`.
- Annualisation from the calendar. With `[market.calendar]`, Sharpe, volatility, Sortino and the gate's deflated Sharpe use the calendar's trading days a year, and CAGR and `years` use the time between the first and last timestamps. `deflated_sharpe` takes a float `periods_per_year`. Without a calendar, metrics and run hashes are unchanged.
- User profiles. `market.profile = "<path>"` loads a TOML file of personal settings (`run.initial_equity`, `run.report_currency`, `run.report_fx`, `costs`, `engine`) as the profile layer, between the pack and the config. Other keys are a `ConfigError`. The values are saved with the run and hashed; the path is not. Without it nothing changes.
- Charge schedules. A pack's `charges.toml` (`[[charges]]` rows with dates, sides, rates or fixed amounts, `min`/`max`, charges on other charges) loads into `Pack.charges`. The new `bt.costs.charges` has `parse_charge_rows`, `ChargeSchedule` and `ChargeModel`, which turn fills into charge lines per fill, per order and per trading day, including an end-of-day intraday adjustment. `bt packs check` reports overlapping rows and bad `of` names, and `bt packs show --on DATE` lists the rows in force. `ChargeLedger` prices each fill's charge lines at the fill (the totals match `ChargeModel`'s, except per-key amounts under 1e-9, which are left unposted until a later fill makes them larger), and `ChargeSchedule.reserve` estimates a fresh order's charges for sizing. Nothing in the engine uses them yet; run hashes are unchanged.

## 0.3.0

Core is now country-neutral: the two tax models of 0.2 became two general models with the same maths, and the tax year is a setting. This is a deliberate breaking change. Tax results are numerically identical when you use the settings shown below.

### Breaking

- Renames. The old names are refused with a `ConfigError` that names the replacement; nothing is mapped silently.

  | Old | New |
  | --- | --- |
  | `costs.tax.model = "india_vda"` | `"per_disposal"`: each disposal's gain is taxed on its own, losses are ignored, optional withholding on sales |
  | `costs.tax.model = "india_spec_business"` | `"yearly_net"`: spot exactly as `per_disposal`; perp P&L netted per tax year with carry-forward |
  | `IndiaVDA`, `IndiaSpecBusiness`, `IndiaVdaConfig`, `IndiaSpecBusinessConfig` | `PerDisposalTax`, `YearlyNetTax`, `PerDisposalTaxConfig`, `YearlyNetTaxConfig` |
  | key `cess` | `surcharge` (tax = gain x rate x (1 + surcharge)) |
  | keys `tds_rate`, `perp_tds_rate` | `withholding_rate`, `perp_withholding_rate` |
  | key `perp_taxed_as_vda` | removed (it could only be true) |
  | `TaxEvent` kinds `tds_withheld`, `tds_released` | `withheld`, `withholding_released` |
  | `TaxEvent.fy` | `TaxEvent.tax_year` |
  | `EquitySnapshot.tds_held`, equity column `tds_held` | `withheld_held` (`EquitySnapshot(..., withheld_held=...)`) |
  | `Portfolio.tds_held`, `MixedPortfolio.tds_held` | `.withheld_held` |
  | `PerDisposalTax.tds_held()`, `YearlyNetTax.tds_held()` (were on the two old classes) | `.withheld_held()` |
  | metrics `tds_held_end_usdt`, `tds_held_end_report` | `withheld_held_end_usdt`, `withheld_held_end_report` |
  | metrics `tds_withheld_period_<y>_usdt`, `tds_released_period_<y>_usdt` | `withheld_period_<y>_usdt`, `withheld_released_period_<y>_usdt` |
  | trade-log message `tds_shortfall` | `withholding_shortfall` |
  | `bt.core.tax.IST`, `fiscal_year`, `fiscal_year_end` | `bt.core.tax.TaxYear` (`year_of`, `end_of`) |

- Run folders written by 0.2 still read: the reader renames the `tds_held` equity column and the `tds_*` metric keys, and translates an archived 0.2 tax table (with its 0.2 defaults, including the 1 April Asia/Kolkata tax year) to the new keys. Only new configs are refused with the rename hint.
- `rate` has no default any more, and neither has `yearly_net`'s `carry_forward_years`; a default would silently change results. `surcharge`, `withholding_rate` and `perp_withholding_rate` default to 0.
- New keys `tax_year_start = "MM-DD"` (default `"01-01"`) and `tax_year_tz` (an IANA name, default `"UTC"`) on both models. An invalid date or zone is a config error. A tax year is named by the calendar year in which it starts, in that zone; reports label it `2024` when it starts on 1 January and `2024-25` otherwise.
- Plugins: a tax model may expose an optional `tax_year: TaxYear` attribute. Events without a `tax_year` are labelled with it, or with their calendar year in UTC when there is none (they used to form a separate "none" row). A plugin emitting the old event kinds gets a `ConfigError` naming the new ones.
- Run hashes: configs with `tax.model = "none"` keep the same run hash. Their `equity.parquet` and `metrics.json` change only by the renamed column and metric names; every value is identical.
- Reports no longer carry country-specific text (the TDS note and the fiscal-year wording); the tax block says "tax year" and "withheld".

### Migration

Settings that reproduce the old defaults exactly, with the same numbers to the last digit:

```toml
# was: model = "india_vda"  (all defaults)
[costs.tax]
model = "per_disposal"
rate = 0.30
surcharge = 0.04
withholding_rate = 0.01
tax_year_start = "04-01"
tax_year_tz = "Asia/Kolkata"

# was: model = "india_spec_business"  (all defaults)
[costs.tax]
model = "yearly_net"
rate = 0.30
surcharge = 0.04
withholding_rate = 0.01
carry_forward_years = 4
tax_year_start = "04-01"
tax_year_tz = "Asia/Kolkata"
```

`perp_taxed_as_vda = true` can simply be deleted. The 0.2 behaviour of `perp_tds_rate = x` is `perp_withholding_rate = x`.

### Added

- Continuous integration: every pull request and every push to `main` runs `scripts/check.sh` on Python 3.12 and 3.13.
- Contributor docs: `CONTRIBUTING.md`, `ROADMAP.md`, `SECURITY.md`, `docs/architecture.md`, `docs/multi-market.md`, and issue and pull request templates.

### Fixed

- Tests that compared metric results with NaN fields failed on Python 3.13, whose dataclass equality compares fields directly. The engine was unaffected.

## 0.2.1

Faster, leaner runs. Results are byte-identical to 0.2.0, and run hashes are unchanged.

### Changed

- Lower memory on large intraday runs. The feed built every `Bar` and `Step` of the window up front (about 9 million bar objects for 260 perps on 1h bars, 2020-02 to 2023-12); it now keeps only the columnar price arrays and builds each step as the engine reaches it. `scripts/bench_memory.py` (synthetic catalog, daily rebalance of 20 positions): peak RSS 3.52 GB to 1.18 GB, runtime 117 s to 94 s. With `costs.tax.model=india_vda` (two passes) it peaks at 1.10 GB. Run files are byte-identical, and a failing bar still fails when the feed is built. A finished run no longer keeps its feeds alive.
- Less CPU per run. The feed builds each `Bar` and `Step` without re-validating rows it already checked in bulk when it was built (the public `Bar(...)` and `Step(...)` constructors still validate everything), error messages are only built when a check fails, `ensure_utc` and the margin maths have fast paths for plain values, funding-gap and coverage counts run on arrays, flat positions share one view, and a step with no open orders skips the broker's start-of-step snapshot. `scripts/bench_memory.py` (260 perps, 1h): 92.0 s to 35.7 s (61% less), peak RSS 1.06 GB to 0.89 GB, measured back-to-back on the same machine. Run files are byte-identical.

## 0.2.0

This release adds intraday bars, tax on perps, mixed books and a few smaller additions.

### Added

- Perp tax. `india_vda` now works on perps: every close is a disposal taxed on its own gain, funding received is taxed when it's credited, and a liquidation is a loss with no offset. `perp_tds_rate` (default 0) sets withholding on perp closes. `india_spec_business` is there for sensitivity runs only. Plugin tax models work on perp runs too. `sweep`, `walkforward`, `stress` and `gate` accept perp runs with tax on.
- Intraday timeframes: `1h`, `30m`, `15m`, `5m` and `1m`. `bt data fetch --timeframes` downloads them in parallel (`--concurrency`), and the stress run adds a `delay_1h` scenario on short bars.
- Faster runs and parallel research jobs (`--workers`, default `auto`). Run files are byte-identical to before.
- Symbols that list late or delist early. Before its first bar a coin has no history and `has_bar_now` is false. After its last bar, orders on it are rejected with `symbol_delisted`, and `engine.delisted_mark` (`"zero"` by default, or `"last"`) decides what a held position is worth. The report lists every delisting while held.
- `engine.same_step_proceeds`: lets market sells sent in the same step help pay for buys. It is off by default.
- `universe.signals`: a spot run can read a perp's bars and funding through `ctx`, without trading it.
- Open interest from Binance's metrics archive (`bt data fetch --markets perp --open-interest`) and `ctx.open_interest(sym, n)`.
- `PositionView.opened_at`: when the current position was opened.
- Mixed spot and perp books in one run (`universe.spot` and `universe.perp`, `engine.perp_wallet`), with explicit `Transfer`s between the books and no tax offset across them.
- With `close_at_end = false` the report shows a liquidation-value after-tax equity: the after-tax equity minus the tax that would be due if every open position were closed at the last close.

### Fixed

- Checking stored data read every timeframe other than `1d` as `4h`. It now reads the timeframe from the file's path and reports an unknown one as an error.

### Changed numbers

Runs of the same config can give different numbers than 0.1.0 in these places:

- Sharpe, volatility, Sortino, the deflated Sharpe and the BTC correlation now use daily returns for every timeframe, so 4h and intraday runs compare directly with daily ones. 1d results are unchanged. Total return, CAGR, drawdown and Calmar still use every bar.
- Every config with `costs.tax.model = "india_vda"` gets a new run hash, because `perp_tds_rate` is always saved with it. Other configs keep their old hash unless they set a new key (`delisted_mark`, `same_step_proceeds`, `perp_wallet`, `universe.signals`, `universe.spot` or `universe.perp`). Those keys are left out of the saved config when they are at their defaults.
- The gate's after-tax values use the liquidation value when `close_at_end = false`.
- `engine.same_step_proceeds` defaults to false, so nothing changes unless you turn it on. Turning it on changes the run hash.
