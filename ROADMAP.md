# Roadmap

backshots backtests crypto today: spot and USDT perps, bars from 1m to 1d. The plan is to make it work for other markets as well: stocks, dated futures, options and commodities, on any exchange, in any currency. Crypto stays exactly as it is.

The engine itself stays country-neutral. It learns how to apply a trading calendar, a fee schedule or a set of tax rules, but the rules of a particular exchange or country live in plugins outside this repo. [docs/multi-market.md](docs/multi-market.md) has the design. Read it before picking something up.

Each item below will become an issue. Comment on the issue to claim it before you start. Items marked **Done** are merged and ones marked **In progress** are taken. See [CONTRIBUTING.md](CONTRIBUTING.md) for the rest.

## Phase 0: foundations

Everything later builds on this, so it comes first. None of it may change the results or run hashes of an existing crypto config.

| # | Item | Needs |
| --- | --- | --- |
| 0.1 | **Done** (#9). Base currency: an optional `run.base_currency`. When it's set, every instrument's quote currency must match it. When it isn't, the run behaves exactly as today, including configs whose instruments quote in something other than USDT | — |
| 0.2 | **Done.** Trading calendars: timezone, sessions, holidays, half days. Bars only exist inside sessions, and daily sampling uses trading days | — |
| 0.3 | **Done** in Unreleased. Annualisation from the calendar: periods per year from trading days and session length for each timeframe, and CAGR from the first and last timestamps | 0.2 |
| 0.4 | **Done** in 0.3.0 (`tax_year_start`, `tax_year_tz`). A generic tax year: start date and timezone come from the tax rules instead of being fixed in code | — |
| 0.5 | **Done.** Config layers with provenance: engine defaults, then a market pack, then a user profile, then the run config, then `--set`. The saved config records which layer set each value | — |
| 0.6 | **Done.** Market packs: loading a pack from an installed package or a local folder, plus `bt packs list / show / check` | 0.5 |
| 0.7 | **Done.** User profiles: loading and validating the personal settings file | 0.5 |
| 0.8 | **Done** (spot; research commands don't run it yet). Charge lines: a cost model built from dated charge rows (per fill, per order, per day, and charges on other charges), next to the existing fee model | 0.6 |
| 0.9 | In progress. A rules-based tax model: tax buckets, netting, offsets between buckets, carry-forward and exemptions, as a new model next to the existing ones | 0.4, 0.6 |
| 0.10 | Report sections for the above: each charge line, tax per bucket per year, and the settings that changed results | 0.8, 0.9 |

0.1, 0.2, 0.4 and 0.5 don't depend on each other and can be done at the same time.

## Phase 1: stocks

| # | Item | Needs |
| --- | --- | --- |
| 1.1 | An `equity` instrument kind (cash, no leverage unless margin funding is configured) | Phase 0 |
| 1.2 | Lot sizes: order quantities round toward zero to whole lots, and strategies can read the lot size | 1.1 |
| 1.3 | Corporate actions: splits, bonus issues, dividends, symbol changes, delistings. How each one changes tax lots comes from the tax rules | 1.1 |
| 1.4 | Adjusted price history for signals, while fills stay on the real traded prices | 1.3 |
| 1.5 | Price limits: a bar flagged as locked doesn't fill orders on the locked side | 1.1 |
| 1.6 | A data adapter interface, and `bt data fetch <adapter>` | Phase 0 |

1.2, 1.3, 1.5 and 1.6 can run in parallel once 1.1 is in.

## Phase 2: futures, then options

| # | Item | Needs |
| --- | --- | --- |
| 2.1 | A `future` kind: expiry, contract multiplier, dated contract specs | Phase 0, 1.2 |
| 2.2 | Contract chains through `ctx` ("front month", "chain for expiry X"), showing only contracts listed by the current bar | 2.1 |
| 2.3 | Daily settlement: variation margin moves cash each day at the exchange's settlement price | 2.1 |
| 2.4 | A margin model interface (initial and maintenance for the whole book), with margin calls that liquidate or stop the run | 2.1 |
| 2.5 | Expiry: cash settlement at the final settlement price | 2.3 |
| 2.6 | An `option` kind: calls and puts, premium, automatic exercise of in-the-money options at expiry | 2.5 |
| 2.7 | Physical settlement | 2.5 |

Once 2.1 is in, 2.2, 2.3 and 2.4 can run in parallel. Options (2.6) and commodities (phase 3) can also run in parallel once 2.5 is in.

## Phase 3: commodities

| # | Item | Needs |
| --- | --- | --- |
| 3.1 | **Done** in Unreleased. Sessions that cross midnight or have an evening part, in calendars and daily sampling | 0.2 |
| 3.2 | Commodity contract specs: units, delivery months, tick values | 2.1 |

## Not planned

These are out of scope for now: paper or live trading outside crypto, holding instruments in more than one currency in the same run, and tick or order-book simulation.
