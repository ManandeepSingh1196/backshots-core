# Market packs

A pack holds the settings that are true for everyone trading one market. A run config names it with `market.pack`, and its values become the "pack" layer: above the engine defaults, below your config file and `--set`.

## Format

A folder:

```
pack.toml       required
calendar.toml   optional: the keys of [market.calendar] (tz, sessions, weekdays, holidays, half_days)
charges.toml    optional: dated charge rows, `[[charges]]` (see below)
SOURCES.md      required by `bt packs check`: where the values come from
```

`pack.toml`:

```toml
[pack]
name = "example"
version = "1.2.0"              # semver
base_currency = "USD"          # optional; becomes run.base_currency
markets = ["XNYS"]
last_reviewed = 2025-01-31     # a TOML date
maintainers = ["someone"]
```

`name` may only use letters, digits, `_`, `.` and `-`. An unknown key in `[pack]` is a config error. A pack can't set `market.pack`.

Other `*.toml` files (`tax.toml`, `contracts.toml`) are allowed, copied and hashed with the pack, but nothing reads them yet.

## Finding a pack

- A ref with `/` or `\`, or starting with `.` or `~`, is a folder (relative to the current directory).
- Anything else is the name of an installed pack: an entry point in the group `backshots.packs` whose value is an importable package. The pack folder is that package's directory.

## In a run

`market.pack` can be in the config file or given with `--set`; it works for every command. Loading replaces it with `market.pack_id` (`name version sha256:...`), which is saved in the run's `config.toml` and hashed. Change one byte of a pack file and the run hash changes. `bt run` also copies the pack's files to `pack/` in the run folder. A saved `config.toml` has `pack_id` but no `pack`, so it loads without the pack and gives the same hash. `sources.json` says `pack` for the values the pack set.

## charges.toml

Only `[[charges]]` tables are allowed. The rows are loaded into `Pack.charges`; `bt packs check` reports rows of one name that overlap and wrong `of` names, and a charges config using such a pack fails to load. A config selects them with `costs.fees = "charges"` and can replace them by name (see [configuration.md](configuration.md#charges)). `bt run` supports it for spot; the research commands don't yet. Every row needs `name`, `applies_to`, `side`, `on`, `effective_from` and, in a pack, `source`.

```toml
[[charges]]
name = "brokerage"
applies_to = ["spot"]          # instrument kinds ("spot", "perp") or ["*"]
side = "both"                  # buy, sell or both
on = "notional"                # notional, per_order, per_security_sold_per_day or charges
rate = 0.0003                  # a fraction, 0 <= rate < 1; or amount = 20.0 (base currency)
max = 20.0                     # optional, per order, notional rows only (min likewise)
effective_from = 2025-04-01    # a TOML date; effective_to is optional and inclusive
source = "https://example.org/notice"

[[charges]]
name = "sales_tax"
applies_to = ["*"]
side = "both"
on = "charges"                 # a rate on other charges' lines...
of = ["brokerage"]             # ...named here (rows that are not themselves `charges` rows)
rate = 0.18
effective_from = 2017-07-01
source = "https://example.org/tax"
```

- `notional` and `charges` rows take a `rate`; `per_order` and `per_security_sold_per_day` rows take an `amount`. `premium` and `exercise_value` need options and are refused.
- `intraday = true` or `false` (default: any) is only for `notional` rows. A fill is charged at the `false` and any rows when it happens, because whether the position closes the same day isn't known yet. At the end of the trading day, per symbol, `q` is the smaller of the quantity bought and sold. Each order on a side is treated as `q / (that side's quantity)` intraday: its adjustment is that share times (the order recharged as if all intraday, at the any and `true` rows, minus what it was charged). These are posted as one `intraday` line per charge name, symbol and side. The line is negative only when the intraday charge really is lower, and a name's total for the day is never negative.
- `min` and `max` clamp per order, per charge name, per fill day: each day an order fills is clamped on its own, with that day's row, and the adjustment is posted at the end of that day (`ChargeModel.on_day_end`, as a `day` line carrying the order id), so an order still open is clamped too. An order that fills on two days can pay two minimums or two caps. The intraday recharge is clamped by its own row's `min` and `max`, on the same order-day, so a name's total is never negative. Charges of one name from rows with different origins are posted as separate intraday lines.
- The two points above describe `ChargeModel`'s totals for a day. A run doesn't wait for the day to end: each fill posts the change it makes to those totals, so its `day` and `intraday` lines are increments, with buys and sells netted and of either sign (see [configuration.md](configuration.md#charges)). Their sum is the day's total.
- A rate change is a new row with a new `effective_from`; the fill's trading day picks the row. Rows with the same `name` must not overlap in kinds, sides, `intraday` and dates.
- Amounts are costs in the pack's base currency and are not rounded. Charge lines are computed by `bt.costs.charges.ChargeModel` (per fill, per order for fixed per-order amounts, per trading day for the clamp, per-security amounts and the intraday true-up), and a charges run prices and pays each of them at the fill that makes it due.

## Commands

- `bt packs list`: installed packs, with version and folder.
- `bt packs show <ref> [--on DATE]`: metadata, files, the config values the pack sets and its charge rows. With `--on`, only the rows in force on that date.
- `bt packs check [<ref>...]`: required keys and types, semver, `last_reviewed`, that the calendar builds, that `charges.toml` is valid (no overlapping rows, `of` names real rows) and that `SOURCES.md` exists. No refs checks every installed pack. Exit 1 if any problem.

A table-valued `--set`, such as `--set 'market={pack="./mine"}'`, replaces the whole `[market]` table, so it drops what an earlier layer put there, including the pack's calendar. Set single keys (`--set market.pack=./mine`) instead.
