# Bringing data

This covers where backshots keeps data, the two ways to get data in, and what gets rejected.

## Where data lives

Everything goes in one data folder, `data/` by default. You can use a different one with `--data-dir` on any command.

```
data/
  manifest.json                         what's stored, where it came from, checksums
  instruments.json                      fees, lot sizes and leverage limits per symbol
  <source>/spot/klines/<tf>/<SYMBOL>.parquet
  <source>/perp/klines/<tf>/<SYMBOL>.parquet
  <source>/perp/funding/<SYMBOL>.parquet
```

A source is just a name for where the data came from. `bt data fetch` stores under `binance`. Imported data goes under whatever you pass to `--source`. That way bars from different providers never get mixed up. If you have more than one source, set `data.source` in the run config to pick one.

## Fetching from Binance

```sh
uv run bt data fetch                                    # default symbols, spot + perp, 1d + 4h, from 2019
uv run bt data fetch --symbols BTCUSDT,ETHUSDT --markets spot --timeframes 1d --start 2021-01-01
uv run bt data fetch --symbols BTCUSDT --markets spot --timeframes 1h,15m,1m --concurrency 8
uv run bt data instruments                              # fees, lot sizes, leverage limits
```

The timeframes are `1d`, `4h`, `1h`, `30m`, `15m`, `5m` and `1m`. The default stays `1d,4h`. Finer timeframes mean many more files and rows (a year of `1m` is about 525,000 bars per symbol), so the monthly archives are downloaded in parallel. `--concurrency N` sets how many at once (default 8, and 1 downloads one at a time). The stored result is the same either way.

Most of the history comes from Binance's public archives. The last few days come from ccxt, since the archives lag a bit. No API key is needed. Perp funding rates are fetched too, unless you pass `--no-funding`.

### Open interest

```sh
uv run bt data fetch --symbols BTCUSDT --markets perp --timeframes 1h --open-interest
```

`--open-interest` also downloads Binance's daily `metrics` archives for each perp symbol (needs `--markets perp`). Binance publishes no monthly file for these, so it is one small zip per day, downloaded with the same `--concurrency` as the candles. They are stored at `<source>/perp/metrics/<SYMBOL>.parquet` with columns `ts` (the sample time, UTC, normally every 5 minutes), `open_interest` and `open_interest_value`. Validation checks the schema, strictly increasing times and finite values that are not negative. Gaps are reported and never filled; a file with errors is not stored. A strategy reads it with `ctx.open_interest(sym, n)`; a run that never calls that needs no metrics file.

You can only fetch what's listed today. Coins that were delisted earlier can't be downloaded, so a universe built this way has survivorship bias. The report points this out.

## Importing your own files

```sh
uv run bt data import prices.csv --symbol ABCUSDT --market spot --timeframe 1d --source mydata
```

CSV (with a header) and Parquet both work. These are the columns it expects:

| column | meaning |
| --- | --- |
| `ts` | when the bar **opened** |
| `open`, `high`, `low`, `close` | prices in the quote currency |
| `volume` | volume in the base currency |
| `quote_volume` | optional; worked out from volume and price if it's missing, and noted in the manifest |
| `trades` | optional |

If your columns have different names, map them:

```sh
--columns ts=time_ms,open=o,high=h,low=l,close=c,volume=v
```

### Timestamps

Timestamps are where most imports go wrong, so the rules are strict.

- `ts` is when the bar opened, not when it closed. The daily bar for 1 March has `ts` = 1 March 00:00 UTC.
- Numeric timestamps need `--ts-unit s`, `ms` or `us`. If the unit is wrong, the dates end up outside 2009 to next year, and the import is refused instead of quietly landing in 1970.
- ISO strings with an offset, like `2024-03-01T00:00:00Z` or `+05:30`, get converted to UTC.
- Timestamps without an offset are refused unless you give the timezone with `--tz Europe/Berlin`. Times that don't exist, or happen twice, around a daylight-saving change are refused as well.
- Every bar has to line up with the timeframe: `--timeframe` takes `1d`, `4h`, `1h`, `30m`, `15m`, `5m` or `1m`, and each bar's `ts` must be a whole multiple of that step counted from midnight UTC (for 15m: `:00`, `:15`, `:30`, `:45`).

### Funding rates for perps

```sh
uv run bt data import-funding funding.csv --symbol ABCUSDT --source mydata \
  --columns ts=time,rate=funding_rate --ts-unit ms
```

The columns are `ts` (when the funding happened) and `rate`, plus an optional `mark_price`.

## Instruments

A run also needs each symbol's trading rules. `bt data instruments` gets them for Binance. For anything else, write a TOML file:

```toml
[defaults]                    # optional, applies to every entry below
taker_fee = 0.0007

[[instrument]]
venue_symbol = "ABCUSDT"
kind = "spot"
maker_fee = 0.0005            # any field can be set per entry

[[instrument]]
venue_symbol = "ABCUSDT"
kind = "perp"
max_leverage = 10             # required for perps
maint_margin_rate = 0.01      # required for perps
```

```sh
uv run bt data instruments-import my-instruments.toml           # merge with what's there
uv run bt data instruments-import my-instruments.toml --replace # or replace it entirely
```

The fields are `min_qty`, `qty_step`, `min_notional`, `price_tick`, `maker_fee`, `taker_fee`, `max_leverage` and `maint_margin_rate`, plus `quote` (defaults to `USDT`) and `base` (defaults to the symbol minus the quote).

A value set on an entry beats `[defaults]`, and `[defaults]` beats the built-in values:

- Spot: 0.1% fees, a lot step of 1e-8, and no minimums.
- Perps: 0.02% maker, 0.05% taker, and a lot step of 0.001. Leverage and maintenance margin have no defaults, on purpose, so you have to set them for every perp.

Inside the engine, perp symbols get a `-PERP` suffix. `ABCUSDT` becomes `ABCUSDT-PERP` in a perp run's universe.

## What gets rejected

Data is checked before it's stored, and again whenever you run `bt data check`. Nothing is ever patched. A file either goes in exactly as it is, or not at all.

These are errors, and the import is refused:

- missing columns, or empty values (`trades` is allowed to be empty)
- timestamps that are out of order, duplicated, or off the bar grid
- prices that are zero, negative, NaN or infinite
- a high below the open or close, a low above them, or a high below the low
- negative volume

Gaps are reported but not filled. Missing bars get listed, and the data is still stored. During a run, a symbol with a gap just has no bar for that step, and `has_bar_now` from the strategy helpers tells you so.

Some bars are flagged but kept. These look suspicious but could be real:

- zero volume
- a high more than double the low
- a close-to-close move of more than 50%

Here's what a file with one bad row looks like:

```
$ uv run bt data import bad.csv --symbol BADUSDT --market spot --timeframe 1d --source mine
spot/klines/1d/BADUSDT  rows=3  first=2024-01-01 00:00  last=2024-01-04 00:00  gaps=1  flags=0  FAILED
spot/klines/1d/BADUSDT
  error: high below open/close: 1 rows, first 2024-01-01T00:00:00+00:00
  gap: after 2024-01-02 00:00 -> before 2024-01-04 00:00, missing 1
```

The exit code tells you what happened, so it works in scripts:

| code | meaning |
| --- | --- |
| 0 | the data was stored |
| 1 | a data or validation error |
| 2 | bad arguments |

## Checking what you have

```sh
uv run bt data check                  # re-validate everything
uv run bt data check --source mydata
```

The manifest keeps a SHA-256 of every imported file, and each run's `meta.json` records a checksum of the data it read. If the data under a result ever changes, you'll be able to tell.
