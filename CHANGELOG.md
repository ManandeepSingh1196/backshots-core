# Changelog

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
