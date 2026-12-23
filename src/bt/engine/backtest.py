"""run_backtest: RunConfig -> components -> engine -> run directory."""

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import polars as pl

from bt.analytics.benchmark import (
    BENCHMARK_SYMBOL,
    benchmark_metrics,
    buy_hold_curve,
)
from bt.analytics.metrics import (
    RampFractions,
    _charge_metrics,  # pyright: ignore[reportPrivateUsage]
    compute_metrics,
    tax_by_fiscal_year,
)
from bt.analytics.report import delist_note, render_report, transfer_note
from bt.core.calendar import Calendar, bar_day
from bt.core.errors import ConfigError, DataError, EngineError, InvariantError
from bt.core.events import EventLog
from bt.core.tax import LotBook, TaxModel
from bt.core.types import Instrument, InstrumentKind, Side
from bt.costs.charges import ChargeLedger, ChargeModel, ChargeSchedule
from bt.costs.tax import (
    NoTax,
    PerDisposalTax,
    YearlyNetTax,
    _check_perp_plugin,  # pyright: ignore[reportPrivateUsage]
    _declared_tax_year,  # pyright: ignore[reportPrivateUsage]
    load_tax_plugin,
)
from bt.data.catalog import Catalog, resolve_source
from bt.data.feed import DataFeed, ParquetFeed
from bt.data.validate import TIMEFRAME_DELTA, Timeframe
from bt.engine.delay import DelayedStrategy
from bt.engine.loop import (
    EngineConfig,
    EngineResult,
    _run_engine,  # pyright: ignore[reportPrivateUsage]
    run_engine,
)
from bt.execution.broker_sim import BrokerSim
from bt.execution.fees import VenueFees
from bt.execution.rules import FeeBound
from bt.execution.slippage import FixedBps, SlippageModel
from bt.portfolio.lots import FifoLotBook
from bt.portfolio.mixed import MixedPortfolio
from bt.portfolio.portfolio import Portfolio
from bt.research.splits import Splits, check_window
from bt.runs.config import (
    Layer,
    RunConfig,
    RunSection,
    _charge_origin,  # pyright: ignore[reportPrivateUsage]
    _charge_schedule,  # pyright: ignore[reportPrivateUsage]
    _project_sources,  # pyright: ignore[reportPrivateUsage]
    calendar_of,
    resolve_config,
    universe_symbols,
)
from bt.runs.fingerprint import (
    DataFingerprint,
    canonical_json,
    data_fingerprint,
    funding_gaps,
    window_coverage,
)
from bt.runs.frames import (
    charges_frame,
    equity_frame,
    messages_frame,
    orders_frame,
    trades_frame,
)
from bt.runs.meta import (
    RunMeta,
    git_info,
    package_versions,
    strategy_file_entries,
    tax_plugin_file,
)
from bt.runs.packs import Pack
from bt.runs.writer import RunArtifacts, next_run_id, run_hash, write_run
from bt.strategy.base import Strategy
from bt.strategy.registry import (
    EXAMPLES_PACKAGE,
    build_params,
    get_strategy,
    loaded_strategy_files,
)


@dataclass(frozen=True, slots=True)
class RunResult:
    """Outcome of one run. Invariants: metrics is a plain dict (picklable);
    run_dir is complete."""

    run_dir: Path
    metrics: Mapping[str, float]
    liquidated: bool


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _check_quote_currency(instruments: Sequence[Instrument], base_currency: str | None) -> None:
    if base_currency is not None:
        for inst in instruments:
            if inst.quote != base_currency:
                raise ConfigError(
                    f"run.base_currency {base_currency!r} does not match "
                    f"{inst.symbol} quote currency {inst.quote!r}"
                )


def _select_instruments(catalog: Catalog, cfg: RunConfig) -> tuple[Instrument, ...]:
    """The instruments of `universe_symbols(cfg)`, sorted by instrument symbol."""
    all_insts, _ = catalog.read_instruments()
    wanted = universe_symbols(cfg)
    have = {(i.kind.value, i.venue_symbol): i for i in all_insts}
    mixed = len({m for m, _ in wanted}) > 1
    missing = sorted(
        f"{s} (perp)" if mixed and m == "perp" else s for m, s in wanted if (m, s) not in have
    )
    if missing:
        raise DataError(f"symbols not in the instrument snapshot: {missing}")
    instruments = tuple(sorted((have[key] for key in wanted), key=lambda i: i.symbol))
    _check_quote_currency(instruments, cfg.run.base_currency)
    return instruments


def _has_perp(cfg: RunConfig) -> bool:
    return any(m == "perp" for m, _ in universe_symbols(cfg))


def _is_mixed(cfg: RunConfig) -> bool:
    return len({m for m, _ in universe_symbols(cfg)}) > 1


def _select_signals(catalog: Catalog, cfg: RunConfig) -> tuple[Instrument, ...]:
    """The perp instruments named by universe.signals; DataError names any not in the snapshot."""
    if not cfg.universe.signals:
        return ()
    all_insts, _ = catalog.read_instruments()
    perps = {i.symbol: i for i in all_insts if i.kind.value == "perp"}
    missing = sorted(set(cfg.universe.signals) - set(perps))
    if missing:
        raise DataError(f"signal symbols not in the instrument snapshot as perps: {missing}")
    instruments = tuple(sorted((perps[s] for s in cfg.universe.signals), key=lambda i: i.symbol))
    _check_quote_currency(instruments, cfg.run.base_currency)
    return instruments


def _open_interest_notes(feed: ParquetFeed) -> tuple[str, ...]:
    """One report line per symbol whose open interest the strategy read without metrics data."""
    return tuple(
        f"open interest: no metrics data for {sym}, read as NaN"
        for sym in feed.missing_open_interest()
    )


def _benchmark_instrument(catalog: Catalog, run: RunSection) -> Instrument | None:
    """BTCUSDT spot if its quote is compatible and its klines file exists."""
    all_insts, _ = catalog.read_instruments()
    for i in all_insts:
        usable = i.kind.value == "spot" and i.venue_symbol == BENCHMARK_SYMBOL
        compatible = run.base_currency is None or i.quote == run.base_currency
        if (
            usable
            and compatible
            and catalog.klines_path("spot", run.timeframe, BENCHMARK_SYMBOL).is_file()
        ):
            return i
    return None


def _derived_volume_note(catalog: Catalog, fp: DataFingerprint) -> tuple[str, ...]:
    """One report line naming the symbols whose quote volume was derived at import, if any.

    Read from the manifest `notes` of the files the fingerprint covers."""
    manifest = catalog.manifest()
    symbols = sorted(
        {
            f.path.rsplit("/", 1)[-1].removesuffix(".parquet")
            for f in fp.files
            if f.path in manifest and manifest[f.path].notes.get("quote_volume") == "derived"
        }
    )
    if not symbols:
        return ()
    return (f"quote volume derived (not exchange-reported) for: {', '.join(symbols)}",)


def _check_perp_margin(insts: Sequence[Instrument], leverage: float) -> None:
    """ConfigError when perp_leverage does not fit an instrument."""
    for i in insts:
        if leverage > i.max_leverage:
            raise ConfigError(
                f"{i.symbol}: perp_leverage {leverage:g} exceeds max_leverage "
                f"{i.max_leverage:g}; run `bt data instruments` to refresh the snapshot, "
                "or lower engine.perp_leverage"
            )
        if i.maint_margin_rate <= 0.0:
            raise ConfigError(
                f"{i.symbol}: maint_margin_rate {i.maint_margin_rate:g} is not positive "
                "(stale snapshot); run `bt data instruments` to refresh it"
            )
        if leverage * i.maint_margin_rate >= 1.0:
            raise ConfigError(
                f"{i.symbol}: perp_leverage {leverage:g} x maint_margin_rate "
                f"{i.maint_margin_rate:g} is >= 1; run `bt data instruments` to refresh "
                "the snapshot, or lower engine.perp_leverage"
            )


@dataclass(frozen=True, slots=True)
class _TaxParts:
    """One engine pass's tax model and lot book; the broker and the engine must share them."""

    model: TaxModel
    lots: LotBook


def _tax_model(cfg: RunConfig) -> TaxModel:
    """A fresh tax model for one engine pass (it is stateful, so never reused across passes)."""
    tax = cfg.costs.tax
    if tax.model == "none":
        return NoTax()
    if tax.model == "plugin":
        model = load_tax_plugin(tax.target, tax.params)
        if _has_perp(cfg):
            _check_perp_plugin(model)
        return model
    year = tax.tax_year()
    if tax.model == "yearly_net":
        return YearlyNetTax(
            tax.rate,
            tax.surcharge,
            tax.withholding_rate,
            carry_forward_years=tax.carry_forward_years,
            tax_year=year,
        )
    return PerDisposalTax(
        tax.rate,
        tax.surcharge,
        tax.withholding_rate,
        tax_year=year,
        fees_deductible=tax.fees_deductible,
        perp_withholding_rate=tax.perp_withholding_rate,
        funding_taxable=tax.funding_taxable,
    )


def _fresh_tax_parts(cfg: RunConfig) -> _TaxParts | None:
    """New model and lot book for a taxed pass; None for tax none (the engine runs untaxed)."""
    if cfg.costs.tax.model == "none":
        return None
    return _TaxParts(_tax_model(cfg), FifoLotBook())


def _check_same_tax(broker: _TaxParts | None, engine: _TaxParts | None) -> None:
    """EngineError unless the broker and the engine hold the very same model and lot book."""
    if broker is engine:
        return
    same = (
        broker is not None
        and engine is not None
        and broker.model is engine.model
        and broker.lots is engine.lots
    )
    if not same:
        raise EngineError("broker and engine must share one tax model and one lot book")


def _ramp_fractions(cfg: RunConfig) -> RampFractions:
    ramp = cfg.costs.ramp
    if ramp.model == "none":
        return RampFractions(0.0, 0.0)
    return RampFractions(ramp.on_bps / 10_000, ramp.off_bps / 10_000)


def _meta_files(cfg: RunConfig) -> tuple[tuple[str, str, str], ...]:
    """The run's strategy files plus the tax plugin's, as (module, path, sha256).

    Bundled examples are listed only when the run's own strategy is one of them, and then
    only its module; user files are all listed.
    """
    used = get_strategy(cfg.run.strategy, cfg.run.strategies).__module__
    files = tuple(
        f
        for f in loaded_strategy_files(cfg.run.strategies)
        if f[0] == used or not f[0].startswith(EXAMPLES_PACKAGE)
    )
    tax = cfg.costs.tax
    if tax.model == "plugin":
        entry = tax_plugin_file(tax.target)
        if entry is not None and entry not in files:
            files = (*files, entry)
    return files


def _book_metrics(result: EngineResult) -> dict[str, float]:
    """End-of-run balances of each book (USDT); empty unless the run is mixed."""
    b = result.books_end
    if b is None:
        return {}
    return {
        "spot_cash_end_usdt": b.spot_cash,
        "perp_wallet_end_usdt": b.perp_wallet,
        "perp_margin_end_usdt": b.perp_margin,
    }


def _fy_metrics(result: EngineResult, parts: _TaxParts | None = None) -> dict[str, float]:
    """Per-tax-period keys the report reads, in USDT.

    A plugin that declares a tax year starting after 1 January also gets `tax_year_split` = 1.
    (built-in models are read from the config), so the report can label its years 2024-25."""
    out: dict[str, float] = {}
    declared = None if parts is None else _declared_tax_year(parts.model)
    if declared is not None and not declared.starts_on_january_first:
        out["tax_year_split"] = 1.0
    for year, tax, withheld, released in tax_by_fiscal_year(result.taxes):
        label = "none" if year is None else str(year)  # None: events outside any period
        out[f"tax_period_{label}_usdt"] = float(tax)  # disposal + funding tax
        out[f"withheld_period_{label}_usdt"] = float(withheld)
        out[f"withheld_released_period_{label}_usdt"] = float(released)
    funding: dict[int | None, float] = {}
    for e in result.taxes:
        if e.kind == "funding":
            funding[e.tax_year] = funding.get(e.tax_year, 0.0) + e.tax
    for year, amount in funding.items():
        out[f"funding_tax_period_{'none' if year is None else year}_usdt"] = float(amount)
    return out


def _new_portfolio(
    cfg: RunConfig, insts: Sequence[Instrument], initial: float
) -> Portfolio | MixedPortfolio:
    """The run's account: a MixedPortfolio when the universe has both markets, else a Portfolio
    (perp margin leverage only when the universe is perp)."""
    lev = cfg.engine.perp_leverage
    if _is_mixed(cfg):
        wallet = cfg.engine.perp_wallet
        spot = [i for i in insts if i.kind == InstrumentKind.SPOT]
        perp = [i for i in insts if i.kind == InstrumentKind.PERP]
        return MixedPortfolio(initial - wallet, wallet, spot, perp, margin_leverage=lev)
    return Portfolio(initial, insts, margin_leverage=lev if _has_perp(cfg) else 1.0)


@dataclass(frozen=True, slots=True)
class _ChargeParts:
    """One engine pass's charge rows and ledger (the ledger is stateful: never reused)."""

    schedule: ChargeSchedule
    ledger: ChargeLedger


def _run_schedule(
    cfg: RunConfig, sources: Mapping[str, Layer] | None, pack: Pack | None
) -> ChargeSchedule | None:
    """The charge rows of a charges run (None for venue fees), with the pack's real rows.

    ConfigError for a traded perp, or when the pack given is not the one market.pack_id names."""
    if cfg.costs.fees != "charges":
        return None
    if _has_perp(cfg):
        raise ConfigError(
            'costs.fees = "charges" is spot only: perps can be signals, but cannot be traded'
        )
    given = None if pack is None else pack.pack_id
    if given != cfg.market.pack_id:
        raise ConfigError(
            f"market.pack_id is {cfg.market.pack_id!r} but the pack given is {given!r}; "
            "set market.pack to the pack the config was made with"
        )
    rows = () if pack is None else pack.charges
    return _charge_schedule(cfg, rows, _charge_origin(sources))


def _trading_day(calendar: Calendar, timeframe: Timeframe) -> Callable[[datetime], date]:
    """The trading day of the bar opening at a ts; InvariantError outside every session."""
    cache: dict[date, list[tuple[datetime, datetime]]] = {}

    def day(ts: datetime) -> date:
        d = bar_day(calendar, ts, timeframe, cache)
        if d is None:
            raise InvariantError(f"no trading day for {ts.isoformat()}: outside every session")
        return d

    return day


def _fee_bounds(
    schedule: ChargeSchedule, calendar: Calendar, timeframe: Timeframe
) -> Callable[[datetime], FeeBound]:
    """step ts -> the sizing bound for orders decided at that step.

    The order fills on the next bar: its day for 1d bars is the next trading day; intraday it is
    the day of the bar one timeframe on when that is in a session, else (not known) the larger of
    the step's day and the next trading day."""
    today = _trading_day(calendar, timeframe)
    cache: dict[date, list[tuple[datetime, datetime]]] = {}

    def at(ts: datetime) -> FeeBound:
        day = today(ts)
        if timeframe == "1d":
            days = (calendar.next_trading_day(day),)
        else:
            nxt = bar_day(calendar, ts + TIMEFRAME_DELTA[timeframe], timeframe, cache)
            days = (day, calendar.next_trading_day(day)) if nxt is None else (nxt,)

        def bound(inst: Instrument, side: Side, notional: float) -> float:
            if not math.isfinite(notional):  # an absurd order: validation rejects it for cash
                return 0.0
            return max(schedule.reserve(d, inst.kind, side, notional) for d in days)

        return bound

    return at


def _engine_pass(
    cfg: RunConfig,
    insts: Sequence[Instrument],
    strategy: Strategy,
    feed: DataFeed,
    ecfg: EngineConfig,
    initial: float,
    broker_tax: _TaxParts | None,
    engine_tax: _TaxParts | None,
    slippage: SlippageModel | None = None,
    extra_delay_bars: int = 0,
    charges: _ChargeParts | None = None,
) -> EngineResult:
    """One engine run on fresh components; the pre-tax shadow pass passes None for both.

    The strategy is delayed by engine.signal_delay_bars plus `extra_delay_bars` (stress).
    Every run, sweep, stress, walk-forward and gate pass goes through here. A charge config
    needs `charges` (only `run_backtest` builds it), else ConfigError."""
    if cfg.costs.fees == "charges" and charges is None:
        raise ConfigError(
            'costs.fees = "charges" is not supported by research commands '
            "(sweep, stress, walkforward, gate) yet"
        )
    cal = None if charges is None else calendar_of(cfg)
    tf = cfg.run.timeframe
    delay = cfg.engine.signal_delay_bars + extra_delay_bars
    if delay > 0:
        strategy = DelayedStrategy(strategy, delay)
    _check_same_tax(broker_tax, engine_tax)
    log = EventLog()
    pf = _new_portfolio(cfg, insts, initial)
    broker = BrokerSim(
        insts,
        VenueFees(),
        slippage if slippage is not None else FixedBps(cfg.costs.slippage.bps),
        pf.view(),
        log,
        ttl_bars=cfg.engine.order_ttl_bars,
        tax=None if broker_tax is None else broker_tax.model,
        lots=None if broker_tax is None else broker_tax.lots,
        charges=None if charges is None else charges.ledger,
        trading_day=None if cal is None else _trading_day(cal, tf),
    )
    if charges is not None and cal is not None:
        return _run_engine(
            strategy,
            feed,
            broker,
            pf,
            log,
            ecfg,
            tax=None if engine_tax is None else engine_tax.model,
            lots=None if engine_tax is None else engine_tax.lots,
            fee_bound_for=_fee_bounds(charges.schedule, cal, tf),
        )
    if engine_tax is None:
        return run_engine(strategy, feed, broker, pf, log, ecfg)
    return run_engine(
        strategy, feed, broker, pf, log, ecfg, tax=engine_tax.model, lots=engine_tax.lots
    )


def run_backtest(
    config: RunConfig,
    *,
    data_dir: Path = Path("data"),
    runs_dir: Path = Path("runs"),
    allow_holdout: bool = False,
    sources: Mapping[str, Layer] | None = None,
    pack: Pack | None = None,
) -> RunResult:
    """Run one backtest and write its run directory; BtErrors propagate, nothing is written then.

    The window is checked against the data split before any data is read: it may not reach the
    holdout set unless `allow_holdout` is True.

    With costs.fees = "charges" (spot only) `pack` must be the one market.pack_id names."""
    cfg = resolve_config(config)
    schedule = _run_schedule(cfg, sources, pack)  # before any data is read
    saved = None if sources is None else _project_sources(sources, cfg)
    check_window(
        cfg.run.start,
        cfg.run.end,
        "holdout" if allow_holdout else "validation",
        splits=Splits.from_config(cfg),
    )
    # The tax model of the taxed pass: built here so a plugin without on_liquidation on a perp
    # run is refused before any data is read.
    parts = _fresh_tax_parts(cfg)

    catalog = Catalog(data_dir, resolve_source(data_dir, cfg.data.source))
    insts = _select_instruments(catalog, cfg)
    signals = _select_signals(catalog, cfg)
    perp = _has_perp(cfg)
    if perp:
        _check_perp_margin(
            [i for i in insts if i.kind == InstrumentKind.PERP], cfg.engine.perp_leverage
        )
    market, tf = universe_symbols(cfg)[0][0], cfg.run.timeframe
    cal = calendar_of(cfg)

    strategy_cls = get_strategy(cfg.run.strategy, cfg.run.strategies)
    params = build_params(strategy_cls, cfg.params)
    warmup = strategy_cls(params, insts).warmup_bars()

    start = datetime.combine(cfg.run.start, time(0), UTC)
    end = datetime.combine(cfg.run.end + timedelta(days=1), time(0), UTC)  # end is inclusive

    bench = _benchmark_instrument(catalog, cfg.run)
    fp_insts = (*insts, *signals)
    if bench is not None and bench.symbol not in {i.symbol for i in insts}:
        fp_insts = (*fp_insts, bench)
    fp = data_fingerprint(catalog, fp_insts, market, tf)
    hash8 = run_hash(cfg, fp)[:8]
    config_sha256 = hashlib.sha256(canonical_json(cfg.model_dump(mode="json")).encode()).hexdigest()

    initial = cfg.run.initial_equity
    kill = cfg.engine.max_drawdown_kill
    ecfg = EngineConfig(
        cfg.run.close_at_end,
        None if kill == "off" else kill,
        cfg.engine.rebalance_band,
        cfg.engine.global_max_leverage,
        buy_buffer=cfg.costs.slippage.bps / 10_000 + cfg.engine.gap_buffer,
        delisted_mark=cfg.engine.delisted_mark,
        same_step_proceeds=cfg.engine.same_step_proceeds,
    )

    started_at = _utcnow()
    run_id = next_run_id(runs_dir, started_at, cfg.run.strategy, hash8)

    oi_notes: list[tuple[str, ...]] = []  # of the last pass; the feed itself is not kept

    ledgers: list[ChargeLedger] = []  # of the last pass (the taxed one, which is written)

    def one_pass(p: _TaxParts | None) -> EngineResult:
        # Fresh strategy and feed per pass: both are stateful.
        feed = ParquetFeed(
            catalog, insts, tf, start, end, warmup_bars=warmup, signals=signals, calendar=cal
        )
        charges = None
        if schedule is not None:
            charges = _ChargeParts(schedule, ChargeLedger(ChargeModel(schedule)))
            ledgers[:] = [charges.ledger]
        strategy = strategy_cls(params, insts)
        out = _engine_pass(cfg, insts, strategy, feed, ecfg, initial, p, p, charges=charges)
        oi_notes[:] = [_open_interest_notes(feed)]
        return out

    # With a tax model the pre-tax curve is its own tax-off pass; tax none runs once.
    pre_tax = None if parts is None else one_pass(None)
    result = one_pass(parts)

    metrics = compute_metrics(
        result,
        tf,
        initial,
        cfg.run.report_fx,
        pre_tax=pre_tax,
        ramp=_ramp_fractions(cfg),
        calendar=cal,
    )
    metrics.update(_fy_metrics(result, parts))
    if ledgers:
        metrics.update(_charge_metrics(ledgers[0].lines()))
    equity = equity_frame(result, tf, pre_tax=pre_tax)
    if bench is not None:
        bars = catalog.read_klines("spot", tf, BENCHMARK_SYMBOL)
        bars = bars.filter((pl.col("ts") >= start) & (pl.col("ts") < end))
        if bars.height > 0:
            try:
                curve = buy_hold_curve(
                    bars["open"].to_list(),
                    bars["close"].to_list(),
                    bench,
                    initial,
                    cfg.costs.slippage.bps / 10_000,
                    cfg.run.close_at_end,
                )
                metrics.update(
                    benchmark_metrics(
                        equity["ts"].to_list(),
                        equity["equity_after_tax"].to_list(),
                        bars["ts"].to_list(),
                        curve,
                        tf,
                        cal,
                    )
                )
            except InvariantError as exc:
                raise DataError(f"benchmark {BENCHMARK_SYMBOL}: {exc}") from exc
    cov = window_coverage(catalog, insts, market, tf, start, end)
    metrics["missing_bars"] = float(sum(c.missing for c in cov))
    if perp:
        metrics["missing_funding"] = float(
            sum(n for _, n in funding_gaps(catalog, insts, start, end))
        )
        metrics["maint_margin_rate"] = max(
            i.maint_margin_rate for i in insts if i.kind == InstrumentKind.PERP
        )
    metrics.update(_book_metrics(result))

    finished_at = _utcnow()
    # The repo root is the current directory; git state is provenance only, not part of the hash.
    git_commit, git_dirty = git_info(Path.cwd())
    meta = RunMeta(
        run_id=run_id,
        strategy=cfg.run.strategy,
        hash8=hash8,
        config_sha256=config_sha256,
        data_sha256=fp.sha256,
        git_commit=git_commit,
        git_dirty=git_dirty,
        versions=package_versions(),
        started_at=started_at,
        finished_at=finished_at,
        coverage=cov,
        killed_at=result.killed_at,
        liquidated=result.liquidated,
        strategy_files=strategy_file_entries(_meta_files(cfg)),
        data_notes=(
            *_derived_volume_note(catalog, fp),
            *(delist_note(d) for d in result.delistings),
            *(transfer_note(t) for t in result.transfers),
            *oi_notes[-1],
        ),
        splits=Splits.from_config(cfg),
    )
    report = render_report(cfg, metrics, equity, meta)
    artifacts = RunArtifacts(
        config=cfg,
        meta=meta,
        metrics=metrics,
        equity=equity,
        trades=trades_frame(result),
        orders=orders_frame(result),
        messages=messages_frame(result),
        report=report,
        sources=saved,
        pack=pack,
        charges=charges_frame(ledgers[0].quotes()) if ledgers else None,
    )
    run_dir = write_run(runs_dir, run_id, artifacts)
    return RunResult(run_dir, dict(metrics), result.liquidated)
