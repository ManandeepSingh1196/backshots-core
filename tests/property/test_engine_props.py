"""Hypothesis accounting invariants for run_engine on random spot scenarios (T020)."""

import importlib.util
import os
import subprocess
import sys
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hypothesis import event, given, settings
from hypothesis import strategies as st

from bt.core.errors import LookAheadError
from bt.core.events import EventLog
from bt.core.types import Bar, Fill, Instrument, Order, OrderStatus, OrderType, Side
from bt.data.catalog import Catalog
from bt.data.feed import DataFeed, ParquetFeed
from bt.data.validate import FUNDING_SCHEMA, KLINE_SCHEMA, TIMEFRAME_DELTA, Timeframe
from bt.engine.loop import EngineConfig, EngineResult, run_engine
from bt.execution.broker_sim import BrokerSim
from bt.execution.fees import VenueFees
from bt.execution.slippage import FixedBps
from bt.portfolio.portfolio import Portfolio
from bt.strategy.base import Intent, NoAction, Orders, Strategy
from bt.strategy.context import Context
from tests.support.canary import OracleCanary, SneakyStrategy, TrendCanary
from tests.support.make_golden_fixture import AAA, BBB, day
from tests.support.make_perp_fixture import INSTRUMENTS as PERP_FIXTURE_INSTRUMENTS
from tests.support.memory_feed import MemoryFeed
from tests.support.scripted import ScriptedStrategy

SYMS = ("AAAUSDT", "BBBUSDT")
STEP = {"AAAUSDT": 0.001, "BBBUSDT": 0.1}
START_PRICE = {"AAAUSDT": 100.0, "BBBUSDT": 20.0}
MAX_UNITS = {"AAAUSDT": 20000, "BBBUSDT": 200}  # qty <= 20 on the step grid
CASH = 1000.0
EXPECTED_FILLS = 95  # scenarios with >= 1 fill out of 100 (seed 20241028)
SETTINGS = settings(derandomize=True, deadline=None, max_examples=100)

order_st = st.tuples(
    st.integers(0, 29),  # step index (mod the number of steps)
    st.sampled_from(SYMS),
    st.sampled_from([Side.BUY, Side.SELL]),
    st.sampled_from([OrderType.MARKET] * 3 + [OrderType.LIMIT, OrderType.STOP]),
    st.one_of(st.floats(0.0, 0.2), st.floats(0.0, 0.2), st.floats(0.0, 0.2), st.floats(0.0, 1.0)),
    # qty fraction of the grid, biased small so more orders pass validation and fill
    st.floats(-0.2, 0.2),  # price offset from the previous close
)


@dataclass(frozen=True)
class Scenario:
    seed: int
    n_bars: int
    maker: float
    taker: float
    bps: float
    kill: float | None
    vol: float
    missing: tuple[tuple[str, int], ...]
    orders: tuple[tuple[int, str, Side, OrderType, float, float], ...]


@st.composite
def scenario_st(draw: st.DrawFn) -> Scenario:
    n = draw(st.integers(5, 30))
    inner = [(s, i) for s in SYMS for i in range(2, n)]  # days 2..n-1, never first or last
    missing = draw(st.lists(st.sampled_from(inner), max_size=8, unique=True))
    return Scenario(
        seed=draw(st.integers(0, 2**32 - 1)),
        n_bars=n,
        maker=draw(st.floats(0.0, 0.002)),
        taker=draw(st.floats(0.0, 0.002)),
        bps=draw(st.floats(0.0, 50.0)),
        kill=draw(st.sampled_from([None, 0.3])),
        vol=draw(st.sampled_from([0.02, 0.15])),
        missing=tuple(sorted(missing)),
        orders=tuple(draw(st.lists(order_st, max_size=40))),
    )


def make_bars(sc: Scenario) -> list[Bar]:
    rng = np.random.default_rng(sc.seed)
    bars: list[Bar] = []
    for sym in SYMS:
        prev = START_PRICE[sym]
        for i in range(1, sc.n_bars + 1):
            o = prev * float(np.exp(rng.normal(0.0, sc.vol / 4)))
            c = o * float(np.exp(rng.normal(0.0, sc.vol)))
            h = max(o, c) * (1 + float(rng.uniform(0.0, sc.vol / 2)))
            lo = min(o, c) * (1 - float(rng.uniform(0.0, sc.vol / 2)))
            prev = c
            if (sym, i) not in sc.missing:
                bars.append(Bar(sym, day(i), o, h, lo, c, 10.0, 10.0 * c))
    return bars


def make_script(sc: Scenario, bars: list[Bar]) -> dict[datetime, list[Order]]:
    steps = sorted({b.ts for b in bars})
    script: dict[datetime, list[Order]] = {}
    bought = {sym: 0.0 for sym in SYMS}  # cumulative qty bought earlier in the script
    ordered = sorted(enumerate(sc.orders), key=lambda e: e[1][0] % len(steps))
    for k, (idx, sym, side, typ, frac, off) in ordered:
        ts = steps[idx % len(steps)]
        closes = [b.close for b in bars if b.symbol == sym and b.ts <= ts]
        qty = round(max(1, round(frac * MAX_UNITS[sym])) * STEP[sym], 3)
        if side == Side.SELL and bought[sym] == 0:
            side = Side.BUY  # nothing held yet: buy instead of selling into a rejection
        if side == Side.SELL:
            qty = max(STEP[sym], min(qty, round(bought[sym], 3)))  # size sells from holdings
        else:
            bought[sym] += qty
        ref = closes[-1]
        px = max(0.01, round(ref * (1 + off), 2))
        if typ == OrderType.LIMIT:
            order = Order(f"o{k}", sym, side, qty, typ, limit_price=px)
        elif typ == OrderType.STOP:
            order = Order(f"o{k}", sym, side, qty, typ, stop_price=px)
        else:
            order = Order(f"o{k}", sym, side, qty)
        script.setdefault(ts, []).append(order)
    return script


def execute(sc: Scenario, bars: list[Bar], script: dict[datetime, list[Order]]) -> EngineResult:
    insts = [
        replace(AAA, maker_fee=sc.maker, taker_fee=sc.taker),
        replace(BBB, maker_fee=sc.maker, taker_fee=sc.taker),
    ]
    log = EventLog()
    pf = Portfolio(CASH, insts)
    broker = BrokerSim(insts, VenueFees(), FixedBps(sc.bps), pf.view(), log)
    strat = ScriptedStrategy(ScriptedStrategy.Params(), insts, script)
    cfg = EngineConfig(close_at_end=True, max_drawdown_kill=sc.kill)
    return run_engine(strat, MemoryFeed(insts, bars), broker, pf, log, cfg)


def tol(x: float) -> float:
    return 1e-9 * max(1.0, abs(x))


def notional(fills: tuple[Fill, ...]) -> float:
    return sum(f.qty * f.price for f in fills)


def label_run(res: EngineResult) -> None:
    n = len(res.fills)
    event("fills=0" if n == 0 else "fills=1-3" if n <= 3 else "fills>=4")
    if res.killed_at is not None:
        event("killed")
    if any(r.status == OrderStatus.REJECTED for r in res.orders):
        event("rejected>0")


@SETTINGS
@given(scenario_st())
def test_engine_invariants(sc: Scenario) -> None:
    bars = make_bars(sc)
    res = execute(sc, bars, make_script(sc, bars))  # (1) never raises
    steps = sorted({b.ts for b in bars})
    label_run(res)

    for row in res.equity:  # (2)
        assert row.equity == pytest.approx(row.cash + row.net_exposure, abs=tol(row.equity))
        assert row.cash >= -1e-6
        assert row.gross_exposure >= 0.0
    assert len(res.equity) == len(steps)

    last = res.equity[-1]
    big = notional(res.fills)
    assert sum(f.fee for f in res.fills) == pytest.approx(last.fees_paid, abs=tol(big))  # (3)
    assert sum(f.slippage_cost for f in res.fills) == pytest.approx(
        last.slippage_paid, abs=tol(big)
    )

    replay = CASH  # (4)
    for f in res.fills:
        gross = f.qty * f.price
        replay += -(gross + f.fee) if f.side == Side.BUY else gross - f.fee
    assert last.cash == pytest.approx(replay, abs=tol(big))

    first_new: dict[str, datetime] = {}  # (5)
    last_status: dict[str, OrderStatus] = {}
    for rec in res.orders:
        last_status.setdefault(rec.order.id, rec.status)
        if rec.status == OrderStatus.NEW:
            first_new.setdefault(rec.order.id, rec.ts)
        last_status[rec.order.id] = rec.status
    for f in res.fills:
        new_ts = first_new[f.order_id]
        if f.order_id.startswith("bt-close"):
            assert f.ts == steps[-1]
        else:
            lag = steps.index(f.ts) - steps.index(new_ts)
            assert 1 <= lag <= 3, (f.order_id, lag)

    terminal = {OrderStatus.FILLED, OrderStatus.CANCELED, OrderStatus.REJECTED}  # (6)
    assert all(s in terminal for s in last_status.values())
    assert res.final_positions == ()
    assert last.equity == pytest.approx(last.cash, abs=tol(last.equity))


def _scenario_from(rng: np.random.Generator) -> Scenario:
    """Pure numpy mirror of scenario_st's distributions (no Hypothesis, no constant harvesting)."""
    n = int(rng.integers(5, 31))
    inner = [(s, i) for s in SYMS for i in range(2, n)]
    k = int(rng.integers(0, 9))
    picks = rng.choice(len(inner), size=min(k, len(inner)), replace=False)
    missing = tuple(sorted(inner[int(j)] for j in picks))
    orders: list[tuple[int, str, Side, OrderType, float, float]] = []
    types = [OrderType.MARKET] * 3 + [OrderType.LIMIT, OrderType.STOP]
    for _ in range(int(rng.integers(0, 41))):
        frac = float(rng.uniform(0.0, 1.0) if rng.integers(0, 4) == 3 else rng.uniform(0.0, 0.2))
        orders.append(
            (
                int(rng.integers(0, 30)),
                SYMS[int(rng.integers(0, 2))],
                (Side.BUY, Side.SELL)[int(rng.integers(0, 2))],
                types[int(rng.integers(0, len(types)))],
                frac,
                float(rng.uniform(-0.2, 0.2)),
            )
        )
    return Scenario(
        seed=int(rng.integers(0, 2**32)),
        n_bars=n,
        maker=float(rng.uniform(0.0, 0.002)),
        taker=float(rng.uniform(0.0, 0.002)),
        bps=float(rng.uniform(0.0, 50.0)),
        kill=(None, 0.3)[int(rng.integers(0, 2))],
        vol=(0.02, 0.15)[int(rng.integers(0, 2))],
        missing=missing,
        orders=tuple(orders),
    )


def _fill_count() -> int:
    rng = np.random.default_rng(20241028)
    count = 0
    for _ in range(100):
        sc = _scenario_from(rng)
        bars = make_bars(sc)
        count += bool(execute(sc, bars, make_script(sc, bars)).fills)
    return count


def test_generator_fills_often(tmp_path: Path) -> None:
    before = _fill_count()
    # A module full of float literals must not change a numpy-driven count.
    dummy = tmp_path / "dummy_float_consts.py"
    dummy.write_text("A = 0.30\nB = 0.04\nC = 0.01\nD = 0.123456\n")
    spec = importlib.util.spec_from_file_location("dummy_float_consts", dummy)
    assert spec is not None
    assert spec.loader is not None
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    after = _fill_count()
    assert after == before
    assert before >= 60, before
    assert before == EXPECTED_FILLS, before


_SUBPROC = """
import hashlib, pickle, sys
{extra}
import numpy as np
from tests.property.test_engine_props import _scenario_from, execute, make_bars, make_script
rng = np.random.default_rng(20241028)
out = []
for _ in range(5):
    sc = _scenario_from(rng)
    bars = make_bars(sc)
    out.append(execute(sc, bars, make_script(sc, bars)))
digest = hashlib.sha256(pickle.dumps(out)).hexdigest()
sys.stdout.write(digest + " " + str(sum(bool(r.fills) for r in out)))
"""


def test_engine_output_independent_of_imported_modules(tmp_path: Path) -> None:
    """Same scenarios, same engine bytes, whatever else the process imported."""
    (tmp_path / "dummy_consts.py").write_text("A = 0.30\nB = 0.04\nC = 0.01\n")
    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": f"{root}{os.pathsep}{tmp_path}"}

    def run(extra: str) -> str:
        code = _SUBPROC.format(extra=extra)
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, cwd=root, env=env
        )
        assert proc.returncode == 0, proc.stderr
        return proc.stdout

    plain = run("")
    extra = run("import json, decimal, fractions, statistics, dummy_consts")
    assert plain == extra
    assert int(plain.split()[1]) >= 1


@SETTINGS
@given(
    st.integers(0, 2**32 - 1),
    st.integers(5, 30),
    st.sampled_from([0.02, 0.15]),
    st.sampled_from([None, 0.3]),
)
def test_zero_costs_empty_script_is_flat(seed: int, n: int, vol: float, kill: float | None) -> None:
    sc = Scenario(seed, n, 0.0, 0.0, 0.0, kill, vol, (), ())
    res = execute(sc, make_bars(sc), {})
    assert [e.equity for e in res.equity] == [1000.0] * n


# ---- Look-ahead properties at every timeframe (ticket T097) -----------------------------------

TFS: tuple[Timeframe, ...] = tuple(TIMEFRAME_DELTA)
N_TF_BARS = 12
PERP_INST = replace(
    PERP_FIXTURE_INSTRUMENTS[0], symbol="AAAUSDT-PERP", venue_symbol="AAAUSDT", maker_fee=0.0
)
INGESTED = datetime(2024, 3, 1, tzinfo=UTC)


def tf_grid(tf: Timeframe) -> list[datetime]:
    """12 consecutive bars on the grid whose window straddles the 2024-01-10 08:00 funding."""
    delta = TIMEFRAME_DELTA[tf]
    anchor = datetime(2024, 1, 10, 8, tzinfo=UTC)
    first = (
        datetime(2024, 1, 1, tzinfo=UTC)
        + ((anchor - 6 * delta) - datetime(2024, 1, 1, tzinfo=UTC)) // delta * delta
    )
    return [first + i * delta for i in range(N_TF_BARS)]


def tf_catalog(root: Path, tf: Timeframe, seed: int) -> tuple[Catalog, list[datetime]]:
    rng = np.random.default_rng(seed)
    grid = tf_grid(tf)
    opens = [100.0 * float(np.exp(rng.normal(0, 0.01))) for _ in grid]
    closes = [o * float(np.exp(rng.normal(0, 0.01))) for o in opens]
    bars = pl.DataFrame(
        {
            "ts": grid,
            "open": opens,
            "high": [max(o, c) * 1.001 for o, c in zip(opens, closes, strict=True)],
            "low": [min(o, c) * 0.999 for o, c in zip(opens, closes, strict=True)],
            "close": closes,
            "volume": [10.0] * len(grid),
            "quote_volume": [10.0 * c for c in closes],
            "trades": [1] * len(grid),
        },
        schema=dict(KLINE_SCHEMA),
    )
    t = datetime(2024, 1, 1, tzinfo=UTC)
    events: list[datetime] = []
    while t <= grid[-1] + timedelta(days=2):
        events.append(t)
        t += timedelta(hours=8)
    funding = pl.DataFrame(
        {
            "ts": events,
            "rate": [0.0001 * (i + 1) for i in range(len(events))],
            "mark_price": [100.0] * len(events),
        },
        schema=dict(FUNDING_SCHEMA),
    )
    cat = Catalog(root)
    cat.write_klines("perp", tf, "AAAUSDT", bars, (), {}, INGESTED)
    cat.write_funding("AAAUSDT", funding, (), {}, INGESTED)
    return cat, grid


class TfProbe(Strategy):
    """Records every history/funding read and trades on a fixed bar schedule."""

    def __init__(self, params: object, instruments: list[Instrument]) -> None:
        super().__init__(Strategy.Params(), instruments)
        self.reads: list[tuple[datetime, datetime, list[datetime]]] = []
        self.n = 0

    def on_bar(self, ctx: Context) -> Intent:
        sym = PERP_INST.symbol
        hist_ts = [
            t.astype("datetime64[us]").item().replace(tzinfo=UTC) for t in ctx.history(sym, 1000).ts
        ]
        funding = [e.ts for e in ctx.funding_history(sym, 1000)]
        self.reads.append((ctx.now, hist_ts[-1], funding))
        self.n += 1
        if self.n in (2, 5):
            return Orders([Order(f"p{self.n}", sym, Side.BUY, 0.1)])
        return NoAction()


class TfSneak(Strategy):
    """Bypasses Context and asks the feed for data one bar after `now`."""

    def __init__(
        self,
        params: object,
        instruments: list[Instrument],
        feed: DataFeed,
        delta: timedelta,
        funding: bool,
    ) -> None:
        super().__init__(Strategy.Params(), instruments)
        self.feed, self.delta, self.funding = feed, delta, funding

    def on_bar(self, ctx: Context) -> Intent:
        later = ctx.now + self.delta
        if self.funding:
            self.feed.funding_history(PERP_INST.symbol, later, 1)
        else:
            self.feed.history(PERP_INST.symbol, later, 1)
        return NoAction()


def run_perp(strategy: Strategy, feed: DataFeed) -> EngineResult:
    log = EventLog()
    pf = Portfolio(1000.0, [PERP_INST], margin_leverage=2.0)
    broker = BrokerSim([PERP_INST], VenueFees(), FixedBps(0), pf.view(), log)
    return run_engine(strategy, feed, broker, pf, log, EngineConfig(max_drawdown_kill=None))


def tf_feed(cat: Catalog, tf: Timeframe, grid: list[datetime]) -> ParquetFeed:
    return ParquetFeed(cat, [PERP_INST], tf, grid[0], grid[-1] + TIMEFRAME_DELTA[tf])


@pytest.mark.parametrize("tf", TFS)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_history_and_funding_never_after_now_at_every_timeframe(
    tmp_path: Path, tf: Timeframe, seed: int
) -> None:
    cat, grid = tf_catalog(tmp_path, tf, seed)
    probe = TfProbe(Strategy.Params(), [PERP_INST])
    res = run_perp(probe, tf_feed(cat, tf, grid))
    assert [r[0] for r in probe.reads] == grid
    for now, last_hist, funding in probe.reads:
        assert last_hist == now
        assert all(t <= now for t in funding)
    # the 08:00 funding on 2024-01-10 is invisible before its bar and visible at it
    event = datetime(2024, 1, 10, 8, tzinfo=UTC)
    for now, _, funding in probe.reads:
        assert (event in funding) == (now >= event)
    # orders decided on bar t fill at bar t+1's open
    opens = dict(zip(grid, cat.read_klines("perp", tf, "AAAUSDT")["open"].to_list(), strict=True))
    assert [f.order_id for f in res.fills if f.order_id.startswith("p")] == ["p2", "p5"]
    for f in res.fills:
        if f.order_id.startswith("p"):
            decided = grid[int(f.order_id[1:]) - 1]
            assert f.ts == decided + TIMEFRAME_DELTA[tf]
            assert f.price == pytest.approx(opens[f.ts], abs=1e-9)


@pytest.mark.parametrize("tf", TFS)
@pytest.mark.parametrize("funding", [False, True])
def test_sneaky_read_one_bar_ahead_raises_at_every_timeframe(
    tmp_path: Path, tf: Timeframe, funding: bool
) -> None:
    cat, grid = tf_catalog(tmp_path, tf, 1)
    feed = tf_feed(cat, tf, grid)
    sneak = TfSneak(Strategy.Params(), [PERP_INST], feed, TIMEFRAME_DELTA[tf], funding)
    with pytest.raises(LookAheadError):
        run_perp(sneak, feed)


CANARY_OC = [
    (100.0, 110.0),
    (110.0, 99.0),
    (99.0, 108.9),
    (108.9, 98.01),
    (98.01, 107.811),
    (107.811, 97.0299),
]


@pytest.mark.parametrize("tf", ["1h", "5m"])
def test_lookahead_canary_at_intraday_timeframes(tmp_path: Path, tf: Timeframe) -> None:
    inst = replace(AAA, maker_fee=0.0, taker_fee=0.0)
    delta = TIMEFRAME_DELTA[tf]
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    bars = [
        Bar("AAAUSDT", t0 + i * delta, o, max(o, c), min(o, c), c, 10.0, 10.0 * c)
        for i, (o, c) in enumerate(CANARY_OC)
    ]
    frame_ = pl.DataFrame(
        {
            "ts": [b.ts for b in bars],
            "open": [b.open for b in bars],
            "high": [b.high for b in bars],
            "low": [b.low for b in bars],
            "close": [b.close for b in bars],
            "volume": [10.0] * len(bars),
            "quote_volume": [b.quote_volume for b in bars],
            "trades": [1] * len(bars),
        },
        schema=dict(KLINE_SCHEMA),
    )
    cat = Catalog(tmp_path)
    cat.write_klines("spot", tf, "AAAUSDT", frame_, (), {}, INGESTED)

    def execute_spot(strategy: Strategy, feed: DataFeed) -> EngineResult:
        log = EventLog()
        pf = Portfolio(1000.0, [inst])
        broker = BrokerSim([inst], VenueFees(), FixedBps(0), pf.view(), log)
        return run_engine(strategy, feed, broker, pf, log, EngineConfig())

    def pq() -> ParquetFeed:
        return ParquetFeed(cat, [inst], tf, t0, t0 + len(bars) * delta)

    honest = execute_spot(TrendCanary(Strategy.Params(), [inst]), pq())
    assert honest.equity[-1].equity == pytest.approx(836.6445, abs=1e-6)
    oracle = execute_spot(OracleCanary(Strategy.Params(), [inst], bars), pq())
    assert oracle.equity[-1].equity == pytest.approx(1098.505, abs=1e-6)
    feed = pq()
    with pytest.raises(LookAheadError):
        execute_spot(SneakyStrategy(Strategy.Params(), [inst], feed), feed)
