"""Scripted charge runs through `run_backtest` (ticket T122): a strategy that follows a list of
dated actions, and a tiny catalog of flat bars (open = high = low = close)."""

from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
from pydantic import BaseModel

from bt.core.types import Instrument, InstrumentKind, Order, Side
from bt.data.catalog import Catalog
from bt.data.validate import KLINE_SCHEMA, Timeframe
from bt.engine.backtest import RunResult, run_backtest
from bt.runs.config import RunConfig
from bt.runs.reader import RunData, read_run
from bt.strategy.base import Intent, NoAction, Orders, Strategy, TargetWeights
from bt.strategy.context import Context
from bt.strategy.registry import register

AAA = "AAAUSDT"
BBB = "BBBUSDT"


class ChargeScriptParams(BaseModel):
    """Actions "<bar ts %Y-%m-%dT%H> <symbol> <buy|sell|weight|credit> <number>"."""

    actions: list[str] = []


@register("test_charge_script")
class ChargeScript(Strategy):
    """Emits the orders (or target weights) listed for the current bar; "credit" logs
    `ctx.sale_credit`."""

    Params = ChargeScriptParams

    def warmup_bars(self) -> int:
        return 0

    def on_bar(self, ctx: Context) -> Intent:
        p = self.params
        assert isinstance(p, ChargeScriptParams)
        orders: list[Order] = []
        weights: dict[str, float] = {}
        for i, action in enumerate(p.actions):
            when, sym, what, number = action.split()
            if when != f"{ctx.now:%Y-%m-%dT%H}":
                continue
            if what == "weight":
                weights[sym] = float(number)
            elif what == "credit":
                ctx.log("credit", value=ctx.sale_credit(sym, float(number)))
            else:
                side = Side.BUY if what == "buy" else Side.SELL
                orders.append(Order(f"o{i}", sym, side, float(number)))
        if weights:
            return TargetWeights(weights)
        return Orders(orders) if orders else NoAction()


def instrument(symbol: str) -> Instrument:
    return Instrument(
        symbol, symbol, InstrumentKind.SPOT, symbol[:3], "USDT", 1.0, 1.0, 1.0, 0.01, 0.0, 0.0
    )


def write_data(
    root: Path, bars: Mapping[str, Sequence[tuple[str, float]]], timeframe: Timeframe = "1d"
) -> Path:
    """A catalog of `bars`: symbol -> (ISO ts in UTC, price)."""
    cat = Catalog(root)
    at = datetime(2023, 6, 1, tzinfo=UTC)
    for sym, rows in bars.items():
        px = [p for _, p in rows]
        df = pl.DataFrame(
            {
                "ts": [datetime.fromisoformat(t).replace(tzinfo=UTC) for t, _ in rows],
                "open": px,
                "high": px,
                "low": px,
                "close": px,
                "volume": [10.0] * len(rows),
                "quote_volume": [10.0 * p for p in px],
                "trades": [1] * len(rows),
            },
            schema=dict(KLINE_SCHEMA),
        )
        cat.write_klines("spot", timeframe, sym, df, ["test"], {}, at)
    cat.write_instruments([instrument(s) for s in bars], at)
    return root


def row(name: str, on: str = "notional", **kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "name": name,
        "applies_to": ["spot"],
        "side": "both",
        "on": on,
        "effective_from": date(2020, 1, 1),
    }
    return {**base, **kw}


def config(
    rows: Sequence[Mapping[str, object]],
    actions: Sequence[str],
    *,
    start: str = "2023-03-06",
    end: str = "2023-03-08",
    symbols: Sequence[str] = (AAA,),
    run: Mapping[str, object] | None = None,
    engine: Mapping[str, object] | None = None,
    costs: Mapping[str, object] | None = None,
    calendar: Mapping[str, object] | None = None,
) -> RunConfig:
    raw: dict[str, object] = {
        "run": {
            "strategy": "test_charge_script",
            "start": start,
            "end": end,
            "initial_equity": 100_000,
            "close_at_end": False,
            **(run or {}),
        },
        "universe": {"symbols": list(symbols), "kind": "spot"},
        "params": {"actions": list(actions)},
        "costs": {
            "fees": "charges",
            "charges": [dict(r) for r in rows],
            "slippage": {"model": "fixed_bps", "bps": 0},
            **(costs or {}),
        },
        "engine": {"gap_buffer": 0.0, **(engine or {})},
    }
    if calendar is not None:
        raw["market"] = {"calendar": dict(calendar)}
    return RunConfig.model_validate(raw)


def run(cfg: RunConfig, data: Path, runs: Path) -> tuple[RunResult, RunData]:
    res = run_backtest(cfg, data_dir=data, runs_dir=runs)
    return res, read_run(res.run_dir)
