"""Read a run directory back into typed data, and resolve run references."""

import json
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import cast, get_args

import polars as pl

from bt.core._renamed import (
    RENAMED_EQUITY_COLUMNS,
    renamed_metric_key,
    upgrade_archived_tax_table,
)
from bt.core.errors import BtError, RunError
from bt.costs.charges import ChargeOrigin, Stage
from bt.runs.config import Layer, RunConfig
from bt.runs.frames import (
    CHARGES_SCHEMA,
    EQUITY_SCHEMA,
    MESSAGES_SCHEMA,
    ORDERS_MIXED_SCHEMA,
    ORDERS_SCHEMA,
    TRADES_MIXED_SCHEMA,
    TRADES_SCHEMA,
)
from bt.runs.meta import RunMeta, meta_from_json
from bt.runs.writer import CHARGES_FILE, RUN_FILES

_MIN_HASH_REF = 4


@dataclass(frozen=True, slots=True)
class RunData:
    """One run directory, parsed. Invariants: every RUN_FILES entry existed and parsed; frames
    match their *_SCHEMA; metrics null values are NaN; `charges` is set exactly for a charges
    run, with no null but order_id (set on fill and order lines, null on intraday ones), known
    stages and origins, non-empty names and finite amounts."""

    run_dir: Path
    config: RunConfig
    meta: RunMeta
    metrics: Mapping[str, float]
    equity: pl.DataFrame
    trades: pl.DataFrame
    orders: pl.DataFrame
    messages: pl.DataFrame
    report: str
    sources: Mapping[str, Layer] | None = None  # sources.json, if the run wrote one
    charges: pl.DataFrame | None = None  # charges.parquet of a charges run


def _text(run_dir: Path, name: str) -> str:
    try:
        return (run_dir / name).read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise RunError(f"cannot read {name} in {run_dir}: {exc}") from exc


def _metrics(text: str) -> dict[str, float]:
    try:
        raw: object = json.loads(text)
        if not isinstance(raw, dict):
            raise TypeError("metrics must be a JSON object")
        out: dict[str, float] = {}
        for k, v in cast("dict[str, object]", raw).items():
            if v is None:
                out[renamed_metric_key(k)] = math.nan
            elif isinstance(v, bool) or not isinstance(v, int | float):
                raise TypeError(f"metric {k!r} must be a number or null, got {v!r}")
            else:
                out[renamed_metric_key(k)] = float(v)
        return out
    except (ValueError, TypeError, RecursionError) as exc:
        raise RunError(f"cannot parse metrics.json: {exc!r}") from exc


def _frame(run_dir: Path, name: str, schema: Mapping[str, pl.DataType]) -> pl.DataFrame:
    try:
        df = pl.read_parquet(run_dir / name)
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise RunError(f"cannot read {name} in {run_dir}: {exc}") from exc
    if name == "equity.parquet":
        df = df.rename({k: v for k, v in RENAMED_EQUITY_COLUMNS.items() if k in df.columns})
    if name == "equity.parquet" and df.columns == [c for c in schema if c != "withheld_held"]:
        df = df.with_columns(pl.lit(0.0, dtype=pl.Float64()).alias("withheld_held"))  # pre-M8 run
    if df.columns[-1:] == ["book"]:  # a mixed run's trades / orders
        schema = {"trades.parquet": TRADES_MIXED_SCHEMA, "orders.parquet": ORDERS_MIXED_SCHEMA}.get(
            name, schema
        )
    if df.columns != list(schema) or dict(df.schema) != dict(schema):
        raise RunError(f"{name} in {run_dir} does not match its schema: {dict(df.schema)}")
    return df


def _charges(run_dir: Path, config: RunConfig) -> pl.DataFrame | None:
    """charges.parquet: required for a charges run, refused for a venue run."""
    path = run_dir / CHARGES_FILE
    if config.costs.fees != "charges":
        if path.exists():
            raise RunError(f"run {run_dir} has {CHARGES_FILE} but did not use charges")
        return None
    if not path.is_file():
        raise RunError(f"run {run_dir} is missing {CHARGES_FILE}")
    df = _frame(run_dir, CHARGES_FILE, CHARGES_SCHEMA)
    stage, no_order = df["stage"], df["order_id"].is_null()
    ok = (
        not (stage.is_in(["fill", "order"]) & no_order).any()
        and not ((stage == "intraday") & ~no_order).any()
        and (df["name"] != "").all()
        and all(df[c].null_count() == 0 for c in df.columns if c != "order_id")
        and df["stage"].is_in(get_args(Stage)).all()
        and df["origin"].is_in(get_args(ChargeOrigin)).all()
        and df["amount"].is_finite().all()
    )
    if not ok:
        raise RunError(f"{CHARGES_FILE} in {run_dir} holds values no run writes")
    return df


def _upgraded(raw: dict[str, object]) -> dict[str, object]:
    """The archived config with a 0.2 tax table translated to the 0.3 keys."""
    costs = raw.get("costs")
    if isinstance(costs, dict):
        costs_d = cast("dict[str, object]", costs)
        tax = costs_d.get("tax")
        if isinstance(tax, dict):
            new_costs = {
                **costs_d,
                "tax": upgrade_archived_tax_table(cast("dict[str, object]", tax)),
            }
            return {**raw, "costs": new_costs}
    return raw


def _sources(run_dir: Path) -> dict[str, Layer] | None:
    if not (run_dir / "sources.json").is_file():
        return None
    try:
        raw: object = json.loads(_text(run_dir, "sources.json"))
        if not isinstance(raw, dict):
            raise TypeError("must be a JSON object")
        out = cast("dict[str, Layer]", raw)
        if not all(v in get_args(Layer) for v in out.values()):
            raise ValueError("values must be layer names")
        return out
    except (ValueError, TypeError, RecursionError) as exc:
        raise RunError(f"cannot parse sources.json in {run_dir}: {exc}") from exc


def read_run(run_dir: Path) -> RunData:
    """Parse a run directory; any missing or malformed file raises RunError."""
    for name in RUN_FILES:
        if not (run_dir / name).is_file():
            raise RunError(f"run {run_dir} is missing {name}")
    try:
        config = RunConfig.model_validate(_upgraded(tomllib.loads(_text(run_dir, "config.toml"))))
    except (tomllib.TOMLDecodeError, ValueError, BtError) as exc:
        raise RunError(f"cannot parse config.toml in {run_dir}: {exc}") from exc
    return RunData(
        run_dir=run_dir,
        config=config,
        meta=meta_from_json(_text(run_dir, "meta.json")),
        metrics=_metrics(_text(run_dir, "metrics.json")),
        equity=_frame(run_dir, "equity.parquet", EQUITY_SCHEMA),
        trades=_frame(run_dir, "trades.parquet", TRADES_SCHEMA),
        orders=_frame(run_dir, "orders.parquet", ORDERS_SCHEMA),
        messages=_frame(run_dir, "messages.parquet", MESSAGES_SCHEMA),
        report=_text(run_dir, "report.txt"),
        sources=_sources(run_dir),
        charges=_charges(run_dir, config),
    )


def _visible(runs_dir: Path) -> list[Path]:
    try:
        return sorted(p for p in runs_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    except OSError:
        return []


def _latest(runs_dir: Path) -> Path | None:
    best: tuple[datetime, str] | None = None
    best_path: Path | None = None
    for p in _visible(runs_dir):
        try:
            started = meta_from_json(_text(p, "meta.json")).started_at
        except RunError:
            continue
        key = (started, p.name)
        if best is None or key > best:
            best, best_path = key, p
    return best_path


def resolve_run_ref(runs_dir: Path, ref: str) -> Path:
    """Resolve a path, "latest", an exact run name, or a unique hash8 prefix (>= 4 chars)."""
    direct = Path(ref)
    if direct.is_dir() and (direct / "meta.json").is_file():
        return direct
    if ref == "latest":
        latest = _latest(runs_dir)
        if latest is None:
            raise RunError(f"no run found in {runs_dir}")
        return latest
    visible = _visible(runs_dir)
    for p in visible:
        if p.name == ref:
            return p
    if len(ref) >= _MIN_HASH_REF:
        hits = [p for p in visible if p.name.split("_")[-1][:8].startswith(ref)]
        if len(hits) == 1:
            return hits[0]
        if hits:
            names = ", ".join(p.name for p in hits)
            raise RunError(f"ambiguous run reference {ref!r}: {names}")
    raise RunError(f"no run matches {ref!r} in {runs_dir}")
