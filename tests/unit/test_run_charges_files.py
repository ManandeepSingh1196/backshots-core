"""charges.parquet in the run directory, and the overdraft message (ticket T116)."""

from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from bt.core.errors import RunError
from bt.core.events import EventLog
from bt.core.types import Bar, Instrument, InstrumentKind, Order, Side
from bt.costs.charges import ChargeModel, ChargeSchedule, parse_charge_rows
from bt.engine.loop import ChargeRecord, EngineConfig, run_engine
from bt.portfolio.portfolio import Portfolio
from bt.runs.config import CostsSection, RunConfig
from bt.runs.frames import CHARGES_SCHEMA, charges_frame
from bt.runs.reader import read_run
from bt.runs.writer import RunArtifacts, write_run
from tests.golden.test_golden_spot import run_golden
from tests.support.memory_feed import MemoryFeed
from tests.support.partial_broker import PartialBroker
from tests.support.scripted import ScriptedStrategy
from tests.unit.test_run_writer import RID, make_artifacts

TS = datetime(2024, 1, 2, tzinfo=UTC)


def _with_charges(tmp_path: Path) -> tuple[RunArtifacts, pl.DataFrame]:
    result = run_golden()
    rec = ChargeRecord(TS, date(2024, 1, 2), "intraday", "brokerage", "pack", "AAAUSDT", None, -1.5)
    frame = charges_frame(replace(result, charges=(rec,)))
    return replace(make_artifacts(result), charges=frame), frame


def test_the_frame_has_the_schema_and_a_null_order_id() -> None:
    result = run_golden()
    assert dict(charges_frame(result).schema) == dict(CHARGES_SCHEMA)  # empty, still typed
    rec = ChargeRecord(TS, date(2024, 1, 2), "day", "x", "config", "S", None, 2.0)
    row = charges_frame(replace(result, charges=(rec,))).row(0, named=True)
    assert row["order_id"] is None
    assert row["day"] == date(2024, 1, 2)
    assert row["ts"] == TS


def test_write_and_read_round_trip(tmp_path: Path) -> None:
    artifacts, frame = _with_charges(tmp_path)
    run_dir = write_run(tmp_path, RID, artifacts)
    assert (run_dir / "charges.parquet").is_file()
    got = read_run(run_dir).charges
    assert got is not None
    assert got.equals(frame)


def test_a_run_without_charges_writes_none(tmp_path: Path) -> None:
    run_dir = write_run(tmp_path, RID, make_artifacts(run_golden()))
    assert not (run_dir / "charges.parquet").exists()
    assert read_run(run_dir).charges is None


def test_a_charges_frame_off_schema_is_refused_and_nothing_is_left(tmp_path: Path) -> None:
    artifacts, frame = _with_charges(tmp_path)
    bad = replace(artifacts, charges=frame.drop("origin"))
    with pytest.raises(RunError, match="charges frame"):
        write_run(tmp_path, RID, bad)
    assert not any(tmp_path.iterdir())


def test_a_charge_that_overdraws_is_applied_and_logged() -> None:
    inst = Instrument(
        "AAAUSDT", "AAAUSDT", InstrumentKind.SPOT, "AAA", "USDT", 0.001, 0.001, 5.0, 0.01, 0.0, 0.0
    )
    m = ChargeModel(
        ChargeSchedule(
            parse_charge_rows(
                [
                    {
                        "name": "flat",
                        "applies_to": ["spot"],
                        "side": "both",
                        "on": "per_order",
                        "amount": 50.0,
                        "effective_from": date(2020, 1, 1),
                    }
                ],
                "config",
            )
        )
    )
    bars = [
        Bar("AAAUSDT", datetime(2024, 1, d, tzinfo=UTC), 10.0, 11.0, 9.0, 10.0, 1.0, 10.0)
        for d in (1, 2, 3)
    ]
    # cash 200: the order passes (90 + the 50 bound), but fills at 20: 180 leaves 20, and the
    # 50 order charge takes cash to -30
    script = {bars[0].ts: [Order("o1", "AAAUSDT", Side.BUY, 9.0)]}
    broker = PartialBroker([inst], m, {bars[1].ts: [("o1", 9.0, 20.0)]})
    res = run_engine(
        ScriptedStrategy(ScriptedStrategy.Params(), [inst], script),
        MemoryFeed([inst], bars),
        broker,
        Portfolio(200.0, [inst]),
        EventLog(),
        EngineConfig(close_at_end=False),
        charges=m,
    )
    assert res.equity[-1].cash == pytest.approx(-30.0, abs=1e-9)
    msgs = [x for x in res.messages if x.message == "charge_overdraft"]
    assert len(msgs) == 1
    assert dict(msgs[0].fields)["cash"] == pytest.approx(-30.0, abs=1e-9)
    assert msgs[0].ts == bars[1].ts


def test_a_credit_while_overdrawn_is_not_an_overdraft_message() -> None:
    inst = Instrument(
        "AAAUSDT", "AAAUSDT", InstrumentKind.SPOT, "AAA", "USDT", 0.001, 0.001, 5.0, 0.01, 0.0, 0.0
    )
    base = {"applies_to": ["spot"], "side": "both", "effective_from": date(2020, 1, 1)}
    rows = [
        {**base, "name": "flat", "on": "per_order", "amount": 50.0},
        {**base, "name": "brk", "on": "notional", "rate": 0.1, "max": 1.0},
    ]
    m = ChargeModel(ChargeSchedule(parse_charge_rows(rows, "config")))
    bars = [
        Bar("AAAUSDT", datetime(2024, 1, d, tzinfo=UTC), 10.0, 11.0, 9.0, 10.0, 1.0, 10.0)
        for d in (1, 2, 3)
    ]
    script = {bars[0].ts: [Order("o1", "AAAUSDT", Side.BUY, 9.0)]}
    # cash 200; fills 9 @ 20 = 180 + brk 18 -> 2; order charge 50 -> -48 (one message); the
    # day-end clamp of brk (1 - 18 = -17) is a credit: cash -31, still negative, no new message
    res = run_engine(
        ScriptedStrategy(ScriptedStrategy.Params(), [inst], script),
        MemoryFeed([inst], bars),
        PartialBroker([inst], m, {bars[1].ts: [("o1", 9.0, 20.0)]}),
        Portfolio(200.0, [inst]),
        EventLog(),
        EngineConfig(close_at_end=False),
        charges=m,
    )
    assert res.equity[-1].cash == pytest.approx(-31.0, abs=1e-9)
    assert len([x for x in res.messages if x.message == "charge_overdraft"]) == 1


def _charges_config() -> RunConfig:
    cfg = make_artifacts(run_golden()).config
    row = {
        "name": "flat",
        "applies_to": ["spot"],
        "side": "both",
        "on": "per_order",
        "amount": 1.0,
        "effective_from": date(2020, 1, 1),
    }
    costs = CostsSection.model_validate({"fees": "charges", "charges": [row]})
    return cfg.model_copy(update={"costs": costs})


def test_a_charges_run_must_have_a_charges_file_even_when_empty(tmp_path: Path) -> None:
    result = run_golden()
    base = replace(make_artifacts(result), config=_charges_config())
    with pytest.raises(RunError, match="needs a charges frame"):
        write_run(tmp_path, RID, base)
    assert not any(tmp_path.iterdir())
    empty = replace(base, charges=charges_frame(result))  # no lines, still written
    run_dir = write_run(tmp_path, RID, empty)
    assert (run_dir / "charges.parquet").is_file()
    got = read_run(run_dir).charges
    assert got is not None
    assert got.height == 0
    # a charges run whose file went missing is refused by the reader
    (run_dir / "charges.parquet").unlink()
    with pytest.raises(RunError, match=r"missing charges\.parquet"):
        read_run(run_dir)


def test_a_charges_run_that_traded_nothing_still_reports_the_intraday_adjustment() -> None:
    from bt.analytics.metrics import compute_metrics

    result = run_golden()  # a venue result, as far as its (empty) charges go
    m = compute_metrics(result, "1d", 1000.0, 1.0, charges=True)
    assert m["intraday_adjustment_usdt"] == pytest.approx(0.0, abs=1e-12)
    assert "intraday_adjustment_usdt" not in compute_metrics(result, "1d", 1000.0, 1.0)


def test_charge_lines_with_charges_false_are_refused() -> None:
    from dataclasses import replace as _replace

    from bt.analytics.metrics import compute_metrics
    from bt.core.errors import EngineError
    from bt.engine.loop import ChargeRecord

    line = ChargeRecord(
        datetime(2024, 1, 2, tzinfo=UTC),
        date(2024, 1, 2),
        "fill",
        "flat",
        "pack",
        "AAAUSDT",
        "o",
        1.0,
    )
    result = _replace(run_golden(), charges=(line,))
    with pytest.raises(EngineError, match="charges=False"):
        compute_metrics(result, "1d", 1000.0, 1.0)
    assert "intraday_adjustment_usdt" in compute_metrics(result, "1d", 1000.0, 1.0, charges=True)
