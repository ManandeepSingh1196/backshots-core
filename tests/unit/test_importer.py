"""Tests for bt.data.importer: bring-your-own CSV/Parquet data. No network."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from bt.core.errors import DataError
from bt.data.catalog import Catalog
from bt.data.importer import (
    FundingColumns,
    KlineColumns,
    TsUnit,
    import_funding,
    import_klines,
)
from bt.data.ingest import IngestResult
from bt.engine.backtest import run_backtest

NOW = datetime(2024, 6, 1, tzinfo=UTC)
D0 = datetime(2024, 1, 1, tzinfo=UTC)
COLS = KlineColumns(ts="time", open="o", high="h", low="l", close="c", volume="v")


def day_ms(i: int) -> int:
    return int((D0 + timedelta(days=i)).timestamp() * 1000)


def bars(n: int = 5, skip: tuple[int, ...] = ()) -> dict[str, list[float]]:
    idx = [i for i in range(n) if i not in skip]
    return {
        "o": [100.0 + i for i in idx],
        "h": [110.0 + i for i in idx],
        "l": [90.0 + i for i in idx],
        "c": [105.0 + i for i in idx],
        "v": [10.0 + i for i in idx],
    }


def write_csv(path: Path, ts: Sequence[object], **extra: Sequence[object]) -> Path:
    pl.DataFrame({"time": ts, **extra}).write_csv(path)
    return path


def ms_csv(tmp_path: Path, n: int = 5, skip: tuple[int, ...] = ()) -> Path:
    ts = [day_ms(i) for i in range(n) if i not in skip]
    return write_csv(tmp_path / "in.csv", ts, **bars(n, skip))


def run(
    cat: Catalog,
    path: Path,
    *,
    unit: TsUnit | None = "ms",
    tz: str | None = None,
    cols: KlineColumns = COLS,
) -> IngestResult:
    return import_klines(
        cat, path, "spot", "1d", "BTCUSDT", columns=cols, ts_unit=unit, tz=tz, now=NOW
    )


def test_csv_ms_epoch_round_trip_and_checksum(tmp_path: Path) -> None:
    cat = Catalog(tmp_path / "data", "mydata")
    src = ms_csv(tmp_path)
    res = run(cat, src)
    assert res.entry is not None
    assert res.report.ok
    df = cat.read_klines("spot", "1d", "BTCUSDT")
    assert df.schema["ts"] == pl.Datetime("us", "UTC")
    assert df["ts"].to_list() == [D0 + timedelta(days=i) for i in range(5)]
    assert df["close"].to_list() == pytest.approx([105.0 + i for i in range(5)], abs=1e-12)
    assert df["trades"].null_count() == 5
    entry = cat.manifest()[res.entry.path]
    key = f"file:{src.resolve()}"
    assert entry.sources == (key,)
    assert entry.checksums == {key: hashlib.sha256(src.read_bytes()).hexdigest()}
    assert entry.ingested_at == NOW


def test_derived_quote_volume_hand_checked(tmp_path: Path) -> None:
    cat = Catalog(tmp_path / "data", "mydata")
    res = run(cat, ms_csv(tmp_path))
    assert res.entry is not None
    df = cat.read_klines("spot", "1d", "BTCUSDT")
    # row 0: 10 * (110 + 90 + 105) / 3 ; row 1: 11 * (111 + 91 + 106) / 3
    assert df["quote_volume"][0] == pytest.approx(10 * 305 / 3, abs=1e-9)
    assert df["quote_volume"][1] == pytest.approx(11 * 308 / 3, abs=1e-9)
    assert cat.manifest()[res.entry.path].notes == {"quote_volume": "derived"}


def test_mapped_quote_volume_used_and_not_noted(tmp_path: Path) -> None:
    cat = Catalog(tmp_path / "data", "mydata")
    p = write_csv(tmp_path / "q.csv", [day_ms(i) for i in range(3)], **bars(3), qv=[7.0, 8.0, 9.0])
    cols = KlineColumns("time", "o", "h", "l", "c", "v", quote_volume="qv")
    res = run(cat, p, cols=cols)
    assert res.entry is not None
    assert res.entry.notes == {}
    assert cat.read_klines("spot", "1d", "BTCUSDT")["quote_volume"].to_list() == [7.0, 8.0, 9.0]


@pytest.mark.parametrize("bad", [None, float("nan")])
def test_null_or_nonfinite_mapped_quote_volume_is_data_error(
    tmp_path: Path, bad: float | None
) -> None:
    cat = Catalog(tmp_path / "data", "mydata")
    p = write_csv(tmp_path / "q.csv", [day_ms(i) for i in range(3)], **bars(3), qv=[7.0, bad, 9.0])
    cols = KlineColumns("time", "o", "h", "l", "c", "v", quote_volume="qv")
    with pytest.raises(DataError, match="quote_volume"):
        run(cat, p, cols=cols)
    assert not (tmp_path / "data").exists()


def test_parquet_iso_strings_equal_csv(tmp_path: Path) -> None:
    a = Catalog(tmp_path / "a", "mydata")
    b = Catalog(tmp_path / "b", "mydata")
    run(a, ms_csv(tmp_path))
    iso = [(D0 + timedelta(days=i)).strftime("%Y-%m-%dT%H:%M:%SZ") for i in range(5)]
    p = tmp_path / "in.parquet"
    pl.DataFrame({"time": iso, **bars()}).write_parquet(p)
    assert run(b, p, unit=None).entry is not None
    assert a.read_klines("spot", "1d", "BTCUSDT").equals(b.read_klines("spot", "1d", "BTCUSDT"))


def iso_csv(tmp_path: Path, stamps: list[str]) -> Path:
    n = len(stamps)
    return write_csv(tmp_path / "iso.csv", stamps, **bars(n))


def test_naive_iso_needs_tz_and_localizes(tmp_path: Path) -> None:
    cat = Catalog(tmp_path / "data", "mydata")
    p = iso_csv(tmp_path, ["2024-01-01T05:30:00", "2024-01-02T05:30:00"])
    with pytest.raises(DataError, match="tz"):
        run(cat, p, unit=None)
    res = run(cat, p, unit=None, tz="Asia/Kolkata")
    assert res.entry is not None
    assert cat.read_klines("spot", "1d", "BTCUSDT")["ts"][0] == D0


def test_offset_strings_convert_to_utc_and_mixed_rejected(tmp_path: Path) -> None:
    cat = Catalog(tmp_path / "data", "mydata")
    p = iso_csv(tmp_path, ["2024-01-01T05:30:00+05:30", "2024-01-02T00:00:00Z"])
    assert run(cat, p, unit=None).entry is not None
    assert cat.read_klines("spot", "1d", "BTCUSDT")["ts"].to_list() == [D0, D0 + timedelta(days=1)]
    mixed = iso_csv(tmp_path, ["2024-01-01T00:00:00Z", "2024-01-02T00:00:00"])
    with pytest.raises(DataError, match="mixes"):
        run(cat, mixed, unit=None, tz="UTC")


def test_wrong_unit_and_fractional_epoch(tmp_path: Path) -> None:
    cat = Catalog(tmp_path / "data", "mydata")
    with pytest.raises(DataError, match="outside"):
        run(cat, ms_csv(tmp_path), unit="us")
    with pytest.raises(DataError, match="outside"):
        run(cat, ms_csv(tmp_path), unit="s")
    frac = write_csv(tmp_path / "f.csv", [day_ms(0) + 0.5, day_ms(1) + 0.0], **bars(2))
    with pytest.raises(DataError, match="fractional"):
        run(cat, frac)
    whole = write_csv(tmp_path / "w.csv", [float(day_ms(0)), float(day_ms(1))], **bars(2))
    assert run(cat, whole).entry is not None


@pytest.mark.parametrize("stamp", ["2024-03-31T02:30:00", "2024-10-27T02:30:00"])
def test_dst_nonexistent_and_ambiguous_raise(tmp_path: Path, stamp: str) -> None:
    cat = Catalog(tmp_path / "data", "mydata")
    p = iso_csv(tmp_path, ["2024-03-30T00:00:00", stamp])
    with pytest.raises(DataError, match=stamp):
        run(cat, p, unit=None, tz="Europe/Berlin")


def test_numeric_without_unit_and_missing_column(tmp_path: Path) -> None:
    cat = Catalog(tmp_path / "data", "mydata")
    with pytest.raises(DataError, match="ts_unit"):
        run(cat, ms_csv(tmp_path), unit=None)
    bad = KlineColumns("time", "o", "h", "l", "nope", "v")
    with pytest.raises(DataError, match="nope"):
        run(cat, ms_csv(tmp_path), cols=bad)


def test_unsupported_extension(tmp_path: Path) -> None:
    p = tmp_path / "x.txt"
    p.write_text("a")
    with pytest.raises(DataError, match="unsupported"):
        run(Catalog(tmp_path / "d", "mydata"), p)


def snapshot(root: Path) -> tuple[bytes | None, list[str]]:
    m = root / "manifest.json"
    files = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
    return (m.read_bytes() if m.exists() else None), files


def mutated(tmp_path: Path, how: str) -> Path:
    ts = [day_ms(i) for i in range(5)]
    b = bars()
    if how == "dup":
        ts[2] = ts[1]
    elif how == "unsorted":
        ts[1], ts[2] = ts[2], ts[1]
    elif how == "high<low":
        b["h"][2] = 80.0
    elif how == "nan":
        b["c"][2] = float("nan")
    return write_csv(tmp_path / f"{how}.csv".replace("<", "_"), ts, **b)


@pytest.mark.parametrize("how", ["dup", "unsorted", "high<low", "nan"])
def test_validation_errors_store_nothing(tmp_path: Path, how: str) -> None:
    root = tmp_path / "data"
    cat = Catalog(root, "mydata")
    assert run(cat, ms_csv(tmp_path)).entry is not None
    before = snapshot(root)
    res = run(cat, mutated(tmp_path, how))
    assert res.entry is None
    assert res.report.errors
    assert snapshot(root) == before


def test_gap_is_stored_and_reported(tmp_path: Path) -> None:
    cat = Catalog(tmp_path / "data", "mydata")
    res = run(cat, ms_csv(tmp_path, skip=(2,)))
    assert res.entry is not None
    assert [g.missing for g in res.report.gaps] == [1]


def funding_csv(tmp_path: Path, mark: bool = False) -> Path:
    ts = [int((D0 + timedelta(hours=8 * i)).timestamp()) for i in range(4)]
    data: dict[str, list[float]] = {"ts": ts, "rate": [0.0001] * 4}  # type: ignore[dict-item]
    if mark:
        data["mark"] = [100.0] * 4
    p = tmp_path / "f.csv"
    pl.DataFrame(data).write_csv(p)
    return p


def test_funding_rate_only_and_mark(tmp_path: Path) -> None:
    cat = Catalog(tmp_path / "data", "mydata")
    res = import_funding(cat, funding_csv(tmp_path), "BTCUSDT", ts_unit="s", now=NOW)
    assert res.entry is not None
    df = cat.read_funding("BTCUSDT")
    assert df["mark_price"].null_count() == 4
    assert df["rate"].to_list() == pytest.approx([0.0001] * 4, abs=1e-12)
    cols = FundingColumns(mark_price="mark")
    res2 = import_funding(
        cat, funding_csv(tmp_path, True), "ETHUSDT", columns=cols, ts_unit="s", now=NOW
    )
    assert res2.entry is not None
    assert cat.read_funding("ETHUSDT")["mark_price"].to_list() == [100.0] * 4


def test_funding_for_spot_symbol_rejected(tmp_path: Path) -> None:
    cat = Catalog(tmp_path / "data", "mydata")
    assert run(cat, ms_csv(tmp_path)).entry is not None  # spot BTCUSDT
    with pytest.raises(DataError, match="perp"):
        import_funding(cat, funding_csv(tmp_path), "BTCUSDT", ts_unit="s", now=NOW)


def test_trades_cast_and_bad_cast(tmp_path: Path) -> None:
    cat = Catalog(tmp_path / "data", "mydata")
    cols = KlineColumns("time", "o", "h", "l", "c", "v", trades="t")
    ok = write_csv(tmp_path / "t.csv", [day_ms(i) for i in range(2)], **bars(2), t=[5, 6])
    assert run(cat, ok, cols=cols).entry is not None
    assert cat.read_klines("spot", "1d", "BTCUSDT")["trades"].to_list() == [5, 6]
    frac = write_csv(tmp_path / "t2.csv", [day_ms(i) for i in range(2)], **bars(2), t=[5.5, 6.0])
    with pytest.raises(DataError):
        run(cat, frac, cols=cols)
    txt = write_csv(tmp_path / "t3.csv", [day_ms(i) for i in range(2)], **bars(2), t=["a", "b"])
    with pytest.raises(DataError):
        run(cat, txt, cols=cols)


def test_imported_data_without_quote_volume_runs_a_backtest(tmp_path: Path) -> None:
    from shutil import copyfile

    from bt.runs.reader import read_run
    from tests.support.make_golden_fixture import FIXTURE_DIR
    from tests.unit.test_backtest import cfg

    root = tmp_path / "data"
    root.mkdir()
    copyfile(FIXTURE_DIR / "instruments.json", root / "instruments.json")
    res = import_klines(
        Catalog(root), ms_csv(tmp_path), "spot", "1d", "AAAUSDT",
        columns=COLS, ts_unit="ms", now=NOW,
    )  # fmt: skip
    assert res.entry is not None
    out = run_backtest(cfg(), data_dir=root, runs_dir=tmp_path / "runs")
    assert read_run(out.run_dir).equity.height == 5


def test_close_time_stamps_are_rejected_as_off_grid(tmp_path: Path) -> None:
    cat = Catalog(tmp_path / "data", "mydata")
    stamps = [f"2024-01-0{d}T23:59:59.999Z" for d in (1, 2, 3)]
    res = run(cat, iso_csv(tmp_path, stamps), unit=None)
    assert res.entry is None
    assert any("off 1d grid" in e for e in res.report.errors)


def test_header_only_csv_says_no_rows(tmp_path: Path) -> None:
    p = tmp_path / "empty.csv"
    p.write_text("time,o,h,l,c,v\n")
    with pytest.raises(DataError, match="no rows"):
        run(Catalog(tmp_path / "data", "mydata"), p, unit=None)


def test_tz_with_offset_timestamps_is_an_error(tmp_path: Path) -> None:
    cat = Catalog(tmp_path / "data", "mydata")
    p = iso_csv(tmp_path, ["2024-01-01T00:00:00Z", "2024-01-02T00:00:00Z"])
    with pytest.raises(DataError, match="remove tz"):
        run(cat, p, unit=None, tz="Asia/Kolkata")
    q = tmp_path / "aware.parquet"
    aware = [D0, D0 + timedelta(days=1)]
    pl.DataFrame({"time": aware, **bars(2)}).write_parquet(q)
    with pytest.raises(DataError, match="remove tz"):
        run(cat, q, unit=None, tz="UTC")
