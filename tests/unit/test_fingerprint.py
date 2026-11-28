"""Tests for bt.runs.fingerprint on the golden_m2 fixture."""

import json
import pickle
import shutil
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from bt.core.errors import DataError, InvariantError, TimezoneError
from bt.core.types import Instrument, InstrumentKind
from bt.data.catalog import Catalog, ManifestEntry
from bt.data.feed import ParquetFeed
from bt.data.validate import FUNDING_SCHEMA, KLINE_SCHEMA
from bt.runs.fingerprint import (
    canonical_json,
    data_fingerprint,
    funding_gaps,
    window_coverage,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "golden_m2"
SHA_A = "9e3b517c3d5c4071da7ef1f9a2420e1ce6a0528e7e3ff22d68c95b540054b126"
SHA_B = "0632efa4ef62e9717a8a9d3d6c319b20385481ad4d25e5187c06393ca94fda3d"


def D(day: int) -> datetime:  # noqa: N802
    return datetime(2024, 1, day, tzinfo=UTC)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    dest = tmp_path / "cat"
    shutil.copytree(FIXTURE, dest)
    return dest


def insts(cat: Catalog) -> list[Instrument]:
    items, _ = cat.read_instruments()
    return items


def test_fingerprint_files_and_order(root: Path) -> None:
    cat = Catalog(root)
    a, b = insts(cat)
    fp = data_fingerprint(cat, [a, b], "spot", "1d")
    assert [f.path for f in fp.files] == [
        "binance/spot/klines/1d/AAAUSDT.parquet",
        "binance/spot/klines/1d/BBBUSDT.parquet",
    ]
    assert [f.sha256 for f in fp.files] == [SHA_A, SHA_B]
    assert [f.rows for f in fp.files] == [5, 4]
    assert len(fp.sha256) == 64
    assert fp.sha256 == fp.sha256.lower()
    int(fp.sha256, 16)
    assert data_fingerprint(cat, [b, a], "spot", "1d") == fp
    assert data_fingerprint(cat, [a, b], "spot", "1d") == fp


def test_ingested_at_does_not_change_hash(root: Path) -> None:
    cat = Catalog(root)
    a, b = insts(cat)
    before = data_fingerprint(cat, [a, b], "spot", "1d")
    mp = root / "manifest.json"
    doc = json.loads(mp.read_text())
    for e in doc["files"].values():
        e["ingested_at"] = "2025-05-05T00:00:00+00:00"
        e["sources"] = ["other"]
    mp.write_text(json.dumps(doc))
    assert data_fingerprint(cat, [a, b], "spot", "1d").sha256 == before.sha256


def test_fee_change_changes_hash(root: Path) -> None:
    cat = Catalog(root)
    a, b = insts(cat)
    base = data_fingerprint(cat, [a, b], "spot", "1d")
    other = data_fingerprint(cat, [a, replace(b, taker_fee=0.002)], "spot", "1d")
    assert other.sha256 != base.sha256


def test_modified_file_raises(root: Path) -> None:
    cat = Catalog(root)
    a, b = insts(cat)
    with (root / "binance/spot/klines/1d/AAAUSDT.parquet").open("ab") as f:
        f.write(b"\0")
    with pytest.raises(DataError, match="changed since ingest"):
        data_fingerprint(cat, [a, b], "spot", "1d")


def test_missing_manifest_entry_raises(root: Path) -> None:
    cat = Catalog(root)
    a, b = insts(cat)
    mp = root / "manifest.json"
    doc = json.loads(mp.read_text())
    del doc["files"]["binance/spot/klines/1d/AAAUSDT.parquet"]
    mp.write_text(json.dumps(doc))
    with pytest.raises(DataError, match="not in manifest"):
        data_fingerprint(cat, [a, b], "spot", "1d")


def test_missing_file_empty_and_duplicate(root: Path) -> None:
    cat = Catalog(root)
    a, b = insts(cat)
    with pytest.raises(DataError):
        data_fingerprint(cat, [], "spot", "1d")
    with pytest.raises(DataError):
        data_fingerprint(cat, [a, a], "spot", "1d")
    (root / "binance/spot/klines/1d/BBBUSDT.parquet").unlink()
    with pytest.raises(DataError):
        data_fingerprint(cat, [a, b], "spot", "1d")


def test_canonical_json() -> None:
    assert canonical_json({"b": 1, "a": [1.5, "x"]}) == '{"a":[1.5,"x"],"b":1}'
    with pytest.raises(InvariantError):
        canonical_json({"x": float("nan")})


def test_coverage_full_window() -> None:
    cat = Catalog(FIXTURE)
    a, b = insts(cat)
    cov = window_coverage(cat, [b, a], "spot", "1d", D(1), D(6))
    assert [c.symbol for c in cov] == ["AAAUSDT", "BBBUSDT"]
    assert (cov[0].bars, cov[0].missing) == (5, 0)
    assert (cov[1].bars, cov[1].missing) == (4, 1)
    assert (cov[1].first_ts, cov[1].last_ts) == (D(1), D(5))


def test_coverage_sub_windows() -> None:
    cat = Catalog(FIXTURE)
    a, b = insts(cat)
    cov = window_coverage(cat, [a, b], "spot", "1d", D(2), D(4))
    assert [(c.bars, c.missing) for c in cov] == [
        (2, 0),
        (1, 0),
    ]  # BBB's only bar is d2: no gap before or after it
    cov = window_coverage(cat, [a, b], "spot", "1d", D(3), D(4))
    assert (cov[1].bars, cov[1].missing, cov[1].first_ts, cov[1].last_ts) == (0, 0, None, None)


def test_coverage_bad_window() -> None:
    cat = Catalog(FIXTURE)
    a, _ = insts(cat)
    with pytest.raises(DataError):
        window_coverage(cat, [a], "spot", "1d", D(3), D(3))


def test_coverage_matches_feed_steps() -> None:
    cat = Catalog(FIXTURE)
    a, b = insts(cat)
    steps = list(ParquetFeed(cat, [a, b], "1d", D(1), D(6)).steps())
    cov = window_coverage(cat, [a, b], "spot", "1d", D(1), D(6))
    assert len(steps) == 5
    assert all(c.bars + c.missing == len(steps) for c in cov)


def test_pickle_roundtrip() -> None:
    cat = Catalog(FIXTURE)
    a, b = insts(cat)
    fp = data_fingerprint(cat, [a, b], "spot", "1d")
    cov = window_coverage(cat, [a, b], "spot", "1d", D(1), D(6))
    for x in (fp, fp.files[0], cov[0]):
        assert pickle.loads(pickle.dumps(x)) == x


SPOT_SHA = "05fd098994d2151989d7e5c60ad8092230671d3102db0ba484a04c81451f33d0"  # before T049
T0 = datetime(2024, 3, 10, tzinfo=UTC)


def test_spot_sha256_unchanged_on_golden_m2(root: Path) -> None:
    cat = Catalog(root)
    assert data_fingerprint(cat, insts(cat), "spot", "1d").sha256 == SPOT_SHA


def _perp(venue: str) -> Instrument:
    return Instrument(
        f"{venue}-PERP",
        venue,
        InstrumentKind.PERP,
        venue[:3],
        "USDT",
        0.0,
        0.001,
        0.0,
        0.01,
        0.0004,
        0.0002,
        20.0,
        0.025,
    )


def _bars(days: int) -> pl.DataFrame:
    n = days
    return pl.DataFrame(
        {
            "ts": [D(1 + i) for i in range(n)],
            "open": [100.0] * n,
            "high": [101.0] * n,
            "low": [99.0] * n,
            "close": [100.0] * n,
            "volume": [10.0] * n,
            "quote_volume": [1000.0] * n,
            "trades": [5] * n,
        },
        schema=dict(KLINE_SCHEMA),
    )


def _funding(times: list[datetime]) -> pl.DataFrame:
    n = len(times)
    return pl.DataFrame(
        {"ts": times, "rate": [0.0001] * n, "mark_price": [100.0] * n},
        schema=dict(FUNDING_SCHEMA),
    )


def _every8h(first: datetime, n: int, skip: tuple[int, ...] = ()) -> list[datetime]:
    return [first + timedelta(hours=8 * i) for i in range(n) if i not in skip]


@pytest.fixture
def perp_cat(tmp_path: Path) -> Catalog:
    cat = Catalog(tmp_path / "perp")
    aaa, bbb = _perp("AAAUSDT"), _perp("BBBUSDT")
    cat.write_klines("perp", "1d", "AAAUSDT", _bars(5), (), {}, T0)
    cat.write_klines("perp", "1d", "BBBUSDT", _bars(5), (), {}, T0)
    cat.write_funding("AAAUSDT", _funding(_every8h(D(1), 15, skip=(6,))), (), {}, T0)
    cat.write_funding("BBBUSDT", _funding(_every8h(D(1), 15)), (), {}, T0)
    cat.write_instruments([aaa, bbb], T0)
    return cat


def test_perp_fingerprint_covers_klines_and_funding(perp_cat: Catalog) -> None:
    a, b = insts(perp_cat)
    fp = data_fingerprint(perp_cat, [a, b], "perp", "1d")
    assert [f.path for f in fp.files] == [
        "binance/perp/funding/AAAUSDT.parquet",
        "binance/perp/funding/BBBUSDT.parquet",
        "binance/perp/klines/1d/AAAUSDT.parquet",
        "binance/perp/klines/1d/BBBUSDT.parquet",
    ]


def test_perp_funding_edit_raises(perp_cat: Catalog) -> None:
    a, b = insts(perp_cat)
    path = perp_cat.funding_path("AAAUSDT")
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(DataError, match="funding/AAAUSDT"):
        data_fingerprint(perp_cat, [a, b], "perp", "1d")


def test_spot_benchmark_on_perp_run_hashes_spot_path(perp_cat: Catalog) -> None:
    a, _ = insts(perp_cat)
    btc = Instrument(
        "BTCUSDT",
        "BTCUSDT",
        InstrumentKind.SPOT,
        "BTC",
        "USDT",
        0.0,
        0.001,
        0.0,
        0.01,
        0.001,
        0.001,
        1.0,
    )
    perp_cat.write_klines("spot", "1d", "BTCUSDT", _bars(5), (), {}, T0)
    fp = data_fingerprint(perp_cat, [a, btc], "perp", "1d")
    paths = [f.path for f in fp.files]
    assert "binance/spot/klines/1d/BTCUSDT.parquet" in paths
    assert "binance/perp/klines/1d/BTCUSDT.parquet" not in paths
    assert "binance/perp/klines/1d/AAAUSDT.parquet" in paths


def test_funding_gaps_inner_and_spot(perp_cat: Catalog, root: Path) -> None:
    a, b = insts(perp_cat)
    out = funding_gaps(perp_cat, [a, b], D(1), D(6))
    assert out == (("AAAUSDT-PERP", 1),)
    spot_cat = Catalog(root)
    assert funding_gaps(spot_cat, insts(spot_cat), D(1), D(6)) == ()


def _single(tmp_path: Path, times: list[datetime]) -> tuple[Catalog, Instrument]:
    cat = Catalog(tmp_path / "one")
    cat.write_funding("AAAUSDT", _funding(times), (), {}, T0)
    return cat, _perp("AAAUSDT")


def test_funding_gaps_head(tmp_path: Path) -> None:
    cat, a = _single(
        tmp_path,
        _every8h(
            D(
                1,
            )
            + timedelta(hours=16),
            6,
        ),
    )
    assert funding_gaps(cat, [a], D(1), D(3)) == (("AAAUSDT-PERP", 2),)


def test_funding_gaps_tail(tmp_path: Path) -> None:
    # window of 2 days: events end at end - 24h -> tail 3 - 1 = 2
    cat, a = _single(tmp_path, _every8h(D(1), 4))  # last event D(2)
    assert funding_gaps(cat, [a], D(1), D(3)) == (("AAAUSDT-PERP", 2),)
    # last event at end - 8h -> tail 0
    cat2, a2 = _single(tmp_path / "x", _every8h(D(1), 6))  # last event D(2) + 16h
    assert funding_gaps(cat2, [a2], D(1), D(3)) == ()


def test_funding_gaps_no_events_in_window(tmp_path: Path) -> None:
    cat, a = _single(tmp_path, _every8h(D(10), 4))
    assert funding_gaps(cat, [a], D(1), D(2)) == (("AAAUSDT-PERP", 3),)


def test_funding_gaps_invalid_data_raises(tmp_path: Path) -> None:
    cat = Catalog(tmp_path / "bad")
    times = _every8h(D(1), 4)
    path = cat.funding_path("AAAUSDT")
    path.parent.mkdir(parents=True)
    _funding([times[0], times[2], times[1], times[3]]).write_parquet(path)
    with pytest.raises(DataError, match="funding data invalid"):
        funding_gaps(cat, [_perp("AAAUSDT")], D(1), D(3))


def _metrics(oi: float) -> pl.DataFrame:
    stamps = [D(1) + timedelta(minutes=5 * i) for i in range(4)]
    return pl.DataFrame(
        {"ts": stamps, "open_interest": [oi] * 4, "open_interest_value": [oi * 2] * 4},
        schema={
            "ts": pl.Datetime("us", "UTC"),
            "open_interest": pl.Float64(),
            "open_interest_value": pl.Float64(),
        },
    )


def test_signal_metrics_file_changes_the_fingerprint(tmp_path: Path) -> None:
    cat = Catalog(tmp_path)
    kl = pl.DataFrame(
        {
            "ts": [D(1), D(2)],
            "open": [10.0, 11.0],
            "high": [12.0, 12.0],
            "low": [9.0, 9.0],
            "close": [11.0, 11.5],
            "volume": [1.0, 1.0],
            "quote_volume": [10.0, 10.0],
            "trades": [1, 1],
        },
        schema=dict(KLINE_SCHEMA),
    )
    fund = pl.DataFrame(
        {"ts": [D(1)], "rate": [0.0001], "mark_price": [None]}, schema=dict(FUNDING_SCHEMA)
    )
    cat.write_klines("perp", "1d", "AAAUSDT", kl, (), {}, D(3))
    cat.write_funding("AAAUSDT", fund, (), {}, D(3))
    sig = Instrument(
        "AAAUSDT-PERP", "AAAUSDT", InstrumentKind.PERP, "AAA", "USDT", 0.001, 0.001, 5.0, 0.01,
        0.001, 0.001, 5.0,
    )  # fmt: skip

    def write(oi: float) -> None:
        df = _metrics(oi)
        entry = ManifestEntry("", (), {}, 0, df["ts"][0], df["ts"][-1], D(3), "")
        cat.write_metrics("AAAUSDT", df, entry)

    none = data_fingerprint(cat, [sig], "perp", "1d")
    assert not any("metrics" in f.path for f in none.files)
    write(100.0)
    one = data_fingerprint(cat, [sig], "perp", "1d")
    assert "binance/perp/metrics/AAAUSDT.parquet" in [f.path for f in one.files]
    assert one.sha256 != none.sha256
    write(200.0)
    two = data_fingerprint(cat, [sig], "perp", "1d")
    assert two.sha256 not in (none.sha256, one.sha256)


def test_epoch_us_rejects_null_ts_in_a_utc_column() -> None:
    from bt.runs.fingerprint import _epoch_us  # pyright: ignore[reportPrivateUsage]

    ts = pl.Series("ts", [datetime(2024, 1, 1, tzinfo=UTC), None], dtype=pl.Datetime("us", "UTC"))
    with pytest.raises(TimezoneError):
        _epoch_us(ts)
