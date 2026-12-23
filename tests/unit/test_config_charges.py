"""costs.fees / costs.charges in the config (ticket T119)."""

import copy
import pickle
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from bt.cli.main import app
from bt.core.errors import ConfigError
from bt.engine.backtest import run_backtest
from bt.runs.config import (
    RunConfig,
    _charge_origin,  # pyright: ignore[reportPrivateUsage]
    _charge_schedule,  # pyright: ignore[reportPrivateUsage]
    config_to_toml,
    load_config,
    load_config_layers,
)
from bt.runs.fingerprint import DataFingerprint
from bt.runs.packs import load_pack
from bt.runs.writer import run_hash
from tests.support.make_crosscheck_fixture import CROSSCHECK_DIR

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "packs" / "example"
BASE = ["run.strategy=buy_hold", "run.start=2022-01-01", "run.end=2022-02-01"]
_FP = DataFingerprint(files=(), instruments=(), sha256="d" * 64)
CHARGES = '[costs]\nfees = "charges"\n'
FLAT = (
    "[[costs.charges]]\n"
    'name = "flat"\napplies_to = ["spot"]\nside = "both"\non = "per_order"\n'
    "amount = 2.5\neffective_from = 2020-01-01\neffective_to = 2030-12-31\n"
)
BROKERAGE = (
    "[[costs.charges]]\n"
    'name = "brokerage"\napplies_to = ["spot"]\nside = "both"\non = "notional"\n'
    "rate = 0.0005\neffective_from = 2020-01-01\n"
)
# a charges row on the pack's brokerage
STAMP = (
    '[[costs.charges]]\nname = "stamp"\napplies_to = ["spot"]\nside = "both"\non = "charges"\n'
    'of = ["brokerage"]\nrate = 0.01\neffective_from = 2020-01-01\n'
)


def _cfg(tmp_path: Path, text: str, *sets: str) -> RunConfig:
    f = tmp_path / "c.toml"
    f.write_text(text)
    return load_config(f, [*BASE, *sets])


def _pack(tmp_path: Path) -> Path:
    dst = tmp_path / "pack"
    shutil.copytree(FIXTURE, dst)
    return dst


def _reload(tmp_path: Path, cfg: RunConfig) -> RunConfig:
    saved = tmp_path / "saved.toml"
    saved.write_text(config_to_toml(cfg))
    return load_config(saved)


def test_default_is_venue_and_hash_equal_to_empty_charges(tmp_path: Path) -> None:
    plain = load_config(None, BASE)
    assert plain.costs.fees == "venue"
    assert plain.costs.charges == ()
    assert "charges" not in plain.model_dump(mode="json")["costs"]
    assert "charges" not in config_to_toml(plain)
    same = _cfg(tmp_path, "[costs]\ncharges = []\n")
    assert run_hash(same, _FP) == run_hash(plain, _FP)


def test_config_rows_replace_pack_rows_by_name(tmp_path: Path) -> None:
    pack = load_pack(str(_pack(tmp_path)))
    cfg = _cfg(tmp_path, CHARGES + BROKERAGE)
    rows = _charge_schedule(cfg, pack.charges).rows
    assert [(r.name, r.origin) for r in rows] == [("sales_tax", "pack"), ("brokerage", "config")]
    assert [r.rate for r in rows] == pytest.approx([0.18, 0.0005], abs=1e-12)
    # a name the config does not use keeps every pack row (both dated brokerage rows here)
    flat = _cfg(tmp_path, CHARGES + FLAT)
    names = [r.name for r in _charge_schedule(flat, pack.charges).rows]
    assert names == ["brokerage", "brokerage", "sales_tax", "flat"]


def test_origin_is_profile_when_the_profile_layer_set_the_rows(tmp_path: Path) -> None:
    prof = tmp_path / "p.toml"
    prof.write_text(CHARGES + BROKERAGE)
    cfg, src = load_config_layers(None, [*BASE, f"market.profile='{prof}'"])
    assert _charge_origin(src) == "profile"
    pack = load_pack(str(FIXTURE))
    rows = _charge_schedule(cfg, pack.charges, _charge_origin(src)).rows
    assert [(r.name, r.origin) for r in rows] == [("sales_tax", "pack"), ("brokerage", "profile")]
    assert _charge_origin(None) == "config"
    assert _charge_origin({"costs.charges": "set"}) == "config"
    assert _charge_origin({"costs.charges": "config"}) == "config"


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (FLAT, r"need costs\.fees"),
        (CHARGES, "no charge rows"),
        (CHARGES + '[[costs.charges]]\nname = "x"\n', r"charges\[0\] \(x\)"),
        (CHARGES + FLAT + FLAT, r"\(flat\) and .*\(flat\) overlap"),
        (CHARGES + FLAT + STAMP, r"\(stamp\): of names 'brokerage', which is not a row"),
        ('[costs]\nfees = "charges"\ncharges = "x"\n', "array of tables"),
        (CHARGES + FLAT.replace("2030-12-31", '"soon"'), "TOML date"),
        (CHARGES + FLAT.replace("2030-12-31", "2030-12-31T00:00:00"), "TOML date"),
        (CHARGES + FLAT.replace("amount = 2.5", "amount = nan"), r"\(flat\): amount"),
    ],
)
def test_bad_charge_configs_are_config_errors(tmp_path: Path, text: str, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        _cfg(tmp_path, text)


def test_rows_are_saved_hashed_and_round_trip(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, CHARGES + BROKERAGE + FLAT + STAMP)
    assert run_hash(cfg, _FP) != run_hash(load_config(None, BASE), _FP)
    again = _reload(tmp_path, cfg)
    assert again.costs.charges == cfg.costs.charges
    assert config_to_toml(again) == config_to_toml(cfg)
    assert run_hash(again, _FP) == run_hash(cfg, _FP)
    # the JSON dump (research overrides re-validate it) is accepted too, dates as strings
    assert RunConfig.model_validate(cfg.model_dump(mode="json")) == cfg


def test_key_order_does_not_change_the_hash(tmp_path: Path) -> None:
    a = _cfg(tmp_path, CHARGES + FLAT)
    swapped = FLAT.replace('name = "flat"\n', "") + 'name = "flat"\n'
    b = _cfg(tmp_path, CHARGES + swapped)
    assert config_to_toml(a) == config_to_toml(b)
    assert run_hash(a, _FP) == run_hash(b, _FP)


def test_saved_config_with_a_pack_reloads_without_the_pack_rows(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    market = f'[market]\npack = "{pack}"\n'
    only_pack = _cfg(tmp_path, CHARGES + market)  # the pack's rows are enough
    assert _reload(tmp_path, only_pack).costs.fees == "charges"
    cfg = _cfg(tmp_path, CHARGES + STAMP + market)  # `of = brokerage` is answered by the pack
    again = _reload(tmp_path, cfg)  # the pack's rows are unknown now: not an unknown name
    assert again.costs.charges == cfg.costs.charges
    rows = _charge_schedule(again, load_pack(str(pack)).charges).rows
    assert "stamp" in {r.name for r in rows}
    with pytest.raises(ConfigError, match="not a row"):
        _charge_schedule(again, ())  # once the rows are known they are checked


def test_saved_config_with_a_pack_id_still_checks_its_own_rows(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="overlap"):
        _cfg(tmp_path, CHARGES + FLAT + FLAT + '[market]\npack_id = "x"\n')


def test_rows_are_immutable_picklable_and_deep_copyable(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, CHARGES + FLAT)
    row = cfg.costs.charges[0]
    with pytest.raises(TypeError):
        row["name"] = "other"  # type: ignore[index]
    assert isinstance(row["applies_to"], tuple)  # not a mutable list
    for again in (pickle.loads(pickle.dumps(cfg)), copy.deepcopy(cfg)):
        assert again == cfg
        assert again.costs.charges[0]["amount"] == pytest.approx(2.5, abs=1e-12)
    assert cfg.model_dump(mode="json")["costs"]["charges"][0]["applies_to"] == ["spot"]


def test_set_fees_charges_works_with_rows(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    cfg = load_config(None, [*BASE, "costs.fees=charges", f"market.pack='{pack}'"])
    assert cfg.costs.fees == "charges"
    with pytest.raises(ConfigError, match="no charge rows"):
        load_config(None, [*BASE, "costs.fees=charges"])


@pytest.mark.parametrize("command", ["run", "sweep", "gate", "stress"])
def test_runs_refuse_charge_configs(tmp_path: Path, command: str) -> None:
    runs = tmp_path / "runs"
    sets = [
        "run.strategy=ma_cross",
        "run.start=2023-01-01",
        "run.end=2023-12-31",
        'universe.symbols=["BTCUSDT", "ETHUSDT"]',
    ]
    common = ["--data-dir", str(CROSSCHECK_DIR), "--runs-dir", str(runs)]
    pack = _pack(tmp_path)
    (pack / "calendar.toml").unlink()  # the crosscheck data trades every day
    charges = ["--set", "costs.fees=charges", "--set", f"market.pack='{pack}'"]
    charges += ["--set", "run.base_currency=USDT"]  # the fixture pack says USD
    args = [command, *(a for s in sets for a in ("--set", s)), *charges]
    if command in ("sweep", "gate"):
        grid = tmp_path / "grid.toml"
        grid.write_text("[params]\nfast = [10, 20]\nslow = [50, 100]\n")
        args += ["--grid", str(grid)]
    if command == "gate":
        args += ["--prior-trials", "1", "--dataset", "design", "--walk-start", "2023-01-01"]
        args += ["--walk-end", "2023-12-31", "--train-months", "6", "--test-months", "2"]
    if command == "stress":  # replays a stored venue-fee run with the override
        stored = CliRunner().invoke(app, ["run", *(a for s in sets for a in ("--set", s)), *common])
        assert stored.exit_code == 0, stored.output
        args = ["stress", "latest", "--set", "costs.fees=charges"]
    before = sorted(runs.rglob("*"))
    res = CliRunner().invoke(app, [*args, *common])
    assert res.exit_code == 2, res.output
    assert isinstance(res.exception, SystemExit)  # reported, not a traceback
    assert "not supported by runs yet" in " ".join(res.output.split())
    assert sorted(runs.rglob("*")) == before  # nothing written


@pytest.mark.parametrize("empty", [True, False])
def test_run_backtest_refuses_charges_before_reading_data(tmp_path: Path, empty: bool) -> None:
    data = tmp_path / "data"
    if empty:
        data.mkdir()
    cfg = _cfg(tmp_path, CHARGES + FLAT)
    with pytest.raises(ConfigError, match="not supported by runs yet"):
        run_backtest(cfg, data_dir=data, runs_dir=tmp_path / "runs")
    assert not (tmp_path / "runs").exists()
