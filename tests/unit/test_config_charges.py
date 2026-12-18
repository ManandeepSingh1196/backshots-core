"""costs.fees / costs.charges in the config (ticket T116)."""

import shutil
from pathlib import Path

import pytest

from bt.core.errors import ConfigError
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

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "packs" / "example"
BASE = ["run.strategy=buy_hold", "run.start=2022-01-01", "run.end=2022-02-01"]
_FP = DataFingerprint(files=(), instruments=(), sha256="d" * 64)
FLAT = (
    "[[costs.charges]]\n"
    'name = "flat"\napplies_to = ["spot"]\nside = "both"\non = "per_order"\n'
    "amount = 2.5\neffective_from = 2020-01-01\n"
)


def _cfg(tmp_path: Path, text: str, *sets: str) -> RunConfig:
    f = tmp_path / "c.toml"
    f.write_text(text)
    return load_config(f, [*BASE, *sets])


def test_default_is_venue_and_hash_equal_to_empty_charges(tmp_path: Path) -> None:
    plain = load_config(None, BASE)
    assert plain.costs.fees == "venue"
    assert plain.costs.charges == ()
    assert "charges" not in plain.model_dump(mode="json")["costs"]
    assert "charges" not in config_to_toml(plain)
    same = _cfg(tmp_path, "[costs]\ncharges = []\n")
    assert run_hash(same, _FP) == run_hash(plain, _FP)


def test_rows_are_saved_hashed_and_round_trip(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, '[costs]\nfees = "charges"\n' + FLAT)
    assert cfg.costs.charges[0]["name"] == "flat"
    assert run_hash(cfg, _FP) != run_hash(load_config(None, BASE), _FP)
    saved = tmp_path / "saved.toml"
    saved.write_text(config_to_toml(cfg))
    again = load_config(saved)
    assert again.costs.charges == cfg.costs.charges
    assert config_to_toml(again) == config_to_toml(cfg)
    assert run_hash(again, _FP) == run_hash(cfg, _FP)


def test_key_order_does_not_change_the_hash(tmp_path: Path) -> None:
    a = _cfg(tmp_path, '[costs]\nfees = "charges"\n' + FLAT)
    swapped = FLAT.replace('name = "flat"\n', "").replace(
        "amount = 2.5\n", 'amount = 2.5\nname = "flat"\n'
    )
    b = _cfg(tmp_path, '[costs]\nfees = "charges"\n' + swapped)
    assert run_hash(a, _FP) == run_hash(b, _FP)


def test_contradictions_are_config_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"need costs\.fees"):
        _cfg(tmp_path, FLAT)  # rows with the venue fees
    with pytest.raises(ConfigError, match="no charge rows"):
        _cfg(tmp_path, '[costs]\nfees = "charges"\n')
    with pytest.raises(ConfigError, match=r"charges\[0\] \(x\)"):
        _cfg(tmp_path, '[costs]\nfees = "charges"\n[[costs.charges]]\nname = "x"\n')
    with pytest.raises(ConfigError, match="overlap"):
        _cfg(tmp_path, '[costs]\nfees = "charges"\n' + FLAT + FLAT)
    with pytest.raises(ConfigError, match="not a row"):
        _cfg(
            tmp_path,
            '[costs]\nfees = "charges"\n'
            + FLAT
            + '[[costs.charges]]\nname = "t"\napplies_to = ["*"]\nside = "both"\n'
            'on = "charges"\nof = ["nope"]\nrate = 0.1\neffective_from = 2020-01-01\n',
        )


def _pack(tmp_path: Path) -> Path:
    dst = tmp_path / "pack"
    shutil.copytree(FIXTURE, dst)
    return dst


def test_config_rows_replace_pack_rows_by_name(tmp_path: Path) -> None:
    pack = load_pack(str(_pack(tmp_path)))
    cfg = _cfg(
        tmp_path,
        '[costs]\nfees = "charges"\n'
        '[[costs.charges]]\nname = "brokerage"\napplies_to = ["spot"]\nside = "both"\n'
        'on = "notional"\nrate = 0.001\neffective_from = 2020-01-01\n',
    )
    rows = _charge_schedule(cfg, pack.charges).rows
    assert [(r.name, r.origin) for r in rows] == [("sales_tax", "pack"), ("brokerage", "config")]
    assert [r.rate for r in rows] == pytest.approx([0.18, 0.001], abs=1e-12)
    assert [r.index for r in rows] == [0, 1]
    # a name the config does not use keeps every pack row (both dated brokerage rows here)
    none = _cfg(tmp_path, '[costs]\nfees = "charges"\n' + FLAT)
    names = [r.name for r in _charge_schedule(none, pack.charges).rows]
    assert names == ["brokerage", "brokerage", "sales_tax", "flat"]


def test_origin_is_profile_when_the_profile_layer_set_it(tmp_path: Path) -> None:
    prof = tmp_path / "p.toml"
    prof.write_text('[costs]\nfees = "charges"\n' + FLAT)
    cfg, src = load_config_layers(None, [*BASE, f"market.profile='{prof}'"])
    assert src["costs.charges"] == "profile"
    assert _charge_origin(src) == "profile"
    rows = _charge_schedule(cfg, (), _charge_origin(src)).rows
    assert [r.origin for r in rows] == ["profile"]
    assert _charge_origin(None) == "config"
    assert _charge_origin({"costs.charges": "set"}) == "config"


def test_pack_rows_alone_satisfy_fees_charges_and_a_saved_config_reloads(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    f = tmp_path / "c.toml"
    f.write_text(f'[costs]\nfees = "charges"\n[market]\npack = "{pack}"\n')
    cfg = load_config(f, BASE)  # the pack's rows are enough
    saved = tmp_path / "saved.toml"
    saved.write_text(config_to_toml(cfg))
    assert load_config(saved).costs.fees == "charges"  # names the pack by id; rows not needed
    with pytest.raises(ConfigError, match="no charge rows"):
        _cfg(tmp_path, '[costs]\nfees = "charges"\n')


def test_load_pack_refuses_overlapping_rows_in_charges_toml(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    (pack / "charges.toml").write_text(
        (pack / "charges.toml").read_text()
        + '\n[[charges]]\nname = "brokerage"\napplies_to = ["*"]\nside = "buy"\n'
        'on = "notional"\nrate = 0.5\neffective_from = 2024-01-01\nsource = "s"\n'
    )
    from bt.runs.packs import check_pack

    with pytest.raises(ConfigError, match="overlap"):
        load_pack(str(pack))  # load_pack runs the cross-row checks
    assert any("overlap" in p for p in check_pack(pack))


def test_rows_are_read_only_and_picklable(tmp_path: Path) -> None:
    import pickle

    cfg = _cfg(tmp_path, '[costs]\nfees = "charges"\n' + FLAT)
    row = cfg.costs.charges[0]
    with pytest.raises(TypeError):
        row["name"] = "other"  # type: ignore[index]
    assert isinstance(row["applies_to"], tuple)  # not a mutable list
    with pytest.raises(AttributeError):
        row.append = 1  # type: ignore[attr-defined]
    again = pickle.loads(pickle.dumps(cfg))
    assert again == cfg
    assert again.costs.charges[0]["amount"] == pytest.approx(2.5, abs=1e-12)
    assert cfg.model_dump(mode="json")["costs"]["charges"][0]["applies_to"] == ["spot"]


_TAX_ON_PACK = (
    '[[costs.charges]]\nname = "stamp"\napplies_to = ["spot"]\nside = "both"\non = "charges"\n'
    'of = ["brokerage"]\nrate = 0.01\neffective_from = 2020-01-01\n'
)


def test_saved_config_with_rows_that_tax_a_pack_row_reloads(tmp_path: Path) -> None:
    pack = _pack(tmp_path)
    f = tmp_path / "c.toml"
    f.write_text(f'[costs]\nfees = "charges"\n[market]\npack = "{pack}"\n' + _TAX_ON_PACK)
    cfg = load_config(f, BASE)  # `of = brokerage` is answered by the pack
    saved = tmp_path / "saved.toml"
    saved.write_text(config_to_toml(cfg))
    again = load_config(saved)  # the pack's rows are unknown now: not an unknown name
    assert again.costs.charges == cfg.costs.charges
    # with the pack supplied the full schedule resolves it
    rows = _charge_schedule(again, load_pack(str(pack)).charges).rows
    assert "stamp" in {r.name for r in rows}


def test_rows_with_an_unknown_name_and_no_pack_are_still_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not a row"):
        _cfg(tmp_path, '[costs]\nfees = "charges"\n' + FLAT + _TAX_ON_PACK)
