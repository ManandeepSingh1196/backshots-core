"""User profiles (ticket T114)."""

from pathlib import Path

import pytest

from bt.core.errors import ConfigError
from bt.runs.config import config_to_toml, load_config, load_config_layers
from bt.runs.fingerprint import DataFingerprint
from bt.runs.profile import PROFILE_KEYS, load_profile
from bt.runs.writer import run_hash

_FP = DataFingerprint(files=(), instruments=(), sha256="d" * 64)
BASE = ["run.strategy=buy_hold", "run.start=2022-01-01", "run.end=2022-02-01"]


def _write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text)
    return p


def test_profile_and_config_layers(tmp_path: Path) -> None:
    prof = _write(
        tmp_path,
        "p.toml",
        "[run]\ninitial_equity = 5000\n[costs.slippage]\nmodel = 'fixed_bps'\nbps = 7\n",
    )
    cfg_file = _write(
        tmp_path, "c.toml", f"[run]\ninitial_equity = 9000\n[market]\nprofile = '{prof}'\n"
    )
    cfg, src = load_config_layers(cfg_file, BASE)
    assert cfg.run.initial_equity == pytest.approx(9000, abs=1e-9)
    assert src["run.initial_equity"] == "config"
    assert src["costs.slippage"] == "profile"
    assert cfg.market.profile is None


def test_precedence_chain(tmp_path: Path) -> None:
    prof = _write(tmp_path, "p.toml", "[engine]\norder_ttl_bars = 3\n")
    f = _write(tmp_path, "c.toml", "[engine]\norder_ttl_bars = 4\n")
    pack = {"engine": {"order_ttl_bars": 2}}
    ov = [*BASE, f"market.profile='{prof}'"]
    _, src = load_config_layers(f, ov, pack=pack)
    assert src["engine.order_ttl_bars"] == "config"
    cfg, src = load_config_layers(f, [*ov, "engine.order_ttl_bars=5"], pack=pack)
    assert (cfg.engine.order_ttl_bars, src["engine.order_ttl_bars"]) == (5, "set")
    cfg, src = load_config_layers(None, ov, pack=pack)
    assert (cfg.engine.order_ttl_bars, src["engine.order_ttl_bars"]) == (3, "profile")
    cfg, src = load_config_layers(None, BASE, pack=pack)
    assert (cfg.engine.order_ttl_bars, src["engine.order_ttl_bars"]) == (2, "pack")


@pytest.mark.parametrize(
    ("text", "needle"),
    [
        ("[run]\nstrategy = 'x'\n", "run.strategy is not a user setting"),
        ("[universe]\nkind = 'spot'\n", "universe.kind is not a user setting"),
        ("[market]\nprofile = 'x'\n", "market.profile is not a user setting"),
        ("[run\n", "bad TOML"),
    ],
)
def test_bad_profile(tmp_path: Path, text: str, needle: str) -> None:
    p = _write(tmp_path, "p.toml", text)
    with pytest.raises(ConfigError, match=needle) as e:
        load_profile(p)
    assert str(p) in str(e.value)


def test_missing_profile(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"p\.toml"):
        load_config(None, [*BASE, f"market.profile='{tmp_path / 'p.toml'}'"])


def test_allowlist_documented() -> None:
    assert "costs" in PROFILE_KEYS
    assert "run.report_fx" in PROFILE_KEYS


def test_not_saved_and_hash_equal(tmp_path: Path) -> None:
    prof = _write(
        tmp_path,
        "p.toml",
        "[run]\ninitial_equity = 5000\n[costs.slippage]\nmodel='fixed_bps'\nbps = 7\n",
    )
    with_p = load_config(None, [*BASE, f"market.profile='{prof}'"])
    direct = load_config(
        None, [*BASE, "run.initial_equity=5000", "costs.slippage={model='fixed_bps',bps=7}"]
    )
    assert "profile" not in config_to_toml(with_p)
    assert run_hash(with_p, _FP) == run_hash(direct, _FP)


def test_hash_without_profile_unchanged() -> None:
    cfg = load_config(None, BASE)
    assert "market" not in config_to_toml(cfg)


def test_empty_disallowed_table_sets_nothing(tmp_path: Path) -> None:
    p = tmp_path / "profile.toml"
    p.write_text("[run]\n[universe]\n[market.calendar]\n[costs]\nx = {}\n", encoding="utf-8")
    assert load_profile(p) == {}
    cfg = load_config(None, [*BASE, f"market.profile='{p}'"])
    assert cfg.market.calendar is None


def test_deeply_nested_profile_is_a_config_error(tmp_path: Path) -> None:
    p = tmp_path / "deep.toml"
    p.write_text("[engine]\nx = " + "[" * 5000 + "]" * 5000 + "\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"deep\.toml"):
        load_profile(p)
    c = tmp_path / "deepc.toml"
    c.write_text("x = " + "[" * 5000 + "]" * 5000 + "\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"deepc\.toml"):
        load_config(c)


def test_home_path_in_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "me.toml").write_text("[run]\ninitial_equity = 4321\n", encoding="utf-8")
    cfg = load_config(None, [*BASE, "market.profile=~/me.toml"])
    assert cfg.run.initial_equity == pytest.approx(4321.0, abs=1e-9)


def test_deep_table_header_is_a_config_error(tmp_path: Path) -> None:
    p = tmp_path / "deep.toml"
    p.write_text("[engine." + ".".join(["a"] * 3000) + "]\nx = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"deep\.toml"):
        load_profile(p)


def test_big_int_in_profile_is_a_config_error(tmp_path: Path) -> None:
    p = _write(tmp_path, "big.toml", "[engine]\norder_ttl_bars = " + "9" * 5000 + "\n")
    with pytest.raises(ConfigError, match=r"bad TOML in profile .*big\.toml"):
        load_profile(p)


def test_undecodable_profile_is_still_cannot_read(tmp_path: Path) -> None:
    p = tmp_path / "bin.toml"
    p.write_bytes(b"\xff\xfe")
    with pytest.raises(ConfigError, match="cannot read profile"):
        load_profile(p)


def test_very_long_key_in_profile_is_a_config_error(tmp_path: Path) -> None:
    p = _write(tmp_path, "long.toml", "[costs." + ".".join(["a"] * 995) + "]\nx = 1\n")
    with pytest.raises(ConfigError, match="nested too deeply"):
        load_config(None, [*BASE, f"market.profile='{p}'"])
