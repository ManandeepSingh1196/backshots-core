"""Config layers with provenance (ticket T112)."""

from pathlib import Path
from types import MappingProxyType

import pytest

from bt.core.errors import ConfigError
from bt.runs.config import (
    _SUBTABLES,  # pyright: ignore[reportPrivateUsage]
    config_to_toml,
    load_config,
    load_config_layers,
)

BASE = ["run.strategy=buy_hold", "run.start=2022-01-01", "run.end=2022-02-01"]


def test_four_layers_overlap_by_hand(tmp_path: Path) -> None:
    f = tmp_path / "c.toml"
    f.write_text("[run]\nstart = 2022-01-01\nseed = 3\n[engine]\norder_ttl_bars = 5\n")
    cfg, src = load_config_layers(
        f,
        ["run.strategy=buy_hold", "engine.order_ttl_bars=9"],
        pack={"run": {"seed": 1, "timeframe": "1h"}, "engine": {"rebalance_band": 0.1}},
        profile={"run": {"seed": 2, "end": "2022-02-01"}, "engine": {"rebalance_band": 0.2}},
    )
    assert (cfg.run.seed, cfg.run.timeframe) == (3, "1h")
    assert cfg.engine.rebalance_band == pytest.approx(0.2, rel=0, abs=1e-12)
    assert cfg.engine.order_ttl_bars == 9
    assert src["run.seed"] == "config"  # pack 1 < profile 2 < file 3
    assert src["run.timeframe"] == "pack"
    assert src["run.end"] == "profile"
    assert src["run.start"] == "config"
    assert src["run.strategy"] == "set"
    assert src["engine.rebalance_band"] == "profile"
    assert src["engine.order_ttl_bars"] == "set"
    assert src["engine.perp_leverage"] == "default"
    assert src["research.gate.min_oos_sharpe"] == "default"


def test_deep_merge_and_replace_rules() -> None:
    # tables merge key by key; a list or scalar replaces what was there, as in `--set`
    cfg, src = load_config_layers(
        None,
        BASE,
        pack={
            "costs": {"tax": {"model": "per_disposal", "rate": 0.3}},
            "universe": {"symbols": ["AAAUSDT"]},
        },
        profile={
            "costs": {"tax": {"surcharge": 0.1}},
            "universe": {"symbols": ["BBBUSDT", "CCCUSDT"]},
        },
    )
    assert cfg.costs.tax.model == "per_disposal"
    assert cfg.costs.tax.rate == pytest.approx(0.3, abs=1e-12)
    assert cfg.costs.tax.surcharge == pytest.approx(0.1, abs=1e-12)
    assert cfg.universe.symbols == ("BBBUSDT", "CCCUSDT")
    assert src["costs.tax"] == "profile"  # inline table: one leaf, last layer to touch it
    assert src["universe.symbols"] == "profile"
    # a scalar set over a table is an error, as for --set
    with pytest.raises(ConfigError):
        load_config_layers(
            None, [*BASE, "costs.tax.rate.x=1"], pack={"costs": {"tax": {"rate": 1}}}
        )


def test_layers_are_not_mutated() -> None:
    pack = {"run": {"seed": 1}}
    load_config_layers(None, [*BASE, "run.seed=2"], pack=pack)
    assert pack == {"run": {"seed": 1}}


def test_load_config_unchanged(tmp_path: Path) -> None:
    f = tmp_path / "c.toml"
    f.write_text("[run]\nstrategy = 'buy_hold'\nstart = 2022-01-01\nend = 2022-02-01\n")
    assert config_to_toml(load_config(f, ["run.seed=4"])) == config_to_toml(
        load_config_layers(f, ["run.seed=4"])[0]
    )
    with pytest.raises(ConfigError, match="config not found"):
        load_config(tmp_path / "nope.toml")
    with pytest.raises(ConfigError, match="no '='"):
        load_config(None, ["bad"])


def test_every_saved_key_has_a_source() -> None:
    _, src = load_config_layers(None, BASE)
    assert set(src.values()) <= {"default", "set"}
    assert "run.seed" in src
    assert "research.regimes" in src
    assert len(src) == len(set(src))


def test_table_valued_set_replaces_earlier_provenance() -> None:
    _, src = load_config_layers(
        None,
        [*BASE, "engine={order_ttl_bars=3}"],
        pack={"engine": {"rebalance_band": 0.1}},
        profile={"engine": {"perp_leverage": 3.0}},
    )
    assert src["engine.order_ttl_bars"] == "set"
    assert src["engine.rebalance_band"] == "default"  # the table was replaced
    assert src["engine.perp_leverage"] == "default"


def test_later_scalar_over_table_replaces_then_validates() -> None:
    # profile replaces the pack's table with a scalar: the merge is TOML-like, validation decides
    with pytest.raises(ConfigError):
        load_config_layers(
            None, BASE, pack={"engine": {"order_ttl_bars": 2}}, profile={"engine": 5}
        )
    cfg, src = load_config_layers(
        None,
        BASE,
        pack={"universe": {"symbols": ["AAAUSDT"]}},
        profile={"universe": {"symbols": ["BBBUSDT"]}},
    )
    assert cfg.universe.symbols == ("BBBUSDT",)
    assert src["universe.symbols"] == "profile"


def test_subtables_match_config_to_toml_headers() -> None:
    cfg, _ = load_config_layers(
        None, [*BASE, 'market.calendar={tz="UTC",sessions=["09:00-17:00"]}']
    )
    headers = {
        tuple(line[1:-1].split("."))
        for line in config_to_toml(cfg).splitlines()
        if line.startswith("[") and line.count(".") == 1
    }
    assert headers == _SUBTABLES


def test_mapping_layers_get_provenance() -> None:
    pack = MappingProxyType({"run": MappingProxyType({"seed": 1})})
    _, src = load_config_layers(
        None, ["run.strategy=buy_hold", "run.start=2022-01-01", "run.end=2022-02-01"], pack=pack
    )
    assert src["run.seed"] == "pack"
