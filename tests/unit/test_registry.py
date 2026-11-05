import sys
import textwrap
from pathlib import Path

import pytest
from pydantic import BaseModel

from bt.core.errors import StrategyError
from bt.core.types import Instrument
from bt.strategy import registry
from bt.strategy.base import Intent, NoAction, Strategy
from bt.strategy.context import Context
from bt.strategy.registry import (
    build_params,
    get_strategy,
    list_strategies,
    load_strategy_sources,
    loaded_strategy_files,
    register,
)
from tests.support.examples import EXAMPLES_PREFIX


class Hold(Strategy):
    class Params(BaseModel):
        lookback: int = 20
        vol_target: float = 0.25

    def on_bar(self, ctx: Context) -> Intent:
        return NoAction()


class Hold2(Hold):
    pass


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(registry, "_REGISTRY", {})
    monkeypatch.setattr(registry, "_LOADED", {})
    monkeypatch.chdir(tmp_path)


def test_register_and_lookup() -> None:
    assert register("hold")(Hold) is Hold
    assert get_strategy("hold") is Hold
    assert ("hold", Hold) in _list_no_discover()


def _list_no_discover() -> list[tuple[str, type[Strategy]]]:
    return sorted(registry._REGISTRY.items())  # pyright: ignore[reportPrivateUsage]


def test_list_strategies_includes_registered() -> None:
    register("hold")(Hold)
    assert list_strategies() == [("hold", Hold)]


@pytest.mark.parametrize("bad", ["Hold", "1x", "a" * 33, "bt", "", "a-b"])
def test_bad_names(bad: str) -> None:
    with pytest.raises(StrategyError):
        register(bad)(Hold)


@pytest.mark.parametrize("good", ["a" * 32, "bt2"])
def test_good_names(good: str) -> None:
    assert register(good)(Hold) is Hold


def test_required_param_rejected() -> None:
    class Req(Strategy):
        class Params(BaseModel):
            x: int

        def on_bar(self, ctx: Context) -> Intent:
            return NoAction()

    with pytest.raises(StrategyError):
        register("req")(Req)


def test_non_strategy_rejected() -> None:
    class NotOne:
        pass

    with pytest.raises(StrategyError):
        register("nope")(NotOne)  # type: ignore[arg-type]
    with pytest.raises(StrategyError):
        register("base")(Strategy)  # type: ignore[type-abstract]


def test_name_collision_and_reregister() -> None:
    register("hold")(Hold)
    with pytest.raises(StrategyError, match="Hold2"):
        register("hold")(Hold2)
    register("hold")(Hold)
    assert {"hold": Hold} == registry._REGISTRY  # pyright: ignore[reportPrivateUsage]


ALPHA = """
    from pydantic import BaseModel
    from bt.strategy.base import NoAction, Strategy
    from bt.strategy.registry import register

    @register("alpha")
    class Alpha(Strategy):
        class Params(BaseModel):
            pass

        def on_bar(self, ctx):
            return NoAction()
"""


def test_get_strategy_missing() -> None:
    register("hold")(Hold)
    with pytest.raises(StrategyError, match="hold"):
        get_strategy("missing")


def test_build_params() -> None:
    p = build_params(Hold, {"lookback": 60})
    assert isinstance(p, Hold.Params)
    assert p.lookback == 60  # type: ignore[attr-defined]
    assert p.vol_target == pytest.approx(0.25, abs=1e-12)  # type: ignore[attr-defined]
    assert build_params(Hold, {}) == Hold.Params()
    with pytest.raises(StrategyError, match="lokback"):
        build_params(Hold, {"lokback": 60})
    with pytest.raises(StrategyError):
        build_params(Hold, {"lookback": "abc"})


def test_instrument_import_unused() -> None:
    assert Instrument is not None


def test_leak_check_helper() -> None:
    from tests.conftest import leaked_strategies

    main_cls = type("Stray", (), {"__module__": "__main__"})
    real_cls = type("BuyHold", (), {"__module__": f"{EXAMPLES_PREFIX}.buy_hold"})
    assert leaked_strategies({"stray": main_cls}) == ["stray"]
    assert leaked_strategies({"buy_hold": real_cls}) == []
    assert leaked_strategies({"test_buy_once": main_cls}) == []


def _alpha(name: str = "alpha", cls: str = "Alpha") -> str:
    return textwrap.dedent(ALPHA).replace('"alpha"', f'"{name}"').replace("Alpha", cls)


def _dir(tmp_path: Path, name: str, files: dict[str, str]) -> Path:
    d = tmp_path / name
    d.mkdir()
    for fname, body in files.items():
        (d / fname).write_text(body)
    return d


def test_directory_source_skips_private_and_keeps_sys_path(tmp_path: Path) -> None:
    d = _dir(
        tmp_path,
        "user",
        {"alpha.py": _alpha(), "_private.py": "raise RuntimeError('private imported')\n"},
    )
    before = list(sys.path)
    assert [n for n, _ in list_strategies([str(d)])] == ["alpha"]
    assert sys.path == before
    assert not any(m.startswith("bt_user_") and m.endswith("._private") for m in sys.modules)


def test_file_source(tmp_path: Path) -> None:
    d = _dir(tmp_path, "user", {"alpha.py": _alpha(), "beta.py": _alpha("beta", "Beta")})
    assert [n for n, _ in list_strategies([str(d / "alpha.py")])] == ["alpha"]


def test_dotted_module_and_package_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    site = _dir(tmp_path, "site", {})  # not the cwd, so the package name is not an existing dir
    pkg = _dir(site, "mypkg_t079", {"__init__.py": "", "one.py": _alpha("one", "One")})
    (pkg / "_hidden.py").write_text("raise RuntimeError('hidden')\n")
    (site / "solo_t079.py").write_text(_alpha("solo", "Solo"))
    monkeypatch.syspath_prepend(str(site))  # pyright: ignore[reportUnknownMemberType]
    monkeypatch.delitem(sys.modules, "mypkg_t079", raising=False)
    monkeypatch.delitem(sys.modules, "mypkg_t079.one", raising=False)
    monkeypatch.delitem(sys.modules, "solo_t079", raising=False)
    assert [n for n, _ in list_strategies(["solo_t079"])] == ["solo"]
    assert [n for n, _ in list_strategies(["mypkg_t079"])] == ["one", "solo"]
    modules = {
        m for m, _, _ in loaded_strategy_files(["mypkg_t079"]) if not m.startswith("bt.examples")
    }
    assert modules == {"mypkg_t079", "mypkg_t079.one"}


def test_reload_is_noop_and_conflict_raises(tmp_path: Path) -> None:
    d1 = _dir(tmp_path, "u1", {"alpha.py": _alpha()})
    d2 = _dir(tmp_path, "u2", {"alpha.py": _alpha()})
    load_strategy_sources([str(d1)])
    load_strategy_sources([str(d1)])
    assert [n for n, _ in list_strategies([str(d1)])] == ["alpha"]
    with pytest.raises(StrategyError, match="alpha"):
        load_strategy_sources([str(d2)])


def test_missing_and_bad_sources(tmp_path: Path) -> None:
    missing = tmp_path / "nowhere"
    with pytest.raises(StrategyError, match="nowhere"):
        load_strategy_sources([str(missing)])
    with pytest.raises(StrategyError, match="not_a_module"):
        load_strategy_sources(["not_a_module_t079"])
    with pytest.raises(StrategyError, match="invalid strategy source"):
        load_strategy_sources(["bad name!"])
    load_strategy_sources([])  # no ./strategies and no importable package: no error


def test_import_failure_names_file(tmp_path: Path) -> None:
    d = _dir(tmp_path, "user", {"broken.py": "raise RuntimeError('boom')\n"})
    with pytest.raises(StrategyError, match=r"broken\.py"):
        load_strategy_sources([str(d)])


def test_default_source_is_cwd_strategies_dir(tmp_path: Path) -> None:
    _dir(tmp_path, "strategies", {"alpha.py": _alpha()})
    assert [n for n, _ in list_strategies()] == ["alpha"]


def test_get_strategy_loads_sources_on_miss(tmp_path: Path) -> None:
    d = _dir(tmp_path, "user", {"alpha.py": _alpha()})
    assert get_strategy("alpha", [str(d)]).__name__ == "Alpha"


def test_hash_is_of_bytes_executed_not_current_bytes(tmp_path: Path) -> None:
    import hashlib

    from bt.runs.meta import strategy_file_entries

    f = _dir(tmp_path, "user", {"alpha.py": _alpha()}) / "alpha.py"
    original = f.read_bytes()
    load_strategy_sources([str(f)])
    f.write_text(f.read_text() + "\n# edited after import\n")
    (entry,) = (
        e
        for e in strategy_file_entries(loaded_strategy_files([str(f)]))
        if not e.module.startswith("bt.examples")
    )
    assert entry.sha256 == hashlib.sha256(original).hexdigest()
    assert entry.sha256 != hashlib.sha256(f.read_bytes()).hexdigest()
    assert entry.path == str(f.resolve())


def test_examples_recorded_in_loaded_files_and_second_lookup_imports_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from bt.strategy import registry

    monkeypatch.setattr(registry, "_REGISTRY", {})
    monkeypatch.setattr(registry, "_LOADED", {})
    for m in [m for m in sys.modules if m.startswith(EXAMPLES_PREFIX + ".")]:
        monkeypatch.delitem(sys.modules, m)
    get_strategy("buy_hold")
    mods = {m for m, _, _ in loaded_strategy_files([])}
    assert "bt.examples.buy_hold" in mods

    def boom(*_a: object, **_k: object) -> object:
        raise AssertionError("second lookup must not import")

    monkeypatch.setattr(registry, "_load_dotted", boom)
    monkeypatch.setattr(registry, "_load_path", boom)
    assert get_strategy("buy_hold").__name__ == "BuyHold"
