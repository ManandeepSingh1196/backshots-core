"""Parameter grid: loading, budget, expansion, neighbours, stability."""

import math
import time
from pathlib import Path

import pytest

import bt.research.grid as grid_mod
from bt.core.errors import ConfigError, InvariantError, StrategyError
from bt.research.grid import (
    MAX_RUNS,
    ParamGrid,
    check_budget,
    expand_grid,
    grid_index,
    load_grid,
    neighbors,
    stability_check,
)
from bt.runs.config import RunConfig, load_config


def write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "g.toml"
    p.write_text(text)
    return p


def base() -> RunConfig:
    return load_config(
        None,
        [
            "run.strategy=ma_cross",
            "run.start=2020-01-01",
            "run.end=2020-12-31",
            "universe.symbols=['BTCUSDT']",
        ],
    )


def g(*lens: int) -> ParamGrid:
    return ParamGrid(axes=tuple((f"p{i}", tuple(range(n))) for i, n in enumerate(lens)))


def test_load_sorted_axes(tmp_path: Path) -> None:
    grid = load_grid(
        write(tmp_path, "[params]\nvol_target = [0.15, 0.25]\nlookbacks = [[10, 30], [20, 60]]\n")
    )
    assert [n for n, _ in grid.axes] == ["lookbacks", "vol_target"]
    assert grid.axes[0][1] == ([10, 30], [20, 60])
    assert grid.size == 4


@pytest.mark.parametrize(
    "text",
    [
        "[params]\na=[1]\n[run]\nx=1\n",
        "[params]\na=[]\n",
        "[params]\na=1\n",
        "[params]\na=[1, 1]\n",
        "[params]\na=[[1, 2], [1, 2]]\n",
        "",
        "[params]\n",
        "x = 1\n[params]\na=[1]\n",
    ],
)
def test_load_rejected(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError):
        load_grid(write(tmp_path, text))


def test_load_missing(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_grid(tmp_path / "nope.toml")


def test_check_budget() -> None:
    check_budget(512)
    check_budget(4, max_runs=4)
    for args in [(513, MAX_RUNS), (5, 4), (1, 513), (1, 0)]:
        with pytest.raises(ConfigError):
            check_budget(*args)


def test_huge_grid_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    def spy(c: RunConfig) -> RunConfig:
        calls.append(c)
        return c

    monkeypatch.setattr(grid_mod, "resolve_config", spy)
    grid = ParamGrid(axes=tuple((f"a{i}", tuple(range(20))) for i in range(7)))
    assert grid.size == 1_280_000_000
    t0 = time.monotonic()
    with pytest.raises(ConfigError):
        expand_grid(grid, base())
    assert time.monotonic() - t0 < 1.0
    assert calls == []


def test_expand_order_and_only_params() -> None:
    grid = ParamGrid(axes=(("fast", (2, 3, 4)), ("slow", (10, 20))))
    b = base()
    out = expand_grid(grid, b)
    got = [(c.params["fast"], c.params["slow"]) for c in out]
    assert got == [(2, 10), (2, 20), (3, 10), (3, 20), (4, 10), (4, 20)]
    assert out == expand_grid(grid, b)
    for c in out:
        assert (c.run, c.universe, c.costs, c.engine) == (b.run, b.universe, b.costs, b.engine)


def test_expand_unknown_param() -> None:
    with pytest.raises(StrategyError):
        expand_grid(ParamGrid(axes=(("zzz", (1, 2)),)), base())


def test_grid_index() -> None:
    grid = ParamGrid(axes=(("fast", (2, 3, 4)), ("slow", (10, 20))))
    out = expand_grid(grid, base())
    for i, c in enumerate(out):
        assert grid_index(grid, c) == i
    off = load_config(
        None,
        ["run.strategy=ma_cross", "run.start=2020-01-01", "run.end=2020-12-31", "params.fast=9"],
    )
    with pytest.raises(ConfigError):
        grid_index(grid, off)


def test_neighbors() -> None:
    grid = g(3, 2)
    assert neighbors(grid, 2) == (0, 3, 4)
    assert neighbors(grid, 5) == (3, 4)
    assert neighbors(grid, 0) == (1, 2)
    with pytest.raises(InvariantError):
        neighbors(grid, 6)


def test_one_point_grid() -> None:
    grid = g(1)
    assert neighbors(grid, 0) == ()
    assert not stability_check(grid, [1.0], 0, 0.3).passed


def stab(c: float, ns: list[float]) -> bool:
    grid = g(len(ns) + 1)
    # chosen at index 0 would only see one neighbour; use a star via 1-D middle instead
    scores = [ns[0], c, *ns[1:]]
    return stability_check(grid, scores, 1, 0.30).passed


def test_stability() -> None:
    assert stab(1.0, [0.7, 1.3])
    assert not stab(1.0, [0.69, 1.0])
    assert not stab(1.0, [1.0, 1.31])
    assert not stab(1.0, [math.nan, 1.0])
    assert not stab(-0.5, [-0.5, -0.5])
    assert not stab(0.0, [0.0, 0.0])
    r = stability_check(g(3), [0.7, 1.0, 1.3], 1, 0.30)
    assert r.passed
    assert r.neighbor_scores == ((0, 0.7), (2, 1.3))
    assert r.chosen_score == pytest.approx(1.0, abs=1e-12)


def test_stability_wrong_length() -> None:
    with pytest.raises(InvariantError):
        stability_check(g(3), [1.0, 1.0], 0, 0.3)


_HEX = "0x" + "f" * 5000  # parses, but is past Python's int-to-str limit


@pytest.mark.parametrize(
    "text",
    [
        "[params]\nx = [" + "9" * 5000 + "]\n",
        f"[params]\nx = [{_HEX}]\n",
        f"[params]\nx = {_HEX}\n",
        "[params]\nx = " + "[" * 5000 + "]" * 5000 + "\n",
    ],
    ids=["big_int", "big_hex", "big_hex_scalar", "deep"],
)
def test_grid_huge_integer_and_deep_nesting_are_config_errors(tmp_path: Path, text: str) -> None:
    p = tmp_path / "g.toml"
    p.write_text(text)
    with pytest.raises(ConfigError, match=r"g\.toml"):
        load_grid(p)
