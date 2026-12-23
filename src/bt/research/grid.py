"""Bounded parameter grid and neighbour stability check. Pure apart from reading the grid file."""

import itertools
import math
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

from pydantic import JsonValue

from bt.core.errors import ConfigError, InvariantError
from bt.runs.config import ParamValue, RunConfig, resolve_config
from bt.runs.fingerprint import canonical_json

MAX_RUNS: Final = 512
_REL_TOL: Final = 1e-12


@dataclass(frozen=True, slots=True)
class ParamGrid:
    """Cartesian grid over strategy params.

    Invariants: at least one axis; axes sorted by unique name; every axis non-empty with
    no duplicate values; `size` is the arithmetic product and nothing is materialised.
    """

    axes: tuple[tuple[str, tuple[ParamValue, ...]], ...]

    @property
    def size(self) -> int:
        return math.prod(len(values) for _, values in self.axes)


def _canon(value: ParamValue) -> str:
    try:
        return canonical_json(value)
    except (InvariantError, TypeError) as exc:
        raise ConfigError(f"grid value {value!r} is not a plain JSON value: {exc}") from exc


def load_grid(path: Path) -> ParamGrid:
    """Read a grid TOML with exactly one `[params]` table of non-empty, duplicate-free lists."""
    try:
        return _read_grid(path)
    except (ValueError, RecursionError) as exc:  # huge integer, too deeply nested
        raise ConfigError(f"bad grid {path}: {exc}") from exc


def _read_grid(path: Path) -> ParamGrid:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ConfigError(f"grid not found: {path}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"cannot read grid {path}: {exc}") from exc
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"bad TOML in {path}: {exc}") from exc
    extra = sorted(set(raw) - {"params"})
    if extra:
        raise ConfigError(f"grid may only contain [params]; found {extra}")
    table: object = raw.get("params")
    if not isinstance(table, dict) or not table:
        raise ConfigError("grid needs a [params] table with at least one axis")
    axes: list[tuple[str, tuple[ParamValue, ...]]] = []
    for name, values in sorted(cast("dict[str, object]", table).items()):
        if not isinstance(values, list):
            raise ConfigError(f"axis {name!r} must be a list, got {values!r}")
        items = cast("list[JsonValue]", values)
        if not items:
            raise ConfigError(f"axis {name!r} is empty")
        seen = [_canon(v) for v in items]
        if len(set(seen)) != len(seen):
            raise ConfigError(f"axis {name!r} has duplicate values")
        axes.append((name, tuple(items)))
    return ParamGrid(axes=tuple(axes))


def check_budget(n_runs: int, max_runs: int = MAX_RUNS) -> None:
    """Raise ConfigError if `max_runs` is outside [1, MAX_RUNS] or `n_runs > max_runs`."""
    if not 1 <= max_runs <= MAX_RUNS:
        raise ConfigError(f"max_runs must be in [1, {MAX_RUNS}], got {max_runs}")
    if n_runs > max_runs:
        raise ConfigError(f"{n_runs} runs exceeds the limit of {max_runs}")


def _with(base: RunConfig, updates: dict[str, ParamValue]) -> RunConfig:
    return resolve_config(base.model_copy(update={"params": {**base.params, **updates}}))


def expand_grid(
    grid: ParamGrid, base: RunConfig, max_runs: int = MAX_RUNS
) -> tuple[RunConfig, ...]:
    """Resolved configs in `itertools.product` order (last axis fastest); budget checked first."""
    check_budget(grid.size, max_runs)
    names = [n for n, _ in grid.axes]
    return tuple(
        _with(base, dict(zip(names, combo, strict=True)))
        for combo in itertools.product(*(v for _, v in grid.axes))
    )


def grid_index(grid: ParamGrid, config: RunConfig) -> int:
    """Index of the config's resolved params on the grid; ConfigError if off the grid."""
    target = resolve_config(config).params
    index = 0
    for name, values in grid.axes:
        want = canonical_json(target.get(name))
        pos = next(
            (
                i
                for i, v in enumerate(values)
                if canonical_json(_with(config, {name: v}).params[name]) == want
            ),
            None,
        )
        if pos is None:
            raise ConfigError(f"{name}={target.get(name)!r} is not on the grid")
        index = index * len(values) + pos
    return index


def neighbors(grid: ParamGrid, index: int) -> tuple[int, ...]:
    """Indexes one step away on exactly one axis, ascending."""
    if not 0 <= index < grid.size:
        raise InvariantError(f"grid index {index} out of range 0..{grid.size - 1}")
    lens = [len(v) for _, v in grid.axes]
    out: list[int] = []
    stride = 1
    rest = index
    for n in reversed(lens):
        digit = rest % n
        rest //= n
        if digit > 0:
            out.append(index - stride)
        if digit < n - 1:
            out.append(index + stride)
        stride *= n
    return tuple(sorted(out))


@dataclass(frozen=True, slots=True)
class StabilityResult:
    """Outcome of the neighbour check. Invariants: `neighbor_scores` ascending by index."""

    chosen_index: int
    chosen_score: float
    neighbor_scores: tuple[tuple[int, float], ...]
    passed: bool


def stability_check(
    grid: ParamGrid, scores: Sequence[float], chosen_index: int, tolerance: float
) -> StabilityResult:
    """Pass iff chosen score is finite and > 0, a neighbour exists, and all are within tolerance."""
    if len(scores) != grid.size:
        raise InvariantError(f"{len(scores)} scores for a grid of {grid.size}")
    if not (math.isfinite(tolerance) and tolerance >= 0.0):
        raise InvariantError(f"tolerance must be finite and >= 0, got {tolerance}")
    nbrs = neighbors(grid, chosen_index)
    c = float(scores[chosen_index])
    pairs = tuple((i, float(scores[i])) for i in nbrs)
    ok = math.isfinite(c) and c > 0.0 and len(pairs) > 0
    if ok:
        bound = tolerance * c * (1.0 + _REL_TOL)
        ok = all(math.isfinite(n) and abs(n - c) <= bound for _, n in pairs)
    return StabilityResult(chosen_index, c, pairs, ok)
