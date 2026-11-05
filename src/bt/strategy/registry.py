"""Strategy registry: name -> class, loading of user strategy sources."""

import hashlib
import importlib
import importlib.util
import pkgutil
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Final

from pydantic import BaseModel, ValidationError

from bt.core.errors import StrategyError
from bt.strategy.base import Strategy

STRATEGY_NAME_PATTERN: Final = r"^(?!bt$)[a-z][a-z0-9_]{0,31}$"  # "bt" is reserved

STRATEGY_SOURCE_DEFAULT: Final = "strategies"  # tried only when no source is given

EXAMPLES_PACKAGE: Final = "bt.examples"  # bundled strategies, loaded before any user source

# The one sanctioned piece of module-level mutable state; write-once per name.
_REGISTRY: dict[str, type[Strategy]] = {}


def _class_file(cls: type) -> str:
    """Source file of `cls`'s module, or its module name when it has none."""
    file = getattr(sys.modules.get(cls.__module__), "__file__", None)
    return str(file) if isinstance(file, str) else cls.__module__


def register(name: str) -> Callable[[type[Strategy]], type[Strategy]]:
    """Class decorator registering a Strategy subclass under `name`; returns the class."""

    def deco(cls: type[Strategy]) -> type[Strategy]:
        if not re.fullmatch(STRATEGY_NAME_PATTERN, name):
            raise StrategyError(
                f"invalid strategy name {name!r}; must match {STRATEGY_NAME_PATTERN}"
            )
        if not (isinstance(cls, type) and issubclass(cls, Strategy)) or cls is Strategy:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise StrategyError(f"{cls!r} is not a proper subclass of Strategy")
        params_cls: object = getattr(cls, "Params", None)
        if not (isinstance(params_cls, type) and issubclass(params_cls, BaseModel)):
            raise StrategyError(f"{cls.__qualname__}.Params must be a pydantic BaseModel")
        try:
            params_cls()
        except ValidationError as exc:
            raise StrategyError(
                f"{cls.__qualname__}.Params must construct from defaults alone: {exc}"
            ) from exc
        old = _REGISTRY.get(name)
        if old is not None and (old.__module__, old.__qualname__) != (
            cls.__module__,
            cls.__qualname__,
        ):
            raise StrategyError(
                f"strategy name {name!r} already taken by {old.__module__}.{old.__qualname__} "
                f"({_class_file(old)}); cannot register "
                f"{cls.__module__}.{cls.__qualname__} ({_class_file(cls)})"
            )
        _REGISTRY[name] = cls
        return cls

    return deco


_SOURCE_RE: Final = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")

# (module name, resolved file path, sha256 of the bytes executed)
_Loaded = tuple[tuple[str, str, str], ...]

# source key -> files loaded from it; hashes are taken when the file is imported, never later.
_LOADED: dict[str, _Loaded] = {}
_HASHES: dict[str, str] = {}  # module name -> sha256 of the bytes it was executed from


def _is_path_source(source: str) -> bool:
    return "/" in source or "\\" in source or source.endswith(".py") or Path(source).is_dir()


def _dir_prefix(directory: Path) -> str:
    digest = hashlib.sha256(str(directory).encode("utf-8")).hexdigest()[:8]
    return f"bt_user_{digest}"


def _import_file(path: Path, module_name: str, source: str) -> str:
    """Exec `path` as `module_name` once; return the sha256 of the bytes that were executed."""
    if module_name in sys.modules:
        known = _HASHES.get(module_name)
        return known if known is not None else _sha256_file(path)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None:
        raise StrategyError(f"cannot load strategy file {path} from source {source!r}")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise StrategyError(f"cannot read strategy file {path}: {exc}") from exc
    digest = hashlib.sha256(data).hexdigest()
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        exec(compile(data, str(path), "exec"), module.__dict__)
    except Exception as exc:
        sys.modules.pop(module_name, None)
        if isinstance(exc, StrategyError):
            raise
        raise StrategyError(f"failed to import strategy file {path}: {exc!r}") from exc
    _HASHES[module_name] = digest
    return digest


def _sha256_file(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise StrategyError(f"cannot read strategy file {path}: {exc}") from exc


def _load_files(source: str, files: list[Path]) -> _Loaded:
    loaded: list[tuple[str, str, str]] = []
    for f in files:
        name = f"{_dir_prefix(f.parent)}.{f.stem}"
        loaded.append((name, str(f), _import_file(f, name, source)))
    return tuple(loaded)


def _load_path(source: str) -> _Loaded:
    path = Path(source).resolve()
    if path.is_dir():
        files = sorted(
            (f for f in path.glob("*.py") if f.is_file() and not f.name.startswith("_")),
            key=lambda f: f.name,
        )
        return _load_files(source, files)
    if path.is_file():
        return _load_files(source, [path])
    raise StrategyError(f"strategy source {source!r} does not exist (looked for {path})")


def _module_file(module: ModuleType) -> tuple[str, str, str] | None:
    file = getattr(module, "__file__", None)
    if not isinstance(file, str):
        return None
    path = Path(file).resolve()
    known = _HASHES.get(module.__name__)
    return (module.__name__, str(path), known if known is not None else _sha256_file(path))


def _import_dotted(full: str) -> ModuleType:
    try:
        return importlib.import_module(full)
    except Exception as exc:
        raise StrategyError(f"failed to import strategy module {full}: {exc!r}") from exc


def _load_dotted(source: str) -> _Loaded:
    if not _SOURCE_RE.fullmatch(source):
        raise StrategyError(f"invalid strategy source {source!r}: not a path or dotted module name")
    mod = _import_dotted(source)
    mods = [mod]
    pkg_path = getattr(mod, "__path__", None)
    if pkg_path is not None:
        names = sorted(m.name for m in pkgutil.iter_modules(pkg_path) if not m.name.startswith("_"))
        mods.extend(_import_dotted(f"{source}.{n}") for n in names)
    return tuple(f for f in (_module_file(m) for m in mods) if f is not None)


def _default_source_exists() -> str | None:
    if Path(STRATEGY_SOURCE_DEFAULT).is_dir():
        return str(Path(STRATEGY_SOURCE_DEFAULT))
    try:
        spec = importlib.util.find_spec(STRATEGY_SOURCE_DEFAULT)
    except (ImportError, ValueError):
        return None
    return STRATEGY_SOURCE_DEFAULT if spec is not None else None


def _effective_sources(sources: Sequence[str]) -> list[str]:
    if sources:
        return list(sources)
    default = _default_source_exists()
    return [] if default is None else [default]


def _source_key(source: str) -> str:
    return str(Path(source).resolve()) if _is_path_source(source) else source


def load_strategy_sources(sources: Sequence[str]) -> None:
    """Import the bundled examples, then every module named by `sources`; idempotent.

    No sources -> the default. A user strategy named like an example is a StrategyError."""
    if EXAMPLES_PACKAGE not in _LOADED:
        _LOADED[EXAMPLES_PACKAGE] = _load_dotted(EXAMPLES_PACKAGE)
    for source in _effective_sources(sources):
        loaded = _load_path(source) if _is_path_source(source) else _load_dotted(source)
        _LOADED[_source_key(source)] = loaded


def loaded_strategy_files(sources: Sequence[str]) -> _Loaded:
    """(module, resolved path, sha256 at load) of every file loaded from `sources`, by path."""
    out: set[tuple[str, str, str]] = set(_LOADED.get(EXAMPLES_PACKAGE, ()))
    for source in _effective_sources(sources):
        out.update(_LOADED.get(_source_key(source), ()))
    return tuple(sorted(out, key=lambda e: (e[1], e[0])))


def is_example(cls: type[Strategy]) -> bool:
    """True for the strategies bundled in `bt.examples`."""
    return cls.__module__.startswith(EXAMPLES_PACKAGE + ".")


def list_strategies(sources: Sequence[str] = ()) -> list[tuple[str, type[Strategy]]]:
    """Load `sources` and return the registry sorted by name."""
    load_strategy_sources(sources)
    return sorted(_REGISTRY.items())


def get_strategy(name: str, sources: Sequence[str] = ()) -> type[Strategy]:
    """Look up a strategy class by name, loading the examples and `sources` as needed.

    With no `sources`, an already-registered name is returned without importing anything."""
    found = _REGISTRY.get(name)
    if found is not None and not sources:
        return found
    load_strategy_sources(sources)
    found = _REGISTRY.get(name)
    if found is None:
        raise StrategyError(f"unknown strategy {name!r}; known: {sorted(_REGISTRY)}")
    return found


def build_params(strategy_cls: type[Strategy], values: Mapping[str, object]) -> BaseModel:
    """Validate `values` against strategy_cls.Params; unknown keys or errors -> StrategyError."""
    unknown = sorted(set(values) - set(strategy_cls.Params.model_fields))
    if unknown:
        raise StrategyError(f"unknown params for {strategy_cls.__qualname__}: {unknown}")
    try:
        return strategy_cls.Params.model_validate(dict(values))
    except ValidationError as exc:
        raise StrategyError(f"invalid params for {strategy_cls.__qualname__}: {exc}") from exc
