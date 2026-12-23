"""Market packs: a folder of settings for one market, loaded into the config's "pack" layer.

A pack folder holds `pack.toml` (metadata), optionally `calendar.toml` (the keys of
`[market.calendar]`), `charges.toml` (the `[[charges]]` rows) and `SOURCES.md`. Other `*.toml`
files (tax, contracts) are copied into runs and hashed, but nothing reads them yet.
"""

import hashlib
import importlib.metadata
import importlib.resources
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final, cast

from pydantic import ValidationError

from bt.core.errors import ConfigError
from bt.costs.charges import ChargeRow, ChargeSchedule, parse_charge_rows

ENTRY_POINT_GROUP: Final = "backshots.packs"
_NUM = r"(0|[1-9]\d*)"
_PRE = r"(0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER: Final = re.compile(  # semver.org 2.0.0
    rf"{_NUM}\.{_NUM}\.{_NUM}(-{_PRE}(\.{_PRE})*)?(\+[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?"
)
_NAME: Final = re.compile(r"[A-Za-z0-9_.-]+")
_REQUIRED: Final = ("name", "version", "markets", "last_reviewed", "maintainers")
_KEYS: Final = (*_REQUIRED, "base_currency")


@dataclass(frozen=True, slots=True)
class Pack:
    """A loaded market pack.

    Invariants: frozen; `files` are the top-level `*.toml` files and SOURCES.md of `root`, sorted;
    `sha256` covers their names and bytes as read at load time; `layer` holds only
    `run.base_currency` and `market.calendar` (each if the pack has it) and never `market.pack`;
    `charges` are the rows of `charges.toml` (origin "pack"), which together make a valid
    `ChargeSchedule`.
    """

    name: str
    version: str
    base_currency: str | None
    markets: tuple[str, ...]
    last_reviewed: date
    maintainers: tuple[str, ...]
    root: Path
    files: tuple[str, ...]
    sha256: str
    layer: Mapping[str, object]
    charges: tuple[ChargeRow, ...] = ()

    @property
    def pack_id(self) -> str:
        return f"{self.name} {self.version} sha256:{self.sha256}"


def _entry_folder(ep: importlib.metadata.EntryPoint) -> Path:
    try:
        folder = importlib.resources.files(ep.load())
    except Exception as exc:  # an entry point can fail in any way on import
        raise ConfigError(f"pack {ep.name!r}: cannot load entry point {ep.value!r}: {exc}") from exc
    if not isinstance(folder, Path):  # a namespace or zipped package has no single folder
        raise ConfigError(
            f"pack {ep.name!r}: {ep.value!r} must be a regular package folder (with __init__.py)"
        )
    return folder


def installed_pack_results() -> list[tuple[str, Path | ConfigError]]:
    """(entry-point name, folder or the error loading it) of every installed pack, sorted."""
    out: list[tuple[str, Path | ConfigError]] = []
    for ep in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
        try:
            out.append((ep.name, _entry_folder(ep)))
        except ConfigError as exc:
            out.append((ep.name, exc))
    return sorted(out, key=lambda t: t[0])


def installed_packs() -> list[tuple[str, Path]]:
    """(entry-point name, folder) of every installed pack, sorted; a broken one raises."""
    out: list[tuple[str, Path]] = []
    for name, folder in installed_pack_results():
        if isinstance(folder, ConfigError):
            raise folder
        out.append((name, folder))
    return out


def find_pack(ref: str) -> Path:
    """The folder of a pack ref: a path if it has a separator or starts with `.` / `~`, else an
    installed pack's name."""
    if "/" in ref or "\\" in ref or ref.startswith((".", "~")):
        root = Path(ref).expanduser()
        if not root.is_dir():
            raise ConfigError(f"pack {ref!r}: not a folder")
        return root
    for ep in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
        if ep.name == ref:
            return _entry_folder(ep)
    raise ConfigError(f"pack {ref!r}: no installed pack with that name")


def _parse(name: str, data: bytes | None, ref: str) -> dict[str, object]:
    if data is None:
        raise ConfigError(f"pack {ref!r}: no {name}")
    try:
        return tomllib.loads(data.decode("utf-8"))
    except (ValueError, RecursionError) as exc:  # bad UTF-8 or TOML, huge int, deep nesting
        raise ConfigError(f"pack {ref!r}: bad {name}: {exc}") from exc


def _toml(path: Path, ref: str) -> dict[str, object]:
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        data = None
    except OSError as exc:
        raise ConfigError(f"pack {ref!r}: cannot read {path.name}: {exc}") from exc
    return _parse(path.name, data, ref)


def files_digest(contents: Mapping[str, bytes]) -> str:
    """The pack hash: sha256 over sorted `name sha256(bytes)` lines."""
    lines = [f"{f} {hashlib.sha256(contents[f]).hexdigest()}" for f in sorted(contents)]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def _strs(v: object, key: str, ref: str) -> tuple[str, ...]:
    if not isinstance(v, list) or not all(isinstance(x, str) for x in cast("list[object]", v)):
        raise ConfigError(f"pack {ref!r}: pack.{key} must be a list of strings")
    return tuple(cast("list[str]", v))


def load_pack(ref: str) -> Pack:
    """Load and validate a pack's metadata; the calendar is validated when a config uses it."""
    return _load_root(find_pack(ref), ref)


def _charges(contents: Mapping[str, bytes], ref: str) -> tuple[ChargeRow, ...]:
    if "charges.toml" not in contents:
        return ()
    doc = _parse("charges.toml", contents["charges.toml"], ref)
    if set(doc) - {"charges"}:
        raise ConfigError(f"pack {ref!r}: charges.toml may only hold [[charges]] tables")
    try:
        rows = parse_charge_rows(doc.get("charges", []), "pack")
        ChargeSchedule(rows)  # the cross-row checks: overlaps, `of` names
        return rows
    except ConfigError as exc:
        raise ConfigError(f"pack {ref!r}: charges.toml: {exc}") from exc


def _load_root(root: Path, ref: str) -> Pack:
    try:  # every file is read once: the hash, the parsed values and the run's copy agree
        names = [p.name for p in root.iterdir() if p.is_file() and p.suffix == ".toml"]
        has_sources = (root / "SOURCES.md").is_file()
        files = tuple(sorted(names + (["SOURCES.md"] if has_sources else [])))
        contents = {f: (root / f).read_bytes() for f in files}
    except OSError as exc:
        raise ConfigError(f"pack {ref!r}: cannot read files: {exc}") from exc
    doc = _parse("pack.toml", contents.get("pack.toml"), ref)
    meta = doc.get("pack")
    if not isinstance(meta, dict) or set(doc) != {"pack"}:
        raise ConfigError(f"pack {ref!r}: pack.toml must hold exactly one [pack] table")
    m = cast("dict[str, object]", meta)
    unknown = sorted(set(m) - set(_KEYS))
    if unknown:
        raise ConfigError(f"pack {ref!r}: unknown key(s) in [pack]: {unknown}")
    missing = [k for k in _REQUIRED if k not in m]
    if missing:
        raise ConfigError(f"pack {ref!r}: [pack] is missing {missing}")
    name, version, base = m["name"], m["version"], m.get("base_currency")
    if not isinstance(name, str) or _NAME.fullmatch(name) is None:
        raise ConfigError(f"pack {ref!r}: pack.name must match [A-Za-z0-9_.-]+")
    if not isinstance(version, str) or _SEMVER.fullmatch(version) is None:
        raise ConfigError(f"pack {ref!r}: pack.version {version!r} is not semver (1.2.3)")
    if base is not None and (not isinstance(base, str) or not base):
        raise ConfigError(f"pack {ref!r}: pack.base_currency must be a non-empty string")
    reviewed = m["last_reviewed"]
    if type(reviewed) is not date:
        raise ConfigError(f"pack {ref!r}: pack.last_reviewed must be a TOML date (2025-01-31)")
    layer: dict[str, object] = {}
    if base is not None:
        layer["run"] = {"base_currency": base}
    if "calendar.toml" in contents:
        cal = _parse("calendar.toml", contents["calendar.toml"], ref)
        if "pack" in cal:
            raise ConfigError(f"pack {ref!r}: a pack cannot set market.pack")
        layer["market"] = {"calendar": cal}
    return Pack(
        name=name,
        version=version,
        base_currency=base,
        markets=_strs(m["markets"], "markets", ref),
        last_reviewed=reviewed,
        maintainers=_strs(m["maintainers"], "maintainers", ref),
        root=root,
        files=files,
        sha256=files_digest(contents),
        layer=layer,
        charges=_charges(contents, ref),
    )


def check_pack(root: Path) -> list[str]:
    """Problems with the pack folder `root`; an empty list means it is fine."""
    from bt.runs.config import CalendarSection  # config imports this module

    problems: list[str] = []
    try:
        pack = _load_root(root, str(root))
        cal = pack.layer.get("market")
    except ConfigError as exc:
        problems.append(str(exc))
        cal = None
        if (root / "calendar.toml").is_file():  # still check the calendar of a broken pack.toml
            try:
                cal = {"calendar": _toml(root / "calendar.toml", str(root))}
            except ConfigError as exc2:
                problems.append(str(exc2))
    if cal is not None:
        try:
            CalendarSection.model_validate(cast("dict[str, object]", cal)["calendar"]).build()
        except (ConfigError, ValidationError) as exc:
            problems.append(f"calendar.toml: {exc}")
    if not (root / "SOURCES.md").is_file():
        problems.append("SOURCES.md is missing")
    return problems
