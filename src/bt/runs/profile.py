"""User profiles: a TOML file of personal settings, loaded into the config's "profile" layer."""

import tomllib
from pathlib import Path
from typing import Final, cast

from bt.core.errors import ConfigError

PROFILE_KEYS: Final = frozenset(
    ("run.initial_equity", "run.report_currency", "run.report_fx", "costs", "engine")
)


def _leaves(table: dict[str, object], prefix: str = "") -> list[str]:
    """Dotted keys down to the first allowed prefix, else every leaf; empty tables add none."""
    out: list[str] = []
    for k, v in table.items():
        key = f"{prefix}{k}"
        if key in PROFILE_KEYS:
            continue
        if isinstance(v, dict):
            out.extend(_leaves(cast("dict[str, object]", v), f"{key}."))
        else:
            out.append(key)
    return out


def load_profile(path: Path) -> dict[str, object]:
    """Read a profile file and return its table; only the keys in PROFILE_KEYS may appear."""
    try:
        text = path.read_text(encoding="utf-8")
        table = tomllib.loads(text)
    except (tomllib.TOMLDecodeError, RecursionError) as exc:  # too deeply nested
        raise ConfigError(f"bad TOML in profile {path}: {exc}") from exc
    except FileNotFoundError as exc:
        raise ConfigError(f"profile not found: {path}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"cannot read profile {path}: {exc}") from exc
    bad = _leaves(table)
    if bad:
        allowed = ", ".join(sorted(PROFILE_KEYS))
        raise ConfigError(f"profile {path}: {bad[0]} is not a user setting (allowed: {allowed})")
    return table
