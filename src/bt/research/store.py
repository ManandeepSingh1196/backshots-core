"""Research output directory writer (INTERFACES section 17.5).

The directory is built under `.<name>.tmp` and renamed into place, so a visible research
directory is always complete. Every file except those in VOLATILE_FILES is a pure function
of the inputs, so it does not depend on the worker count.
"""

import hashlib
import json
import shutil
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import polars as pl
from pydantic import JsonValue

from bt.core.errors import RunError
from bt.runs.config import RunConfig, config_to_toml
from bt.runs.fingerprint import canonical_json
from bt.runs.meta import git_info, package_versions
from bt.runs.writer import next_run_id

VOLATILE_FILES: Final[tuple[str, ...]] = ("meta.json",)
_HASH_VERSION: Final = 1


def _utcnow() -> datetime:
    return datetime.now(UTC)


def research_hash(kind: str, config: RunConfig, key: JsonValue, data_sha256: str) -> str:
    """sha256 hex over kind, resolved config, key and data fingerprint."""
    payload: dict[str, JsonValue] = {
        "kind": kind,
        "config": config.model_dump(mode="json"),
        "key": key,
        "data": data_sha256,
        "v": _HASH_VERSION,
    }
    return hashlib.sha256(canonical_json(payload).encode()).hexdigest()


def _write_parquet(df: pl.DataFrame, path: Path) -> None:
    df.write_parquet(path, compression="zstd", compression_level=3, statistics=True)


def write_research(
    research_dir: Path,
    kind: str,
    config: RunConfig,
    key: JsonValue,
    data_sha256: str,
    started_at: datetime,
    *,
    frames: Mapping[str, pl.DataFrame],
    summary: JsonValue,
    report: str,
) -> Path:
    """Write one research directory atomically and return its final path.

    Name is `<YYYY-MM-DDTHHMM>_<kind>-<strategy>_<hash8>[-N]`. Raises RunError on I/O failure.
    """
    hash8 = research_hash(kind, config, key, data_sha256)[:8]
    for name in frames:
        if not name or "/" in name or name.startswith("."):
            raise RunError(f"bad frame name {name!r}")
    tmp: Path | None = None
    try:
        research_dir.mkdir(parents=True, exist_ok=True)
        dir_name = next_run_id(research_dir, started_at, f"{kind}-{config.run.strategy}", hash8)
        final = research_dir / dir_name
        tmp = research_dir / f".{dir_name}.tmp"
        tmp.mkdir()
        (tmp / "config.toml").write_text(config_to_toml(config), encoding="utf-8")
        (tmp / "summary.json").write_text(canonical_json(summary) + "\n", encoding="utf-8")
        (tmp / "report.txt").write_text(report, encoding="utf-8")
        for name, df in frames.items():
            _write_parquet(df, tmp / f"{name}.parquet")
        commit, dirty = git_info(Path.cwd())
        meta: dict[str, object] = {
            "kind": kind,
            "hash8": hash8,
            "data_sha256": data_sha256,
            "git": {"commit": commit, "dirty": dirty},
            "versions": dict(package_versions()),
            "started_at": started_at.astimezone(UTC).isoformat(),
            "finished_at": _utcnow().isoformat(),
        }
        text = json.dumps(meta, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
        (tmp / "meta.json").write_text(text, encoding="utf-8")
        if final.exists():
            raise RunError(f"research directory already exists: {final}")
        tmp.rename(final)
    except OSError as exc:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
        raise RunError(f"cannot write research directory in {research_dir}: {exc}") from exc
    except BaseException:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final
