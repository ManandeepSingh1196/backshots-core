"""Only runs/config.py may read `universe.kind` / `universe.symbols` (T104).

Everything else goes through `universe_symbols`, so a mixed universe is never read as one market.
"""

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "bt"
CONFIG = SRC / "runs" / "config.py"
READS = re.compile(r"\buniverse\.(kind|symbols)\b|\bu\.(kind|symbols)\b")


def test_no_universe_kind_or_symbols_outside_the_config_module() -> None:
    hits = [
        f"{path.relative_to(SRC)}:{n}: {line.strip()}"
        for path in sorted(SRC.rglob("*.py"))
        if path != CONFIG
        for n, line in enumerate(path.read_text().splitlines(), 1)
        if READS.search(line)
    ]
    assert hits == []


def test_the_temporary_mixed_guard_is_gone() -> None:
    assert "_ALLOW_MIXED" not in CONFIG.read_text()
    assert not any("_ALLOW_MIXED" in p.read_text() for p in SRC.rglob("*.py"))
