"""Core carries no country-specific names, defaults or settings (ticket T109).

CHANGELOG.md is exempt (it explains the migration); so are test files that set a time zone as
an example. The scan covers the library source, the docs and the project's top-level docs.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATTERN = re.compile(r"india|indian|\bIST\b|\btds\b|\bcess\b|kolkata|rupee|\binr\b", re.IGNORECASE)
# src/bt/core/_renamed.py spells the pre-0.3 names in full on purpose: config loading, tax
# plugins and the run reader need them to say what each name was renamed to. It is the only
# exempt file.
EXEMPT = "src/bt/core/_renamed.py"
TARGETS = ("src", "docs", "README.md", "CONTRIBUTING.md", "ROADMAP.md")
SUFFIXES = {".py", ".md", ".toml", ".txt", ".json", ".typed"}


def _files() -> list[Path]:
    out: list[Path] = []
    for name in TARGETS:
        path = ROOT / name
        if path.is_file():
            out.append(path)
        elif path.is_dir():
            out += [
                p
                for p in sorted(path.rglob("*"))
                if p.is_file()
                and p.suffix in SUFFIXES
                and "__pycache__" not in p.parts
                and p.relative_to(ROOT).as_posix() != EXEMPT
            ]
    return out


def test_scan_covers_the_library_and_the_docs() -> None:
    names = {p.relative_to(ROOT).as_posix() for p in _files()}
    assert "src/bt/core/tax.py" in names
    assert "docs/configuration.md" in names
    assert "README.md" in names
    assert EXEMPT not in names
    assert (ROOT / EXEMPT).is_file()


def test_no_country_names_in_src_docs_and_readme() -> None:
    hits = [
        f"{p.relative_to(ROOT)}:{n}: {line.strip()}"
        for p in _files()
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1)
        if PATTERN.search(line)
    ]
    assert hits == []
