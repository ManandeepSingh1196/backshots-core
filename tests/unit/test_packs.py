"""Market packs: loading, layers, ids, `bt packs` (ticket T113)."""

import importlib.metadata
import importlib.resources
import shutil
import sys
import tomllib
from dataclasses import replace
from datetime import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from bt.cli.main import app
from bt.core.errors import ConfigError, RunError
from bt.runs.config import (
    RunConfig,
    config_to_toml,
    load_config,
    load_config_layers,
    load_run_layers,
)
from bt.runs.fingerprint import DataFingerprint
from bt.runs.packs import Pack, check_pack, find_pack, installed_packs, load_pack
from bt.runs.writer import RunArtifacts, run_hash, write_run
from tests.golden.test_golden_spot import run_golden
from tests.unit.test_run_writer import RID, make_artifacts

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "packs" / "example"
BASE = ["run.strategy=buy_hold", "run.start=2022-01-01", "run.end=2022-02-01"]
runner = CliRunner()
_FP = DataFingerprint(files=(), instruments=(), sha256="d" * 64)


def _copy(tmp_path: Path, name: str = "p") -> Path:
    dst = tmp_path / name
    shutil.copytree(FIXTURE, dst)
    return dst


class _EP:
    def __init__(self, name: str, module: str) -> None:
        self.name, self.value, self._module = name, module, module

    def load(self) -> object:
        import importlib

        return importlib.import_module(self._module)


def _no_entry_points(**_: object) -> list[_EP]:
    return []


@pytest.fixture
def installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pkg = tmp_path / "site" / "fakepack"
    shutil.copytree(FIXTURE, pkg)
    (pkg / "__init__.py").write_text("")
    monkeypatch.setattr(sys, "path", [str(tmp_path / "site"), *sys.path])

    def one(**_: object) -> list[_EP]:
        return [_EP("example", "fakepack")]

    monkeypatch.setattr(importlib.metadata, "entry_points", one)
    sys.modules.pop("fakepack", None)


def test_local_pack_layers_and_sources() -> None:
    cfg, src = load_config_layers(None, [*BASE, f"market.pack={FIXTURE}"])
    assert cfg.run.base_currency == "USD"
    assert cfg.market.calendar is not None
    assert cfg.market.calendar.tz == "America/New_York"
    assert cfg.market.pack is None
    assert cfg.market.pack_id is not None
    assert src["run.base_currency"] == "pack"
    assert src["market.calendar.tz"] == "pack"
    assert src["market.pack_id"] == "set"
    cfg2, src2 = load_config_layers(
        None, [*BASE, f"market.pack={FIXTURE}", "run.base_currency=EUR"]
    )
    assert cfg2.run.base_currency == "EUR"
    assert src2["run.base_currency"] == "set"


def test_pack_named_in_config_file(tmp_path: Path) -> None:
    f = tmp_path / "c.toml"
    f.write_text(f'[market]\npack = "{FIXTURE}"\n[run]\nbase_currency = "EUR"\n')
    cfg, src, pack = load_run_layers(f, BASE)
    assert pack is not None
    assert pack.name == "example"
    assert (src["run.base_currency"], src["market.pack_id"], src["market.calendar.tz"]) == (
        "config",
        "config",
        "pack",
    )
    assert cfg.run.base_currency == "EUR"


def test_installed_pack_by_name(installed: None) -> None:
    assert [n for n, _ in installed_packs()] == ["example"]
    assert load_pack("example").version == "1.2.0"
    assert find_pack("example").name == "fakepack"
    cfg = load_config(None, [*BASE, "market.pack=example"])
    assert cfg.market.pack_id is not None
    assert cfg.market.pack_id.startswith("example 1.2.0 sha256:")
    with pytest.raises(ConfigError, match="nosuch"):
        load_pack("nosuch")


def test_unknown_name_without_entry_points(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.metadata, "entry_points", _no_entry_points)
    with pytest.raises(ConfigError, match="nosuch"):
        load_config(None, [*BASE, "market.pack=nosuch"])


def test_pack_id_is_saved_hashed_and_reloadable(tmp_path: Path) -> None:
    pack = _copy(tmp_path)
    cfg = load_config(None, [*BASE, f"market.pack={pack}"])
    toml = config_to_toml(cfg)
    assert f"pack_id = {cfg.market.pack_id!r}".replace("'", '"') in toml
    assert str(pack) not in toml
    saved = tmp_path / "config.toml"
    saved.write_text(toml)
    again = load_config(saved)  # no pack needed
    assert again == cfg
    assert again.model_dump_json() == cfg.model_dump_json()
    (pack / "SOURCES.md").write_bytes((pack / "SOURCES.md").read_bytes() + b"x")
    changed = load_config(None, [*BASE, f"market.pack={pack}"])
    assert changed.market.pack_id != cfg.market.pack_id
    assert changed.model_dump_json() != cfg.model_dump_json()
    assert run_hash(changed, _FP) != run_hash(cfg, _FP)
    assert run_hash(again, _FP) == run_hash(cfg, _FP)


def test_no_pack_dump_unchanged() -> None:
    cfg = load_config(
        None, [*BASE, 'market.calendar.tz="UTC"', 'market.calendar.sessions=["00:00-23:59"]']
    )
    assert set(cfg.model_dump(mode="json")["market"]) == {"calendar"}
    assert "market" not in load_config(None, BASE).model_dump(mode="json")


def test_pack_may_not_set_market_pack(tmp_path: Path) -> None:
    pack = _copy(tmp_path)
    (pack / "calendar.toml").write_text('pack = "x"\ntz = "UTC"\nsessions = ["00:00-23:59"]\n')
    with pytest.raises(ConfigError, match=r"market\.pack"):
        load_pack(str(pack))
    for bad in ("market.pack=3", "market.pack=true"):
        with pytest.raises(ConfigError, match=r"market\.pack"):
            load_config(None, [*BASE, bad])


def test_check_ok_and_broken(tmp_path: Path) -> None:
    assert check_pack(FIXTURE) == []
    p = _copy(tmp_path, "a")
    (p / "SOURCES.md").unlink()
    assert check_pack(p) == ["SOURCES.md is missing"]
    p = _copy(tmp_path, "b")
    (p / "pack.toml").write_text((p / "pack.toml").read_text().replace("1.2.0", "1.2"))
    assert any("semver" in x for x in check_pack(p))
    p = _copy(tmp_path, "c")
    (p / "pack.toml").write_text((p / "pack.toml").read_text() + "color = 1\n")
    assert any("unknown key" in x and "color" in x for x in check_pack(p))
    p = _copy(tmp_path, "d")
    (p / "calendar.toml").write_text('tz = "Nowhere/Land"\nsessions = ["09:30-16:00"]\n')
    assert any("calendar.toml" in x and "Nowhere" in x for x in check_pack(p))
    p = _copy(tmp_path, "e")
    (p / "pack.toml").write_text(
        (p / "pack.toml").read_text().replace("2025-01-31", '"2025-01-31"')
    )
    assert any("last_reviewed" in x for x in check_pack(p))


def test_cli_check_list_show(tmp_path: Path, installed: None) -> None:
    res = runner.invoke(app, ["packs", "check", str(FIXTURE)])
    assert res.exit_code == 0
    assert res.output.strip() == "ok"
    assert runner.invoke(app, ["packs", "check"]).output.strip() == "ok"  # all installed
    broken = _copy(tmp_path)
    (broken / "SOURCES.md").unlink()
    (broken / "calendar.toml").write_text('tz = "Nowhere/Land"\nsessions = ["09:30-16:00"]\n')
    res = runner.invoke(app, ["packs", "check", str(broken)])
    assert res.exit_code == 1
    assert "SOURCES.md is missing" in res.output
    assert "Nowhere" in res.output
    res = runner.invoke(app, ["packs", "list"])
    assert res.exit_code == 0
    assert res.output.split()[:2] == ["example", "1.2.0"]
    res = runner.invoke(app, ["packs", "show", "example"])
    assert res.exit_code == 0
    for line in (
        "name: example",
        "version: 1.2.0",
        "base_currency: USD",
        "files: SOURCES.md, calendar.toml, charges.toml, pack.toml",
        "[market.calendar]",
        'tz = "America/New_York"',
        'sessions = ["09:30-16:00"]',
        "holidays = [2025-07-04]",
    ):
        assert line in res.output
    assert runner.invoke(app, ["packs", "show", "nosuch"]).exit_code == 1


def test_list_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.metadata, "entry_points", _no_entry_points)
    res = runner.invoke(app, ["packs", "list"])
    assert res.exit_code == 0
    assert "no packs installed" in res.output


def _with_pack(arts: RunArtifacts, pack: Pack, pack_id: str | None = None) -> RunArtifacts:
    market = arts.config.market.model_copy(update={"pack_id": pack_id or pack.pack_id})
    return replace(arts, config=arts.config.model_copy(update={"market": market}), pack=pack)


def test_pack_not_matching_the_config_is_a_run_error(tmp_path: Path) -> None:
    pack = load_pack(str(_copy(tmp_path)))
    arts = _with_pack(make_artifacts(run_golden()), pack, "other 1.0.0 sha256:" + "0" * 64)
    with pytest.raises(RunError, match=r"not the config's market\.pack_id"):
        write_run(tmp_path / "runs", RID, arts)
    assert list((tmp_path / "runs").iterdir()) == []


def test_pack_changed_after_load_is_a_run_error(tmp_path: Path) -> None:
    pack = load_pack(str(_copy(tmp_path)))
    (pack.root / "SOURCES.md").write_bytes(b"edited")
    arts = _with_pack(make_artifacts(run_golden()), pack)
    with pytest.raises(RunError, match="changed since it was loaded"):
        write_run(tmp_path / "runs", RID, arts)
    assert list((tmp_path / "runs").iterdir()) == []  # no run dir, no temp dir


def test_explicit_pack_layer_with_a_pack_ref_is_refused() -> None:
    with pytest.raises(ConfigError, match="not both"):
        load_config_layers(None, [*BASE, f"market.pack={FIXTURE}"], pack={})
    with pytest.raises(ConfigError, match=r"market\.pack"):
        RunConfig.model_validate(
            {
                "run": {"strategy": "x", "start": "2022-01-01", "end": "2022-02-01"},
                "market": {"pack": "x"},
            }
        )


def test_pack_name_charset(tmp_path: Path) -> None:
    p = _copy(tmp_path)
    (p / "pack.toml").write_text((p / "pack.toml").read_text().replace('"example"', '"a b/c"'))
    assert any("pack.name" in x for x in check_pack(p))


def test_check_with_nothing_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.metadata, "entry_points", _no_entry_points)
    res = runner.invoke(app, ["packs", "check"])
    assert res.exit_code == 0
    assert "no packs installed" in res.output


def test_list_survives_a_broken_entry_point(
    tmp_path: Path, installed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def two(**_: object) -> list[_EP]:
        return [_EP("broken", "no_such_module_xyz"), _EP("example", "fakepack")]

    monkeypatch.setattr(importlib.metadata, "entry_points", two)
    res = runner.invoke(app, ["packs", "list"])
    assert res.exit_code == 1
    assert "broken" in res.output
    assert "example  1.2.0" in res.output


@pytest.mark.parametrize(
    ("version", "ok"),
    [
        ("1.2.3-alpha.1+001", True),
        ("0.0.0-0.x-y", True),
        ("01.2.3", False),
        ("1.2.3-01", False),
        ("1.2.3-alpha..1", False),
        ("1.2.3+", False),
    ],
)
def test_semver_grammar(tmp_path: Path, version: str, ok: bool) -> None:
    p = _copy(tmp_path)
    (p / "pack.toml").write_text((p / "pack.toml").read_text().replace("1.2.0", version))
    assert (not any("semver" in x for x in check_pack(p))) == ok


def test_show_prints_valid_toml_for_any_value(tmp_path: Path) -> None:
    p = _copy(tmp_path)
    (p / "pack.toml").write_text((p / "pack.toml").read_text().replace('"USD"', '"\U0001fa99"'))
    (p / "calendar.toml").write_text('tz = "UTC"\nsessions = [09:30:00]\n')
    res = runner.invoke(app, ["packs", "show", str(p)])
    assert res.exit_code == 0
    body = res.output[res.output.index("[run]") : res.output.index("charges:")]
    assert tomllib.loads(body) == {
        "run": {"base_currency": "\U0001fa99"},
        "market": {"calendar": {"tz": "UTC", "sessions": [time(9, 30)]}},
    }


def test_namespace_package_is_refused(installed: None, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_folder(_: object) -> object:
        return object()  # what a namespace or zipped package gives: not a Path

    monkeypatch.setattr(importlib.resources, "files", no_folder)
    with pytest.raises(ConfigError, match="regular package folder"):
        load_pack("example")


def test_pack_loads_charges(tmp_path: Path) -> None:
    p = load_pack(str(FIXTURE))
    assert [(r.name, r.origin, r.index) for r in p.charges] == [
        ("brokerage", "pack", 0),
        ("brokerage", "pack", 1),
        ("sales_tax", "pack", 2),
    ]
    assert [r.rate for r in p.charges] == [
        pytest.approx(0.0003, abs=1e-12),
        pytest.approx(0.0004, abs=1e-12),
        pytest.approx(0.18, abs=1e-12),
    ]
    plain = _copy(tmp_path)
    (plain / "charges.toml").unlink()
    assert load_pack(str(plain)).charges == ()


def test_bad_charges_file(tmp_path: Path) -> None:
    p = _copy(tmp_path)
    (p / "charges.toml").write_text("other = 1\n")
    with pytest.raises(ConfigError, match=r"charges.toml may only hold"):
        load_pack(str(p))
    (p / "charges.toml").write_text('charges = "x"\n')
    with pytest.raises(ConfigError, match=r"charges.toml: charges must be an array"):
        load_pack(str(p))
    (p / "charges.toml").write_text("[[charges]]\nname = 'a'\n")
    with pytest.raises(ConfigError, match=r"charges.toml: charges\[0\] \(a\): missing"):
        load_pack(str(p))
    (p / "charges.toml").write_text("[[charges\n")
    with pytest.raises(ConfigError, match=r"bad charges\.toml"):
        load_pack(str(p))
    assert any("charges.toml" in x for x in check_pack(p))


def test_check_pack_reports_overlap(tmp_path: Path) -> None:
    p = _copy(tmp_path)
    assert check_pack(p) == []
    with (p / "charges.toml").open("a") as fh:
        fh.write(
            "[[charges]]\nname = 'brokerage'\napplies_to = ['*']\nside = 'buy'\n"
            "on = 'notional'\nrate = 0.5\neffective_from = 2024-01-01\nsource = 's'\n"
        )
    problems = check_pack(p)
    assert len(problems) == 1
    assert "charges[0] (brokerage) and charges[3] (brokerage) overlap" in problems[0]
    res = runner.invoke(app, ["packs", "check", str(p)])
    assert res.exit_code == 1
    assert "overlap" in res.output


def test_check_pack_reports_missing_source(tmp_path: Path) -> None:
    p = _copy(tmp_path)
    with (p / "charges.toml").open("a") as fh:
        fh.write("[[charges]]\nname = 'x'\napplies_to = ['*']\nside = 'buy'\n")
        fh.write("on = 'notional'\nrate = 0.5\neffective_from = 2024-01-01\n")
    assert any("charges[3] (x): source is required" in x for x in check_pack(p))


def test_show_on_date_lists_rows_in_force() -> None:
    before = runner.invoke(app, ["packs", "show", str(FIXTURE), "--on", "2025-03-31"])
    after = runner.invoke(app, ["packs", "show", str(FIXTURE), "--on", "2025-04-01"])
    allrows = runner.invoke(app, ["packs", "show", str(FIXTURE)])
    assert before.exit_code == after.exit_code == allrows.exit_code == 0
    assert "charges in force on 2025-03-31:" in before.output
    assert "rate = 0.0003" in before.output
    assert "rate = 0.0004" not in before.output
    assert "rate = 0.0004" in after.output
    assert "rate = 0.0003" not in after.output
    assert "sales_tax" in before.output
    assert "sales_tax" in after.output
    assert "rate = 0.0003" in allrows.output
    assert "rate = 0.0004" in allrows.output
    none = runner.invoke(app, ["packs", "show", str(FIXTURE), "--on", "2019-01-01"])
    assert "(none)" in none.output.split("charges in force")[1]
    bad = runner.invoke(app, ["packs", "show", str(FIXTURE), "--on", "soon"])
    assert bad.exit_code == 1


def test_a_pack_with_overlapping_rows_loads_and_is_reported_by_check(tmp_path: Path) -> None:
    p = _copy(tmp_path)
    with (p / "charges.toml").open("a") as fh:
        fh.write(
            "[[charges]]\nname = 'brokerage'\napplies_to = ['*']\nside = 'buy'\n"
            "on = 'notional'\nrate = 0.5\neffective_from = 2024-01-01\nsource = 's'\n"
        )
    assert len(load_pack(str(p)).charges) == 4  # still inspectable
    for command in ("list", "show"):
        args = ["packs", command] + ([str(p)] if command == "show" else [])
        res = runner.invoke(app, args)
        assert res.exit_code == 0, res.output
    assert sum("overlap" in x for x in check_pack(p)) == 1
    with pytest.raises(ConfigError, match=r"\(brokerage\) and .*\(brokerage\) overlap"):
        load_config(None, [*BASE, "costs.fees=charges", f"market.pack='{p}'"])


@pytest.mark.parametrize("name", ["pack.toml", "calendar.toml", "charges.toml"])
def test_big_int_in_a_pack_file_is_a_config_error(tmp_path: Path, name: str) -> None:
    p = _copy(tmp_path)
    (p / name).write_text("x = " + "9" * 5000 + "\n")
    with pytest.raises(ConfigError, match=rf"bad {name}"):
        load_pack(str(p))
    assert any(f"bad {name}" in x for x in check_pack(p))


def test_very_long_key_in_a_pack_calendar_is_a_config_error(tmp_path: Path) -> None:
    p = _copy(tmp_path)
    (p / "calendar.toml").write_text("[" + ".".join(["a"] * 995) + "]\nx = 1\n")
    with pytest.raises(ConfigError, match="nested too deeply"):
        load_config(None, [*BASE, f"market.pack='{p}'"])
