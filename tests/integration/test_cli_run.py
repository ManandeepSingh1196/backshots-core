"""bt run / bt show through typer's CliRunner (ticket T029)."""

import json
import math
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from shutil import copytree
from typing import cast

import pytest
from typer.testing import CliRunner

import bt.cli.run as cli_run
import bt.engine.backtest as bt_backtest
from bt.cli.main import app
from bt.core.errors import RunError, StrategyError
from bt.data.catalog import Catalog
from bt.research.simulate import simulate
from bt.runs.config import _saved_leaves  # pyright: ignore[reportPrivateUsage]
from bt.runs.frames import EQUITY_SCHEMA
from bt.runs.reader import read_run
from bt.runs.writer import RUN_FILES
from bt.strategy.registry import get_strategy
from tests.support.buy_once import BuyOnce
from tests.support.make_golden_fixture import FIXTURE_DIR
from tests.support.tax_settings import PER_DISPOSAL_SET

TOL = 1e-9
CONFIG = """
[run]
strategy = "test_buy_once"
start = 2024-01-01
end = 2024-01-05
initial_equity = 1000
report_currency = "INR"
report_fx = 85

[universe]
symbols = ["BBBUSDT", "AAAUSDT"]
kind = "spot"

[params]
buys = { AAAUSDT = 5.0 }

[costs.slippage]
model = "fixed_bps"
bps = 10

[costs.tax]
model = "none"
"""

runner = CliRunner()


def test_buy_once_registered() -> None:
    assert get_strategy("test_buy_once") is BuyOnce


@pytest.fixture
def cfg_file(tmp_path: Path) -> Path:
    p = tmp_path / "run.toml"
    p.write_text(CONFIG)
    return p


def visible(runs: Path) -> list[Path]:
    return [p for p in runs.iterdir() if not p.name.startswith(".")] if runs.exists() else []


def run_args(cfg: Path, tmp: Path, *extra: str) -> list[str]:
    return [
        "run",
        "--config",
        str(cfg),
        "--data-dir",
        str(FIXTURE_DIR),
        "--runs-dir",
        str(tmp / "runs"),
        *extra,
    ]


def test_run_from_config(cfg_file: Path, tmp_path: Path) -> None:
    res = runner.invoke(app, run_args(cfg_file, tmp_path))
    assert res.exit_code == 0, res.output
    dirs = visible(tmp_path / "runs")
    assert len(dirs) == 1
    for name in RUN_FILES:
        assert (dirs[0] / name).stat().st_size > 0
    report = (dirs[0] / "report.txt").read_text()
    assert report.rstrip("\n") in res.stdout
    assert res.stdout.rstrip("\n").splitlines()[-1] == f"run dir: {dirs[0]}"
    metrics = json.loads((dirs[0] / "metrics.json").read_text())
    assert metrics["total_return_after_tax"] == pytest.approx(0.05784006, abs=TOL)


def test_base_currency_is_optional(cfg_file: Path, tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    copytree(FIXTURE_DIR.parent / "golden_listing", data_dir)
    catalog = Catalog(data_dir)
    instruments, fetched_at = catalog.read_instruments()
    catalog.write_instruments(
        tuple(replace(i, quote="EUR") if i.symbol == "AAAUSDT" else i for i in instruments),
        fetched_at,
    )
    args = run_args(
        cfg_file,
        tmp_path,
        "--set",
        'universe.symbols=["AAAUSDT"]',
        "--set",
        "run.start=2024-03-01",
        "--set",
        "run.end=2024-03-06",
    )
    args[args.index("--data-dir") + 1] = str(data_dir)
    runs = tmp_path / "runs"

    legacy = runner.invoke(app, args)
    assert legacy.exit_code == 0, legacy.output
    (legacy_dir,) = visible(runs)
    old = read_run(legacy_dir)
    assert old.meta.hash8 == "20253abe"  # captured before adding run.base_currency
    assert old.config.run.base_currency is None
    assert "base_currency" not in (legacy_dir / "config.toml").read_text()
    assert math.isfinite(old.metrics["benchmark_total_return"])

    matching = runner.invoke(app, [*args, "--set", "run.base_currency=EUR"])
    assert matching.exit_code == 0, matching.output
    (matching_dir,) = [path for path in visible(runs) if path != legacy_dir]
    data = read_run(matching_dir)
    assert data.config.run.base_currency == "EUR"
    assert data.meta.hash8 != old.meta.hash8
    # Five units cost 5 * 10.01 and return 5 * 9.99 at the final close. Fees and tax are zero.
    # While held, the five units mark at 50. Buying and selling each cost 0.05 in slippage.
    marked_equity = [1000.0, *([999.95] * 4), 999.90]
    expected = {
        "equity_pre_tax": marked_equity,
        "equity_after_tax": marked_equity,
        "cash": [1000.0, *([949.95] * 4), 999.90],
        "gross_exposure": [0.0, *([50.0] * 4), 0.0],
        "net_exposure": [0.0, *([50.0] * 4), 0.0],
        "drawdown": [0.0, *([-0.00005] * 4), -0.0001],
        "realized_pnl": [*([0.0] * 5), -0.10],
        "fees_paid": [0.0] * 6,
        "slippage_paid": [0.0, *([0.05] * 4), 0.10],
        "funding_paid": [0.0] * 6,
        "tax_paid": [0.0] * 6,
        "withheld_held": [0.0] * 6,
    }
    start = datetime(2024, 3, 1, tzinfo=UTC)
    for equity in (old.equity, data.equity):
        assert dict(equity.schema) == dict(EQUITY_SCHEMA)
        assert equity["ts"].to_list() == [start + timedelta(days=i) for i in range(6)]
        assert equity["close_ts"].to_list() == [start + timedelta(days=i) for i in range(1, 7)]
        for column, values in expected.items():
            assert equity[column].to_list() == pytest.approx(values, rel=0, abs=TOL), column
    assert math.isnan(data.metrics["benchmark_total_return"])
    assert math.isnan(
        simulate(data.config, data_dir=data_dir, access="validation").metrics[
            "benchmark_total_return"
        ]
    )

    mismatch = runner.invoke(app, [*args, "--set", "run.base_currency=USDT"])
    assert mismatch.exit_code == 2, mismatch.output
    assert "run.base_currency 'USDT' does not match AAAUSDT quote currency 'EUR'" in mismatch.output
    assert set(visible(runs)) == {legacy_dir, matching_dir}


def test_overrides_and_positional_strategy(tmp_path: Path) -> None:
    res = runner.invoke(
        app,
        [
            "run",
            "test_buy_once",
            "--set",
            "run.start=2024-01-01",
            "--set",
            "run.end=2024-01-05",
            "--set",
            'universe.symbols=["AAAUSDT"]',
            "--set",
            "params.buys={AAAUSDT=5.0}",
            "--set",
            "run.initial_equity=1000",
            "--set",
            'run.report_currency="INR"',
            "--set",
            "run.report_fx=85",
            "--set",
            "costs.slippage.bps=10",
            "--set",
            "costs.tax.model=none",
            "--data-dir",
            str(FIXTURE_DIR),
            "--runs-dir",
            str(tmp_path / "runs"),
        ],
    )
    assert res.exit_code == 0, res.output
    (d,) = visible(tmp_path / "runs")
    assert 'symbols = ["AAAUSDT"]' in (d / "config.toml").read_text()
    data = read_run(d)
    assert data.equity["equity_after_tax"].to_list() == pytest.approx(
        [1000.0, 1028.97949, 1038.97949, 1048.97949, 1057.84006], abs=TOL
    )
    assert data.metrics["final_equity_report_after_tax"] == pytest.approx(89916.4051, abs=1e-4)
    assert data.metrics["missing_bars"] == pytest.approx(0.0, abs=TOL)


@pytest.mark.parametrize(
    "extra",
    [
        ["--set", "run.foo=1"],
        ["--set", "nonsense"],
        ["nope"],
        ["--set", "params.zz=1"],
        ["--config", "MISSING"],
        ["--set", "engine.max_drawdown_kill=2"],
    ],
)
def test_exit_2(extra: list[str], cfg_file: Path, tmp_path: Path) -> None:
    extra = [str(tmp_path / "missing.toml") if x == "MISSING" else x for x in extra]
    args = run_args(cfg_file, tmp_path)
    if "--config" in extra:  # drop the valid --config pair so the missing file is the only --config
        args = args[:1] + args[3:]
    res = runner.invoke(app, [*args, *extra])
    assert res.exit_code == 2, res.output
    assert "error:" in res.output
    assert visible(tmp_path / "runs") == []


def test_exit_1_empty_data_dir(cfg_file: Path, tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    args = run_args(cfg_file, tmp_path)
    args[args.index("--data-dir") + 1] = str(empty)
    res = runner.invoke(app, args)
    assert res.exit_code == 1, res.output
    assert "error:" in res.output
    assert visible(tmp_path / "runs") == []


def test_exit_1_unknown_symbol(cfg_file: Path, tmp_path: Path) -> None:
    res = runner.invoke(app, run_args(cfg_file, tmp_path, "--set", 'universe.symbols=["CCCUSDT"]'))
    assert res.exit_code == 1, res.output
    assert "error:" in res.output
    assert visible(tmp_path / "runs") == []


def test_show(cfg_file: Path, tmp_path: Path) -> None:
    assert runner.invoke(app, run_args(cfg_file, tmp_path)).exit_code == 0
    runs = tmp_path / "runs"
    (d,) = visible(runs)
    report = (d / "report.txt").read_text().rstrip("\n")
    hash8 = d.name.split("_")[-1][:8]
    for ref in (str(d), hash8, "latest"):
        res = runner.invoke(app, ["show", ref, "--runs-dir", str(runs)])
        assert res.exit_code == 0, res.output
        assert report in res.stdout
        assert "differs" not in res.stdout
    res = runner.invoke(app, ["show", "zzzz", "--runs-dir", str(runs)])
    assert res.exit_code == 2
    assert "error:" in res.output


def test_show_notes_stale_report(cfg_file: Path, tmp_path: Path) -> None:
    assert runner.invoke(app, run_args(cfg_file, tmp_path)).exit_code == 0
    (d,) = visible(tmp_path / "runs")
    (d / "report.txt").write_text("old report\n")
    res = runner.invoke(app, ["show", str(d)])
    assert res.exit_code == 0, res.output
    assert "report.txt differs from re-render" in res.stdout


def test_show_latest_picks_later_run(
    cfg_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    times = iter([datetime(2024, 3, 1, tzinfo=UTC), datetime(2024, 3, 2, tzinfo=UTC)] * 2)
    monkeypatch.setattr(bt_backtest, "_utcnow", lambda: next(times))
    runs = tmp_path / "runs"
    assert runner.invoke(app, run_args(cfg_file, tmp_path)).exit_code == 0
    res2 = runner.invoke(app, run_args(cfg_file, tmp_path, "--set", "params.buys={AAAUSDT=4.0}"))
    assert res2.exit_code == 0, res2.output
    first, second = sorted(visible(runs), key=lambda p: p.name)
    h1, h2 = first.name.split("_")[-1][:4], second.name.split("_")[-1][:4]
    assert h1 != h2
    res = runner.invoke(app, ["show", "latest", "--runs-dir", str(runs)])
    assert res.exit_code == 0
    assert (second / "report.txt").read_text().rstrip("\n") in res.stdout


def test_help_lists_commands() -> None:
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0
    for name in ("data", "run", "show"):
        assert name in res.stdout


def test_list_strategies() -> None:
    res = runner.invoke(app, ["list", "strategies"])
    assert res.exit_code == 0, res.output
    lines = res.output.splitlines()
    assert 'test_buy_once  {"buys":{},"warmup":0}' in lines
    names = [ln.split("  ", 1)[0] for ln in lines]
    assert names == sorted(names)


def test_list_strategies_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(sources: object = ()) -> list[tuple[str, type]]:
        raise StrategyError("boom")

    monkeypatch.setattr(cli_run, "list_strategies", boom)
    res = runner.invoke(app, ["list", "strategies"])
    assert res.exit_code == 1
    assert "boom" in res.output


def test_list_no_subcommand() -> None:
    res = runner.invoke(app, ["list"])
    assert "strategies" in res.output
    assert "Traceback" not in res.output


def _spot_args(tmp: Path, *extra: str) -> list[str]:
    sets = [
        "run.start=2024-01-01",
        "run.end=2024-01-05",
        'universe.symbols=["AAAUSDT"]',
        "params.buys={AAAUSDT=5.0}",
        "run.initial_equity=1000",
        'run.report_currency="INR"',
        "run.report_fx=85",
        "costs.slippage.bps=10",
        *extra,
    ]
    args = ["run", "test_buy_once", "--data-dir", str(FIXTURE_DIR), "--runs-dir", str(tmp / "runs")]
    for x in sets:
        args += ["--set", x]
    return args


def test_minimal_spot_config_is_untaxed_by_default(tmp_path: Path) -> None:
    res = runner.invoke(app, _spot_args(tmp_path))
    assert res.exit_code == 0, res.output
    (d,) = visible(tmp_path / "runs")
    assert 'tax = { model = "none" }' in (d / "config.toml").read_text()
    assert "tax: none" in read_run(d).report.splitlines()


def test_per_disposal_spot_run_is_taxed(tmp_path: Path) -> None:
    res = runner.invoke(app, _spot_args(tmp_path, PER_DISPOSAL_SET))
    assert res.exit_code == 0, res.output
    (d,) = visible(tmp_path / "runs")
    assert 'model = "per_disposal"' in (d / "config.toml").read_text()
    report = read_run(d).report
    assert "pending (tax model none)" not in report
    assert "withholding" in report
    assert "tax: per_disposal" in report.splitlines()


EW_ARGS = [
    "--set",
    "run.start=2024-01-01",
    "--set",
    "run.end=2024-01-05",
    "--set",
    'universe.symbols=["AAAUSDT", "BBBUSDT"]',
    "--set",
    "costs.tax.model=none",
]
USER_STRATEGY = """
from pydantic import BaseModel
from bt.strategy.base import NoAction, Strategy
from bt.strategy.registry import register


@register("t079_user")
class UserStrat(Strategy):
    class Params(BaseModel):
        pass

    def on_bar(self, ctx):
        return NoAction()
"""


@pytest.fixture
def fresh_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Empty registry, no example modules cached, cwd without strategies/."""
    from bt.strategy import registry
    from tests.support.examples import EXAMPLES_PREFIX

    monkeypatch.setattr(registry, "_REGISTRY", {})
    monkeypatch.setattr(registry, "_LOADED", {})
    for m in [m for m in sys.modules if m.startswith(EXAMPLES_PREFIX + ".")]:
        monkeypatch.delitem(sys.modules, m)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return cwd


def _ew_run(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "run",
        "equal_weight",
        "--data-dir",
        str(FIXTURE_DIR),
        "--runs-dir",
        str(tmp_path / "runs"),
        *EW_ARGS,
        *extra,
    ]


def test_examples_available_without_strategies_flag(tmp_path: Path, fresh_registry: Path) -> None:
    res = runner.invoke(app, _ew_run(tmp_path))
    assert res.exit_code == 0, res.output


def test_meta_lists_only_the_used_example(tmp_path: Path, fresh_registry: Path) -> None:
    res = runner.invoke(app, _ew_run(tmp_path))
    assert res.exit_code == 0, res.output
    (run_dir,) = visible(tmp_path / "runs")
    meta = json.loads((run_dir / "meta.json").read_text())
    modules = [e["module"] for e in cast("list[dict[str, str]]", meta["strategy_files"])]
    assert modules == ["bt.examples.equal_weight"]


def test_bad_strategies_source_exits_2(tmp_path: Path, fresh_registry: Path) -> None:
    res = runner.invoke(app, _ew_run(tmp_path, "--strategies", str(tmp_path / "nope")))
    assert res.exit_code == 2
    assert "nope" in res.output


def test_strategies_flag_overrides_config_and_round_trips(tmp_path: Path) -> None:
    from bt.cli.run import with_strategies
    from bt.runs.config import config_to_toml, load_config

    cfg = load_config(
        None,
        [
            "run.strategy=test_buy_once",
            "run.start=2024-01-01",
            "run.end=2024-01-05",
            'run.strategies=["a", "b/c"]',
        ],
    )
    assert cfg.run.strategies == ("a", "b/c")
    p = tmp_path / "c.toml"
    p.write_text(config_to_toml(cfg))
    assert load_config(p, []) == cfg
    assert with_strategies(cfg, ["x"]).run.strategies == ("x",)
    assert with_strategies(cfg, None).run.strategies == ("a", "b/c")


def test_meta_strategy_files_hash_and_edit(tmp_path: Path, fresh_registry: Path) -> None:
    import hashlib

    d = tmp_path / "user"
    d.mkdir()
    f = d / "t079_user.py"
    f.write_text(USER_STRATEGY)

    def run_once(tag: str) -> dict[str, object]:
        args = [
            "run",
            "t079_user",
            "--data-dir",
            str(FIXTURE_DIR),
            "--runs-dir",
            str(tmp_path / tag),
            *EW_ARGS,
            "--strategies",
            str(d),
        ]
        res = runner.invoke(app, args)
        assert res.exit_code == 0, res.output
        (run_dir,) = visible(tmp_path / tag)
        return json.loads((run_dir / "meta.json").read_text())

    meta = run_once("r1")
    all_entries = cast("list[dict[str, str]]", meta["strategy_files"])
    entries = all_entries  # a user strategy run lists no bundled example
    assert len(entries) == 1
    assert entries[0]["path"] == str(f.resolve())
    assert entries[0]["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
    first = entries[0]["sha256"]
    f.write_text(USER_STRATEGY + "\n# edited\n")
    for m in [m for m in sys.modules if m.startswith("bt_user_") and m.endswith(".t079_user")]:
        del sys.modules[m]  # a fresh process would import the edited file
    from bt.strategy import registry

    registry._REGISTRY.pop("t079_user")  # pyright: ignore[reportPrivateUsage]
    meta2 = run_once("r2")
    entries2 = [
        e
        for e in cast("list[dict[str, str]]", meta2["strategy_files"])
        if not e["module"].startswith("bt.examples")
    ]
    assert entries2[0]["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
    assert entries2[0]["sha256"] != first


def test_unknown_data_source_fails_the_run(tmp_path: Path) -> None:
    res = runner.invoke(app, _spot_args(tmp_path, "data.source=nope"))
    assert res.exit_code != 0
    assert "nope" in res.output
    assert visible(tmp_path / "runs") == []


def test_named_data_source_is_recorded_in_config_toml(tmp_path: Path) -> None:
    res = runner.invoke(app, _spot_args(tmp_path, "data.source=binance"))
    assert res.exit_code == 0, res.output
    (d,) = visible(tmp_path / "runs")
    assert 'source = "binance"' in (d / "config.toml").read_text()


def test_fresh_cwd_runs_example_by_name(tmp_path: Path, fresh_registry: Path) -> None:
    assert not (fresh_registry / "strategies").exists()
    runs = tmp_path / "runs"
    args = ["run", "buy_hold", "--data-dir", str(FIXTURE_DIR), "--runs-dir", str(runs), *EW_ARGS]
    res = runner.invoke(app, args)
    assert res.exit_code == 0, res.output
    assert len([p for p in runs.iterdir() if p.is_dir()]) == 1
    assert "Drawdown kill switch: off" in res.output


def test_list_strategies_shows_examples(fresh_registry: Path) -> None:
    res = runner.invoke(app, ["list", "strategies"])
    assert res.exit_code == 0, res.output
    for name in ("buy_hold", "ma_cross", "equal_weight"):
        assert f"{name}  (example)" in res.output


def test_user_strategy_named_like_example_errors(tmp_path: Path, fresh_registry: Path) -> None:
    src = tmp_path / "mine"
    src.mkdir()
    user = src / "buy_hold.py"
    user.write_text(USER_STRATEGY.replace("t079_user", "buy_hold"))
    res = runner.invoke(app, _ew_run(tmp_path, "--strategies", str(src)))
    assert res.exit_code == 2, res.output
    out = " ".join(res.output.split())
    assert str(user) in out
    assert "examples" in out
    assert "buy_hold.py" in out


def test_missing_start_is_one_friendly_line(tmp_path: Path, fresh_registry: Path) -> None:
    res = runner.invoke(app, ["run", "buy_hold", "--set", "run.end=2024-01-05"])
    assert res.exit_code == 2, res.output
    out = " ".join(res.output.split())
    assert "run.start" in out
    assert "--set run.start=" in out
    assert "pydantic" not in out
    assert "For further information" not in out


def test_holdout_error_suggests_flag(tmp_path: Path, fresh_registry: Path) -> None:
    args = ["run", "buy_hold", "--set", "run.start=2025-12-01", "--set", "run.end=2026-03-01"]
    res = runner.invoke(app, args)
    assert res.exit_code == 2, res.output
    assert "pass --holdout to `bt run` if you mean it" in " ".join(res.output.split())


def test_run_writes_sources(cfg_file: Path, tmp_path: Path) -> None:
    res = runner.invoke(app, run_args(cfg_file, tmp_path, "--set", "run.seed=5"))
    assert res.exit_code == 0, res.output
    (run_dir,) = visible(tmp_path / "runs")
    data = read_run(run_dir)
    assert data.sources is not None
    assert data.sources["run.seed"] == "set"
    assert data.sources["run.start"] == "config"
    assert data.sources["engine.perp_leverage"] == "default"
    assert list(json.loads((run_dir / "sources.json").read_text())) == sorted(data.sources)
    (run_dir / "sources.json").unlink()  # an old run dir still reads
    assert read_run(run_dir).sources is None


def test_run_hash_unchanged_by_sources(cfg_file: Path, tmp_path: Path) -> None:
    res = runner.invoke(app, run_args(cfg_file, tmp_path))
    assert res.exit_code == 0, res.output
    (run_dir,) = visible(tmp_path / "runs")
    assert read_run(run_dir).meta.hash8 == "220dd932"  # same value on main before T112


def test_sources_match_saved_config_after_resolve(tmp_path: Path) -> None:
    cfg = tmp_path / "r.toml"
    cfg.write_text(
        '[run]\nstrategy = "ma_cross"\nstart = 2024-01-01\nend = 2024-01-05\n'
        '[universe]\nspot = ["AAAUSDT"]\n[params]\nfast = 2\n'
    )
    res = runner.invoke(app, run_args(cfg, tmp_path, "--set", "params.slow=4"))
    assert res.exit_code == 0, res.output
    (run_dir,) = visible(tmp_path / "runs")
    data = read_run(run_dir)
    assert data.sources is not None
    assert set(data.sources) == set(_saved_leaves(data.config))
    assert "universe.spot" not in data.sources
    assert data.sources["universe.symbols"] == "config"
    assert data.sources["universe.kind"] == "config"
    assert data.sources["params.fast"] == "config"
    assert data.sources["params.slow"] == "set"
    assert data.sources["params.alloc"] == "default"  # filled in from the strategy default


def test_strategies_flag_marks_run_strategies_set(tmp_path: Path, fresh_registry: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "t079_user.py").write_text(USER_STRATEGY)
    res = runner.invoke(app, _ew_run(tmp_path, "--strategies", str(src)))
    assert res.exit_code == 0, res.output
    (run_dir,) = visible(tmp_path / "runs")
    sources = read_run(run_dir).sources
    assert sources is not None
    assert sources["run.strategies"] == "set"
    assert sources["run.strategy"] == "set"  # `bt run equal_weight`


def test_bad_sources_values_refused(cfg_file: Path, tmp_path: Path) -> None:
    res = runner.invoke(app, run_args(cfg_file, tmp_path))
    assert res.exit_code == 0, res.output
    (run_dir,) = visible(tmp_path / "runs")
    (run_dir / "sources.json").write_text('{"run.seed": "nowhere"}')
    with pytest.raises(RunError, match=r"sources\.json"):
        read_run(run_dir)
