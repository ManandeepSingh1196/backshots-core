import math
import pickle
import tomllib
from datetime import date
from pathlib import Path

import pytest
from pydantic import BaseModel
from typer.testing import CliRunner

from bt.cli.main import app
from bt.core.errors import BtError, ConfigError, RunError, StrategyError
from bt.core.tax import TaxYear
from bt.research.splits import Splits
from bt.runs.config import (
    AssumedRampConfig,
    CostsSection,
    NoRampConfig,
    NoTaxConfig,
    PerDisposalTaxConfig,
    PluginTaxConfig,
    RunConfig,
    YearlyNetTaxConfig,
    config_to_toml,
    load_config,
    parse_override,
    resolve_config,
    universe_symbols,
)
from bt.strategy import registry
from bt.strategy.base import Intent, NoAction, Strategy
from bt.strategy.context import Context
from bt.strategy.registry import register
from tests.support.tax_settings import PER_DISPOSAL_SET, YEARLY_NET_SET


class CfgTest(Strategy):
    class Params(BaseModel):
        a: int = 1
        b: list[int] = [20, 60]

    def on_bar(self, ctx: Context) -> Intent:
        return NoAction()


class CfgNull(Strategy):
    class Params(BaseModel):
        x: int | None = None

    def on_bar(self, ctx: Context) -> Intent:
        return NoAction()


@pytest.fixture(autouse=True)
def _cfg_strategies_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))  # pyright: ignore[reportPrivateUsage]
    register("cfgtest")(CfgTest)
    register("cfgnull")(CfgNull)


MINIMAL = """
[run]
strategy = "cfgtest"
start = 2024-01-01
end = 2024-01-05
"""

FULL = """
[run]
strategy = "cfgtest"
start = "2020-01-01"
end = "2023-12-31"
timeframe = "1d"
initial_equity = 1000.0
report_currency = "INR"
report_fx = 85.0
close_at_end = true
seed = 7

[universe]
symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]
kind = "spot"

[params]
a = 2
b = [20, 60, 120]

[costs]
fees = "venue"
slippage = { model = "fixed_bps", bps = 5 }
tax = TAX

[engine]
rebalance_band = 0.02
order_ttl_bars = 3
global_max_leverage = 2.0
max_drawdown_kill = 0.40
""".replace(
    "TAX",
    '{ model = "per_disposal", rate = 0.30, surcharge = 0.04, '
    "funding_taxable = true, withholding_rate = 0.01 }",
)

BASE = ["run.strategy=cfgtest", "run.start=2024-01-01", "run.end=2024-01-05"]


def _file(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "c.toml"
    p.write_text(text, encoding="utf-8")
    return p


def _load(tmp_path: Path, text: str, overrides: list[str] | None = None) -> RunConfig:
    return load_config(_file(tmp_path, text), overrides or [])


def test_minimal_defaults(tmp_path: Path) -> None:
    c = _load(tmp_path, MINIMAL)
    assert c.run.timeframe == "1d"
    assert c.run.initial_equity == pytest.approx(10_000.0, abs=1e-9)
    assert c.run.report_currency == "USDT"
    assert c.run.report_fx == pytest.approx(1.0, abs=1e-9)
    assert c.run.seed == 7
    assert c.universe.symbols == ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT")
    assert c.universe.kind == "spot"
    assert c.costs.slippage.bps == pytest.approx(5.0, abs=1e-12)
    assert c.costs.tax == NoTaxConfig()
    assert c.engine.max_drawdown_kill == "off"
    assert c.engine.order_ttl_bars == 3


def test_full_example(tmp_path: Path) -> None:
    c = _load(tmp_path, FULL)
    assert isinstance(c.costs.tax, PerDisposalTaxConfig)
    assert c.costs.tax.rate == pytest.approx(0.30, abs=1e-12)
    assert c.costs.tax.surcharge == pytest.approx(0.04, abs=1e-12)
    assert c.costs.tax.withholding_rate == pytest.approx(0.01, abs=1e-12)
    assert c.run.start == date(2020, 1, 1)


def test_overrides_apply(tmp_path: Path) -> None:
    c = _load(
        tmp_path,
        MINIMAL,
        [
            "params.a=3",
            "run.end=2024-02-01",
            "costs.slippage.bps=10",
            "run.timeframe=4h",
            "engine.max_drawdown_kill=off",
            'universe.symbols=["ETHUSDT","BTCUSDT"]',
        ],
    )
    assert c.params["a"] == 3
    assert isinstance(c.params["a"], int)
    assert c.run.end == date(2024, 2, 1)
    assert c.costs.slippage.bps == pytest.approx(10.0, abs=1e-12)
    assert c.run.timeframe == "4h"
    assert c.engine.max_drawdown_kill == "off"
    assert c.universe.symbols == ("ETHUSDT", "BTCUSDT")


def test_overrides_in_order_and_no_file() -> None:
    c = load_config(None, [*BASE, "run.seed=1", "run.seed=2"])
    assert c.run.seed == 2


def test_leaf_table_replaced(tmp_path: Path) -> None:
    c = _load(tmp_path, FULL, ["costs.slippage={bps=10}"])
    assert c.costs.slippage.bps == pytest.approx(10.0, abs=1e-12)


def test_override_through_non_table(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        _load(tmp_path, MINIMAL, ["run.seed.x=1"])


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a=1", (("a",), 1)),
        ("a.b=0.3", (("a", "b"), 0.3)),
        ("run.strategy=equal_weight", (("run", "strategy"), "equal_weight")),
        ('x="a b"', (("x",), "a b")),
        ("x=true", (("x",), True)),
        ("x=[1,2]", (("x",), [1, 2])),
        ("k==v", None),
        ("x=1d", (("x",), "1d")),
        ("x=2024-01-01", (("x",), date(2024, 1, 1))),
    ],
)
def test_parse_override(raw: str, expected: object) -> None:
    if raw == "k==v":
        with pytest.raises(ConfigError):
            parse_override(raw)
        with pytest.raises(ConfigError):
            parse_override("=v")
        return
    assert parse_override(raw) == expected


@pytest.mark.parametrize("raw", ["novalue", "a.=1", "a=", "a b=1", "=v", "x=1\ny=2", "x=07:32:00"])
def test_parse_override_rejects(raw: str) -> None:
    with pytest.raises(ConfigError):
        parse_override(raw)


def test_parse_override_rejects_datetime() -> None:
    with pytest.raises(ConfigError):
        parse_override("x=2024-01-01T00:00:00Z")


def _bad(tmp_path: Path, text: str, overrides: list[str] | None = None) -> None:
    with pytest.raises(ConfigError):
        _load(tmp_path, text, overrides)


@pytest.mark.parametrize(
    "ov",
    [
        ["run.start=2024-02-01"],
        ['run.timeframe="2h"'],
        ["run.initial_equity=0"],
        ["run.report_fx=true"],
        ["run.report_fx=nan"],
        ["run.report_fx=inf"],
        ["run.report_fx=0"],
        ['run.report_currency="usd"'],
        ['run.report_currency="TOOLONG"'],
        ["run.seed=-1"],
        ["run.seed=true"],
        ["run.seed=1.5"],
        ["run.close_at_end=1"],
        ["run.strategy=Bad"],
        ["run.strategy=bt"],
        ["run.foo=1"],
        ["foo.x=1"],
        ["universe.symbols=[]"],
        ['universe.symbols=["BTCUSDT","BTCUSDT"]'],
        ['universe.symbols=["btc"]'],
        ["universe.kind=margin"],
        ["costs.slippage.bps=10000"],
        ["costs.slippage.bps=-1"],
        ['costs.tax={model="us"}'],
        ['costs.tax={model="per_disposal",rate=1}'],
        ["engine.max_drawdown_kill=0"],
        ["engine.max_drawdown_kill=1.5"],
        ["engine.max_drawdown_kill=no"],
        ["engine.max_drawdown_kill=true"],
        ["engine.order_ttl_bars=0"],
        ["engine.order_ttl_bars=2.5"],
        ["engine.global_max_leverage=0.5"],
        ["engine.rebalance_band=-0.1"],
        ["engine.gap_buffer=-0.1"],
        ["engine.gap_buffer=1.0"],
        ["engine.gap_buffer=true"],
        ["engine.gap_buffer=nan"],
        ["engine.gap_buffer_x=0.1"],
        ["engine.perp_leverage=0.5"],
        ["engine.signal_delay_bars=-1"],
        ["engine.signal_delay_bars=true"],
        ["engine.signal_delay_bars=1.5"],
        ["engine.perp_leverage=true"],
        ["engine.perp_leverage=nan"],
        ["params.d=2024-01-01"],
        ["params.x=nan"],
        ["params.x=[1,inf]"],
        ["run.start=07:32:00"],
        ["run.start=5"],
    ],
)
def test_rejections(tmp_path: Path, ov: list[str]) -> None:
    _bad(tmp_path, MINIMAL, ov)


def test_rejections_files(tmp_path: Path) -> None:
    _bad(tmp_path, MINIMAL + "\n[foo]\nx = 1\n")
    _bad(tmp_path, "[run\nstrategy =")
    _bad(tmp_path, "")  # missing required run section
    with pytest.raises(ConfigError, match="config not found"):
        load_config(tmp_path / "nope.toml")


def test_tax_unknown_model_names_allowed(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="per_disposal"):
        _load(tmp_path, MINIMAL, ['costs.tax={model="us"}'])


def test_string_date_accepted(tmp_path: Path) -> None:
    c = _load(tmp_path, MINIMAL, ['run.start="2024-01-01"'])
    assert c.run.start == date(2024, 1, 1)
    assert load_config(None, ["run.strategy=cfgtest", "run.start=2024-01-01", "run.end=2024-01-01"])


def test_null_params_rejected_at_resolve() -> None:
    c = load_config(None, ["run.strategy=cfgnull", *BASE[1:]])
    with pytest.raises(ConfigError, match="null"):
        resolve_config(c)


def test_null_in_raw_params() -> None:
    with pytest.raises(ConfigError, match="no null"):
        RunConfig.model_validate(
            {
                "run": {"strategy": "cfgtest", "start": "2024-01-01", "end": "2024-01-01"},
                "params": {"x": [{"y": None}]},
            }
        )


def test_unicode_round_trip(tmp_path: Path) -> None:
    c = _load(tmp_path, MINIMAL, ['params.s="x"'])
    c2 = RunConfig.model_validate({**c.model_dump(), "params": {"s": "😀é\n\x01\x7f\u2028"}})
    back = RunConfig.model_validate(tomllib.loads(config_to_toml(c2)))
    assert back == c2
    assert back.params["s"] == "😀é\n\x01\x7f\u2028"


def test_resolve() -> None:
    c = load_config(None, BASE)
    r = resolve_config(c)
    assert r.params == {"a": 1, "b": [20, 60]}
    assert list(r.params) == ["a", "b"]
    assert resolve_config(load_config(None, [*BASE, "params.a=2"])).params == {
        "a": 2,
        "b": [20, 60],
    }
    with pytest.raises(StrategyError):
        resolve_config(load_config(None, [*BASE, "params.zz=1"]))
    with pytest.raises(StrategyError):
        resolve_config(load_config(None, ["run.strategy=nope", *BASE[1:]]))
    s = resolve_config(load_config(None, [*BASE, 'universe.symbols=["XRPUSDT","BTCUSDT"]']))
    assert s.universe.symbols == ("BTCUSDT", "XRPUSDT")
    assert resolve_config(r) == r


def _round_trip_cases(tmp_path: Path) -> list[RunConfig]:
    return [
        _load(tmp_path, MINIMAL),
        _load(tmp_path, FULL),
        _load(
            tmp_path,
            MINIMAL,
            [
                "engine.max_drawdown_kill=off",
                "costs.slippage.bps=1e-05",
                'params.s="q\\"u\\\\o\\te"',
                'params.n={z=1, "a b"=[1.5, {y=true}]}',
                "params.e=[]",
                "params.t={}",
                'universe.symbols=["ETHUSDT","BTCUSDT"]',
            ],
        ),
    ]


def test_toml_round_trip(tmp_path: Path) -> None:
    for c in _round_trip_cases(tmp_path):
        text = config_to_toml(c)
        assert RunConfig.model_validate(tomllib.loads(text)) == c
        assert config_to_toml(c) == text
        assert text.endswith("\n")
        assert not text.endswith("\n\n")
        assert all(line == line.rstrip() for line in text.split("\n"))
        heads = [ln for ln in text.split("\n") if ln.startswith("[")]
        assert heads == [
            "[run]",
            "[universe]",
            "[params]",
            "[costs]",
            "[engine]",
            "[research]",
            "[research.splits]",
            "[research.walk]",
            "[research.gate]",
        ]


def test_resolved_round_trip(tmp_path: Path) -> None:
    r = resolve_config(_load(tmp_path, FULL))
    assert RunConfig.model_validate(tomllib.loads(config_to_toml(r))) == r


def test_special_values_round_trip(tmp_path: Path) -> None:
    c = _round_trip_cases(tmp_path)[2]
    back = RunConfig.model_validate(tomllib.loads(config_to_toml(c)))
    assert back.engine.max_drawdown_kill == "off"
    assert back.costs.slippage.bps == pytest.approx(1e-05, rel=1e-12)
    assert back.params["s"] == 'q"u\\o\te'
    assert math.isfinite(back.costs.slippage.bps)
    assert 'n = { "a b" = [1.5, { y = true }], z = 1 }' in config_to_toml(c)


GOLDEN = """[run]
strategy = "cfgtest"
strategies = []
start = 2024-01-01
end = 2024-01-05
timeframe = "1d"
initial_equity = 10000.0
report_currency = "USDT"
report_fx = 1.0
close_at_end = true
seed = 7

[universe]
symbols = ["BNBUSDT", "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]
kind = "spot"

[params]
a = 1
b = [20, 60]

[costs]
fees = "venue"
slippage = { model = "fixed_bps", bps = 5.0 }
tax = { model = "none" }
ramp = { model = "none" }

[engine]
rebalance_band = 0.02
order_ttl_bars = 3
global_max_leverage = 2.0
max_drawdown_kill = "off"
gap_buffer = 0.005
perp_leverage = 2.0
signal_delay_bars = 0

[research]
regimes = [{ name = "2020-21 bull", start = 2020-01-01, end = 2021-12-31 }, \
{ name = "2022 bear", start = 2022-01-01, end = 2022-12-31 }, \
{ name = "2023-24 recovery", start = 2023-01-01, end = 2024-12-31 }, \
{ name = "2025 (holdout excluded)", start = 2025-01-01, end = 2025-12-31 }]

[research.splits]
design_end = 2023-12-31
validation_end = 2025-12-31

[research.walk]
walk_start = 2022-01-01
train_months = 24
test_months = 6

[research.gate]
min_oos_sharpe = 0.8
max_oos_drawdown = 0.35
min_stress_sharpe = 0.4
max_btc_correlation = 0.5
stability_tolerance = 0.3
min_positive_regimes = 3
"""


def test_golden_toml(tmp_path: Path) -> None:
    assert config_to_toml(resolve_config(_load(tmp_path, MINIMAL))) == GOLDEN


def test_immutable_and_pickle(tmp_path: Path) -> None:
    c = _load(tmp_path, FULL)
    with pytest.raises(ValueError, match="frozen"):
        c.run.seed = 1  # pyright: ignore[reportAttributeAccessIssue]
    assert pickle.loads(pickle.dumps(c)) == c


def test_errors_are_bt_errors() -> None:
    assert issubclass(ConfigError, BtError)
    assert issubclass(RunError, BtError)


@pytest.mark.parametrize("key", ["run.initial_equity", "costs.slippage.bps"])
def test_huge_int_is_config_error(tmp_path: Path, key: str) -> None:
    _bad(tmp_path, MINIMAL, [f"{key}=" + "9" * 400])


def test_undecodable_file_is_config_error(tmp_path: Path) -> None:
    p = tmp_path / "bad.toml"
    p.write_bytes(b"\xff\xfe")
    with pytest.raises(ConfigError):
        load_config(p)


def test_gap_buffer_default_and_round_trip(tmp_path: Path) -> None:
    c = _load(tmp_path, MINIMAL)
    assert c.engine.gap_buffer == pytest.approx(0.005, abs=1e-12)
    c2 = _load(tmp_path, MINIMAL, ["engine.gap_buffer=0.01"])
    back = RunConfig.model_validate(tomllib.loads(config_to_toml(c2)))
    assert back.engine.gap_buffer == pytest.approx(0.01, abs=1e-12)
    assert back == c2


def test_perp_leverage_default_and_round_trip(tmp_path: Path) -> None:
    c = _load(tmp_path, MINIMAL)
    assert c.engine.perp_leverage == pytest.approx(2.0, abs=1e-12)
    for v in ("1.0", "2.0", "5.0"):
        c2 = _load(tmp_path, MINIMAL, [f"engine.perp_leverage={v}"])
        assert c2.engine.perp_leverage == pytest.approx(float(v), abs=1e-12)
        back = RunConfig.model_validate(tomllib.loads(config_to_toml(c2)))
        assert back == c2


def test_tax_and_ramp_default_to_none() -> None:
    c = load_config(None, ["run.strategy=buy_hold", "run.start=2024-01-01", "run.end=2024-02-01"])
    assert c.costs.tax.model == "none"
    assert c.costs.ramp.model == "none"
    assert c.costs.ramp == NoRampConfig()


def test_ramp_assumed_on_request(tmp_path: Path) -> None:
    c = _load(tmp_path, MINIMAL, ['costs.ramp={model="assumed"}'])
    assert c.costs.ramp == AssumedRampConfig(
        on_bps=100.0, off_bps=100.0, label="fiat<->USDT ramp: assumed 1% each way, unverified"
    )


def test_ramp_none_and_rejections(tmp_path: Path) -> None:
    c = _load(tmp_path, MINIMAL, ['costs.ramp={model="none"}'])
    assert c.costs.ramp.model == "none"
    for bad in (
        'costs.ramp={model="assumed",on_bps=10000}',
        'costs.ramp={model="assumed",off_bps=10000}',
        'costs.ramp={model="assumed",on_bps=-1}',
        'costs.ramp={model="assumed",on_bps=true}',
        'costs.ramp={model="assumed",label="  "}',
    ):
        with pytest.raises(ConfigError):
            _load(tmp_path, MINIMAL, [bad])


def test_fees_deductible(tmp_path: Path) -> None:
    assert PD.fees_deductible is False
    c = _load(tmp_path, MINIMAL, ['costs.tax={model="per_disposal",rate=0.3,fees_deductible=true}'])
    assert isinstance(c.costs.tax, PerDisposalTaxConfig)
    assert c.costs.tax.fees_deductible is True


PD = PerDisposalTaxConfig(
    rate=0.30,
    surcharge=0.04,
    withholding_rate=0.01,
    tax_year_start="04-01",
    tax_year_tz="Asia/Kolkata",
)


def test_perp_per_disposal_accepted(tmp_path: Path) -> None:
    c = _load(tmp_path, MINIMAL, ["universe.kind=perp", PER_DISPOSAL_SET])
    assert c.costs.tax == PD
    assert PD.perp_withholding_rate == pytest.approx(0.0, abs=1e-12)
    c = _load(
        tmp_path,
        MINIMAL,
        ["universe.kind=perp", PER_DISPOSAL_SET, "costs.tax.perp_withholding_rate=0.01"],
    )
    assert isinstance(c.costs.tax, PerDisposalTaxConfig)
    assert c.costs.tax.perp_withholding_rate == pytest.approx(0.01, abs=1e-12)
    with pytest.raises(ConfigError):
        _load(tmp_path, MINIMAL, [PER_DISPOSAL_SET, "costs.tax.perp_withholding_rate=1.0"])
    c = _load(tmp_path, MINIMAL, ["universe.kind=perp"])
    assert c.costs.tax.model == "none"
    c = _load(tmp_path, MINIMAL, ["universe.kind=perp", "costs.tax.model=none"])
    assert c.costs.tax.model == "none"
    c = _load(tmp_path, MINIMAL, ["universe.kind=spot", PER_DISPOSAL_SET])
    assert c.costs.tax == PD


def test_override_none_to_per_disposal(tmp_path: Path) -> None:
    c = _load(tmp_path, MINIMAL, [PER_DISPOSAL_SET])
    assert c.costs.tax == PD
    assert isinstance(c.costs.tax, PerDisposalTaxConfig)
    assert c.costs.tax.rate == pytest.approx(0.30, abs=1e-12)
    assert c.costs.tax.surcharge == pytest.approx(0.04, abs=1e-12)
    assert c.costs.tax.withholding_rate == pytest.approx(0.01, abs=1e-12)


def test_tax_defaults_other_than_rate(tmp_path: Path) -> None:
    c = _load(tmp_path, MINIMAL, ['costs.tax={model="per_disposal",rate=0.2}'])
    assert c.costs.tax == PerDisposalTaxConfig(rate=0.2)
    assert isinstance(c.costs.tax, PerDisposalTaxConfig)
    assert c.costs.tax.surcharge == pytest.approx(0.0, abs=1e-12)
    assert c.costs.tax.withholding_rate == pytest.approx(0.0, abs=1e-12)
    assert c.costs.tax.perp_withholding_rate == pytest.approx(0.0, abs=1e-12)
    assert (c.costs.tax.tax_year_start, c.costs.tax.tax_year_tz) == ("01-01", "UTC")
    assert c.costs.tax.funding_taxable is True
    assert c.costs.tax.fees_deductible is False
    assert c.costs.tax.tax_year() == TaxYear(1, 1, "UTC")
    y = _load(tmp_path, MINIMAL, ['costs.tax={model="yearly_net",rate=0.2,carry_forward_years=2}'])
    assert y.costs.tax == YearlyNetTaxConfig(rate=0.2, carry_forward_years=2)


@pytest.mark.parametrize(
    "tax",
    [
        'costs.tax={model="per_disposal"}',
        'costs.tax={model="per_disposal",surcharge=0.04}',
        'costs.tax={model="yearly_net",carry_forward_years=4}',
        'costs.tax={model="yearly_net",rate=0.3}',
    ],
)
def test_rate_and_carry_forward_years_are_required(tmp_path: Path, tax: str) -> None:
    with pytest.raises(ConfigError, match="missing required key"):
        _load(tmp_path, MINIMAL, [tax])


@pytest.mark.parametrize("model", ["per_disposal", "yearly_net"])
@pytest.mark.parametrize(
    "extra",
    [
        'tax_year_start="13-01"',
        'tax_year_start="02-30"',
        'tax_year_start="02-29"',
        'tax_year_start="April"',
        'tax_year_start="4-1"',
        'tax_year_tz="Mars/Olympus"',
    ],
)
def test_invalid_tax_year_is_a_config_error(tmp_path: Path, model: str, extra: str) -> None:
    carry = ",carry_forward_years=1" if model == "yearly_net" else ""
    with pytest.raises(ConfigError):
        _load(tmp_path, MINIMAL, [f'costs.tax={{model="{model}",rate=0.3{carry},{extra}}}'])


@pytest.mark.parametrize(
    ("tax", "old", "new"),
    [
        ('{model="india_vda"}', "india_vda", "per_disposal"),
        (
            '{model="india_spec_business",rate=0.3,carry_forward_years=4}',
            "india_spec_business",
            "yearly_net",
        ),
        ('{model="per_disposal",rate=0.3,cess=0.04}', "cess", "surcharge"),
        ('{model="per_disposal",rate=0.3,tds_rate=0.01}', "tds_rate", "withholding_rate"),
        (
            '{model="per_disposal",rate=0.3,perp_tds_rate=0.01}',
            "perp_tds_rate",
            "perp_withholding_rate",
        ),
        ('{model="per_disposal",rate=0.3,perp_taxed_as_vda=true}', "perp_taxed_as_vda", "removed"),
    ],
)
def test_old_tax_names_give_a_rename_hint(tmp_path: Path, tax: str, old: str, new: str) -> None:
    with pytest.raises(ConfigError, match=rf"(?s){old}.*{new}.*CHANGELOG 0\.3\.0"):
        _load(tmp_path, MINIMAL, [f"costs.tax={tax}"])


def test_missing_key_hint_has_no_union_tag(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as err:
        _load(tmp_path, MINIMAL, ['costs.tax={model="per_disposal"}'])
    msg = str(err.value)
    assert "costs.tax.rate" in msg
    assert "--set costs.tax.rate=VALUE" in msg
    assert "per_disposal.rate" not in msg


def test_ramp_and_fees_round_trip(tmp_path: Path) -> None:
    for ov in (
        [],
        ['costs.ramp={model="none"}'],
        ['costs.ramp={model="assumed",on_bps=50.5,off_bps=0,label="x \\"q\\""}'],
        ['costs.tax={model="per_disposal",rate=0.3,fees_deductible=true}'],
    ):
        c = _load(tmp_path, MINIMAL, ov)
        assert RunConfig.model_validate(tomllib.loads(config_to_toml(c))) == c


def test_costs_section_tax_defaults_to_none() -> None:
    assert CostsSection().tax == NoTaxConfig()
    assert CostsSection().ramp == NoRampConfig()


PLUGIN_SET = 'costs.tax={model="plugin",target="pkg.mod:make",params={rate=0.1,tags=["a"]}}'


def test_plugin_tax_config_round_trips(tmp_path: Path) -> None:
    c = _load(tmp_path, MINIMAL, [PLUGIN_SET])
    assert isinstance(c.costs.tax, PluginTaxConfig)
    assert c.costs.tax.target == "pkg.mod:make"
    assert RunConfig.model_validate(tomllib.loads(config_to_toml(c))) == c


@pytest.mark.parametrize("target", ["nocolon", "a.b:", ":f", "a-b:f", "a:b:c", "a..b:f"])
def test_plugin_target_syntax_rejected(tmp_path: Path, target: str) -> None:
    with pytest.raises(ConfigError):
        _load(tmp_path, MINIMAL, [f'costs.tax={{model="plugin",target="{target}"}}'])


def test_plugin_on_perp_accepted(tmp_path: Path) -> None:
    c = _load(tmp_path, MINIMAL, ["universe.kind=perp", PLUGIN_SET])
    assert c.costs.tax.model == "plugin"


def test_data_source_defaults_to_none_and_is_omitted(tmp_path: Path) -> None:
    c = _load(tmp_path, MINIMAL)
    assert c.data.source is None
    assert "data" not in c.model_dump(mode="json")
    assert "[data]" not in config_to_toml(c)


def test_data_source_round_trips_and_is_in_the_dump(tmp_path: Path) -> None:
    c = _load(tmp_path, MINIMAL, ["data.source=mydata"])
    assert c.data.source == "mydata"
    assert c.model_dump(mode="json")["data"] == {"source": "mydata"}
    text = config_to_toml(c)
    assert '[data]\nsource = "mydata"' in text
    back = load_config(_file(tmp_path, text), [])
    assert back == c


@pytest.mark.parametrize("bad", ["Bad!", "UP", "-x", "a b", ""])
def test_data_source_must_match_pattern(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ConfigError):
        _load(tmp_path, MINIMAL, [f'data.source="{bad}"'])


def _research_bad(tmp_path: Path, overrides: list[str]) -> None:
    with pytest.raises(ConfigError):
        _load(tmp_path, MINIMAL, overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        # overlapping
        [
            'research.regimes=[{name="a", start=2020-01-01, end=2020-12-31},'
            ' {name="b", start=2020-12-31, end=2021-12-31}]'
        ],
        # unsorted
        [
            'research.regimes=[{name="b", start=2021-01-01, end=2021-12-31},'
            ' {name="a", start=2020-01-01, end=2020-12-31}]'
        ],
        # duplicate names
        [
            'research.regimes=[{name="a", start=2020-01-01, end=2020-12-31},'
            ' {name="a", start=2021-01-01, end=2021-12-31}]'
        ],
        # empty name
        ['research.regimes=[{name=" ", start=2020-01-01, end=2020-12-31}]'],
        # start after end
        ['research.regimes=[{name="a", start=2021-01-01, end=2020-12-31}]'],
        ["research.regimes=[]"],
        ["research.gate.min_positive_regimes=5"],  # 4 default regimes
        ["research.splits.design_end=2025-12-31"],  # == validation_end
        ["research.splits.design_end=2026-01-01"],
        ["research.walk.train_months=0"],
        ["research.walk.test_months=0"],
        ["research.gate.max_oos_drawdown=0"],
        ["research.gate.max_btc_correlation=1.5"],
        ["research.gate.stability_tolerance=-0.1"],
    ],
)
def test_research_config_errors(tmp_path: Path, overrides: list[str]) -> None:
    _research_bad(tmp_path, overrides)


def test_research_defaults_equal_todays_constants(tmp_path: Path) -> None:
    from bt.research.gate import GATE_THRESHOLDS
    from bt.research.gate_run import GatePlan
    from bt.research.splits import DEFAULT_SPLITS, REGIMES
    from bt.runs.config import gate_plan, gate_thresholds, regimes_of

    c = _load(tmp_path, MINIMAL)
    assert Splits.from_config(c) == DEFAULT_SPLITS
    assert gate_thresholds(c) == GATE_THRESHOLDS
    assert gate_plan(c) == GatePlan()
    assert regimes_of(c) == REGIMES


CUSTOM_SPLITS = [
    "research.splits.design_end=2020-12-31",
    "research.splits.validation_end=2021-12-31",
]


def test_custom_splits_load_with_default_regimes_and_walk(tmp_path: Path) -> None:
    from bt.runs.config import gate_plan, regimes_of

    c = _load(tmp_path, MINIMAL, CUSTOM_SPLITS)
    assert Splits.from_config(c) == Splits(date(2020, 12, 31), date(2021, 12, 31))
    with pytest.raises(ConfigError, match="walk_start"):
        gate_plan(c)
    with pytest.raises(ConfigError, match="regime"):
        regimes_of(c)


def test_gate_plan_without_a_fold_is_config_error(tmp_path: Path) -> None:
    from bt.runs.config import gate_plan

    c = _load(tmp_path, MINIMAL, ["research.walk.walk_start=2025-01-01"])
    with pytest.raises(ConfigError, match="no walk-forward fold"):
        gate_plan(c)


def test_custom_regimes_and_walk_make_the_plan_valid(tmp_path: Path) -> None:
    from bt.runs.config import gate_plan, gate_thresholds, regimes_of

    c = _load(
        tmp_path,
        MINIMAL,
        [
            *CUSTOM_SPLITS,
            'research.regimes=[{name="a", start=2019-01-01, end=2020-06-30},'
            ' {name="b", start=2020-07-01, end=2021-12-31}]',
            "research.walk.walk_start=2019-01-01",
            "research.walk.train_months=12",
            "research.walk.test_months=3",
            "research.gate.min_positive_regimes=1",
        ],
    )
    plan = gate_plan(c)
    assert (plan.walk_start, plan.walk_end) == (date(2019, 1, 1), date(2021, 12, 31))
    assert (plan.train_months, plan.test_months) == (12, 3)
    assert [r.name for r in regimes_of(c)] == ["a", "b"]
    th = gate_thresholds(c)
    assert th.n_regimes == 2
    assert th.min_positive_regimes == 1


def test_gate_override_reaches_thresholds(tmp_path: Path) -> None:
    from bt.runs.config import gate_thresholds

    c = _load(tmp_path, MINIMAL, ["research.gate.min_oos_sharpe=0.5"])
    assert gate_thresholds(c).min_oos_sharpe == pytest.approx(0.5, abs=1e-12)


def test_custom_research_round_trips(tmp_path: Path) -> None:
    c = _load(
        tmp_path,
        MINIMAL,
        [
            *CUSTOM_SPLITS,
            'research.regimes=[{name="a \\"q\\"", start=2019-01-01, end=2020-06-30},'
            ' {name="b", start=2020-07-01, end=2021-12-31}]',
            "research.walk.walk_start=2019-01-01",
            "research.walk.train_months=12",
            "research.walk.test_months=3",
            "research.gate.min_oos_sharpe=0.55",
            "research.gate.max_oos_drawdown=0.2",
            "research.gate.min_stress_sharpe=0.1",
            "research.gate.max_btc_correlation=0.7",
            "research.gate.stability_tolerance=0.25",
            "research.gate.min_positive_regimes=2",
        ],
    )
    text = config_to_toml(c)
    back = RunConfig.model_validate(tomllib.loads(text))
    assert back == c
    assert back.research.regimes[0].name == 'a "q"'
    assert config_to_toml(back) == text


def test_research_is_always_in_config_toml(tmp_path: Path) -> None:
    assert "[research]" in config_to_toml(_load(tmp_path, MINIMAL))


@pytest.mark.parametrize("key", ["initial_equity_inr=100000", "inr_per_usdt=85"])
def test_removed_inr_keys_are_config_errors(tmp_path: Path, key: str) -> None:
    with pytest.raises(ConfigError, match="initial_equity"):
        _load(tmp_path, MINIMAL, [f"run.{key}"])


def test_usdt_report_currency_needs_unit_fx(tmp_path: Path) -> None:
    _bad(tmp_path, MINIMAL, ["run.report_fx=85"])
    c = _load(tmp_path, MINIMAL, ['run.report_currency="INR"', "run.report_fx=85"])
    assert c.run.report_fx == pytest.approx(85.0, abs=1e-12)


MIXED = [
    *BASE,
    "run.initial_equity=2000",
    'universe.spot=["BTCUSDT"]',
    'universe.perp=["BTCUSDT"]',
    "engine.perp_wallet=1000",
]


def _hash(c: RunConfig) -> str:
    import hashlib

    from bt.runs.fingerprint import canonical_json

    return hashlib.sha256(canonical_json(c.model_dump(mode="json")).encode()).hexdigest()


def test_mixed_config_loads() -> None:
    c = load_config(None, MIXED)
    assert c.universe.spot == ("BTCUSDT",)
    assert c.universe.perp == ("BTCUSDT",)
    assert c.engine.perp_wallet == pytest.approx(1000.0, abs=1e-12)
    assert universe_symbols(c) == (("perp", "BTCUSDT"), ("spot", "BTCUSDT"))
    assert universe_symbols(resolve_config(c)) == universe_symbols(c)


def test_mixed_round_trips_through_toml_and_json() -> None:
    c = resolve_config(load_config(None, MIXED))
    again = RunConfig.model_validate(tomllib.loads(config_to_toml(c)))
    assert again == c
    assert RunConfig.model_validate(c.model_dump(mode="json")) == c
    assert "symbols" not in c.model_dump(mode="json")["universe"]


@pytest.mark.parametrize("explicit", ['universe.kind="spot"', 'universe.symbols=["ETHUSDT"]'])
def test_mixed_with_explicit_classic_form_rejected(explicit: str) -> None:
    with pytest.raises(ConfigError, match=r"universe\.spot"):
        load_config(None, [*BASE, 'universe.spot=["BTCUSDT"]', explicit])
    with pytest.raises(ConfigError, match=r"universe\.symbols"):
        load_config(None, [*BASE, 'universe.perp=["BTCUSDT"]', explicit])


def test_empty_lists_do_not_conflict_with_classic_form() -> None:
    c = load_config(None, [*BASE, "universe.spot=[]", 'universe.kind="perp"'])
    assert universe_symbols(c)[0][0] == "perp"


def test_one_list_resolves_to_classic_form_with_equal_hash() -> None:
    a = resolve_config(load_config(None, [*BASE, 'universe.perp=["BTCUSDT"]']))
    b = resolve_config(
        load_config(None, [*BASE, 'universe.kind="perp"', 'universe.symbols=["BTCUSDT"]'])
    )
    assert a == b
    assert _hash(a) == _hash(b)
    assert a.universe.kind == "perp"
    assert a.universe.symbols == ("BTCUSDT",)
    assert universe_symbols(a) == (("perp", "BTCUSDT"),)
    s = resolve_config(load_config(None, [*BASE, 'universe.spot=["ETHUSDT", "BTCUSDT"]']))
    assert s.universe.kind == "spot"
    assert s.universe.symbols == ("BTCUSDT", "ETHUSDT")


def test_classic_config_dump_has_no_new_keys() -> None:
    dumped = load_config(None, BASE).model_dump(mode="json")
    assert set(dumped["universe"]) == {"symbols", "kind"}
    assert "perp_wallet" not in dumped["engine"]


def test_universe_symbols_classic_sorted() -> None:
    c = load_config(None, [*BASE, 'universe.symbols=["ETHUSDT", "BTCUSDT"]'])
    assert universe_symbols(c) == (("spot", "BTCUSDT"), ("spot", "ETHUSDT"))


def test_perp_wallet_zero_in_mixed_run_rejected() -> None:
    with pytest.raises(ConfigError, match="perp_wallet"):
        load_config(None, [*MIXED[:-1], "engine.perp_wallet=0"])


@pytest.mark.parametrize("wallet", ["2000", "2500", "-1"])
def test_perp_wallet_out_of_range_in_mixed_run_rejected(wallet: str) -> None:
    with pytest.raises(ConfigError, match="perp_wallet"):
        load_config(None, [*MIXED[:-1], f"engine.perp_wallet={wallet}"])


def test_perp_wallet_outside_mixed_run_rejected() -> None:
    with pytest.raises(ConfigError, match="perp_wallet"):
        load_config(None, [*BASE, "engine.perp_wallet=5"])
    with pytest.raises(ConfigError, match="perp_wallet"):
        load_config(None, [*BASE, 'universe.perp=["BTCUSDT"]', "engine.perp_wallet=5"])


@pytest.mark.parametrize("field", ["spot", "perp"])
def test_venue_symbols_validated(field: str) -> None:
    with pytest.raises(ConfigError):
        load_config(None, [*BASE, f'universe.{field}=["BTCUSDT-PERP"]'])
    with pytest.raises(ConfigError, match="unique"):
        load_config(None, [*BASE, f'universe.{field}=["BTCUSDT", "BTCUSDT"]'])


def test_yearly_net_config(tmp_path: Path) -> None:
    for kind in ("spot", "perp"):
        c = _load(tmp_path, MINIMAL, [f"universe.kind={kind}", YEARLY_NET_SET])
        tax = c.costs.tax
        assert tax.model == "yearly_net"
        assert tax.rate == pytest.approx(0.30, abs=1e-12)
        assert tax.surcharge == pytest.approx(0.04, abs=1e-12)
        assert tax.withholding_rate == pytest.approx(0.01, abs=1e-12)
        assert tax.carry_forward_years == 4
    c = _load(
        tmp_path,
        MINIMAL,
        [YEARLY_NET_SET, "costs.tax.carry_forward_years=0"],
    )
    assert c.costs.tax.model == "yearly_net"
    assert c.costs.tax.carry_forward_years == 0
    for bad in (
        "carry_forward_years=-1",
        "rate=1.0",
        "surcharge=-0.1",
        "withholding_rate=1.0",
        "x=1",
    ):
        with pytest.raises(ConfigError):
            _load(tmp_path, MINIMAL, [YEARLY_NET_SET, f"costs.tax.{bad}"])
    # the default stays none
    assert _load(tmp_path, MINIMAL, []).costs.tax.model == "none"


# --------------------------------------------------------------------------- signals


def test_signals_default_empty_and_omitted_from_toml(tmp_path: Path) -> None:
    cfg = _load(tmp_path, MINIMAL, BASE)
    assert cfg.universe.signals == ()
    assert "signals" not in config_to_toml(cfg)
    assert "signals" not in cfg.model_dump(mode="json")["universe"]


def test_signals_accepted_sorted_and_round_trip(tmp_path: Path) -> None:
    cfg = _load(tmp_path, MINIMAL, ['universe.signals=["ETHUSDT-PERP","BTCUSDT-PERP"]'])
    assert resolve_config(cfg).universe.signals == ("BTCUSDT-PERP", "ETHUSDT-PERP")
    again = _load(tmp_path, config_to_toml(cfg))
    assert again.universe.signals == cfg.universe.signals
    assert 'signals = ["ETHUSDT-PERP", "BTCUSDT-PERP"]' in config_to_toml(cfg)


@pytest.mark.parametrize(
    "ov",
    [
        ['universe.kind="perp"', 'universe.signals=["BTCUSDT-PERP"]'],
        ['universe.perp=["ETHUSDT"]', 'universe.signals=["BTCUSDT-PERP"]'],
        ['universe.signals=["BTCUSDT"]'],
        ['universe.signals=["btc-PERP"]'],
        ['universe.signals=["BTCUSDT-PERP","BTCUSDT-PERP"]'],
        ["universe.signals=[1]"],
    ],
)
def test_signals_rejections(tmp_path: Path, ov: list[str]) -> None:
    _bad(tmp_path, MINIMAL, ov)


_DIGITS = "9" * 5000  # past Python's int parsing limit (4300 digits)


@pytest.mark.parametrize(
    "override",
    [
        "params.x=" + "[" * 5000 + "]" * 5000,
        "params.x=" + "{a=" * 400 + "1" + "}" * 400,
        "params.x={" + "a." * 5000 + "a=1}",
        "params." + "a." * 5000 + "a=1",
        "run.seed=" + _DIGITS,
        "run.seed=0x" + "f" * 5000,
    ],
    ids=["list", "inline_table", "dotted_value", "dotted_key", "big_int", "big_hex_int"],
)
def test_bad_set_is_a_one_line_config_error(override: str) -> None:
    base = ["run.strategy=cfg_test", "run.start=2022-01-01", "run.end=2022-02-01"]
    with pytest.raises(ConfigError) as exc:
        load_config(None, [*base, override])
    assert "\n" not in str(exc.value)


@pytest.mark.parametrize("literal", [_DIGITS, "0x" + "f" * 5000], ids=["decimal", "hex"])
def test_big_int_in_config_file_is_config_error(tmp_path: Path, literal: str) -> None:
    _bad(tmp_path, MINIMAL + f"[engine]\norder_ttl_bars = {literal}\n")


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ("2022-01-01", "9999-12-31"),
        ("2022-01-01", "9999-01-01"),
        ("0001-01-01", "2022-01-01"),
        ("0001-12-31", "2022-01-01"),
    ],
)
def test_window_at_the_calendar_limits_is_refused(start: str, end: str) -> None:
    with pytest.raises(ConfigError, match="0002-01-01 and 9998-12-31"):
        load_config(None, ["run.strategy=cfg_test", f"run.start={start}", f"run.end={end}"])


def test_window_just_inside_the_limits_loads() -> None:
    ov = ["run.strategy=cfg_test", "run.start=0002-01-01", "run.end=9998-12-31"]
    assert load_config(None, ov).run.end == date(9998, 12, 31)


@pytest.mark.parametrize(
    "override",
    ["run.end=9999-12-31", "run.seed=" + _DIGITS, "params.x=" + "[" * 5000],
    ids=["end_date", "big_int", "deep"],
)
def test_cli_prints_config_error_without_traceback(tmp_path: Path, override: str) -> None:
    args = ["run", "--data-dir", str(tmp_path), "--runs-dir", str(tmp_path / "runs")]
    for o in ("run.strategy=buy_hold", "run.start=2022-01-01", "run.end=2022-02-01", override):
        args += ["--set", o]
    res = CliRunner().invoke(app, args)
    assert res.exit_code == 2
    assert isinstance(res.exception, SystemExit)
    assert "error: ConfigError" in res.output
    assert "Traceback" not in res.output


_LONG_KEY = ".".join(["a"] * 995)  # under tomllib's 1000-part limit, over the merge's stack


@pytest.mark.parametrize(
    "text",
    [
        f"[{_LONG_KEY}]\nx = 1\n",
        f"[params.{_LONG_KEY}]\nx = 1\n",
        f"[market.calendar]\n{_LONG_KEY} = 1\n",
    ],
    ids=["header", "params_header", "dotted_key"],
)
def test_very_long_key_in_config_file_is_config_error(tmp_path: Path, text: str) -> None:
    p = tmp_path / "long.toml"
    p.write_text(text)
    with pytest.raises(ConfigError, match=r"long\.toml"):
        load_config(p, ["run.strategy=cfg_test", "run.start=2022-01-01", "run.end=2022-02-01"])


def test_validation_end_at_the_calendar_limit_is_refused() -> None:
    base = ["run.strategy=cfg_test", "run.start=2022-01-01", "run.end=2022-02-01"]
    with pytest.raises(ConfigError, match=r"validation_end"):
        load_config(None, [*base, "research.splits.validation_end=9999-01-01"])
    cfg = load_config(None, [*base, "research.splits.validation_end=9998-12-31"])
    assert Splits.from_config(cfg).holdout_start == date(9999, 1, 1)
