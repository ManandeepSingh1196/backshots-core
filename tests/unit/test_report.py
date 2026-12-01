"""Tests for bt.analytics.report."""

import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest
from pydantic import BaseModel

from bt.analytics.metrics import BENCHMARK_KEYS
from bt.analytics.report import (
    NO_RAMP_LINE,
    PRE_TAX_NOTE,
    STALE_DATA_WARNING,
    SURVIVORSHIP_NOTE,
    TAX_NOT_MODELLED,
    TAX_NOTE,
    WARNING_PREFIX,
    _ascii_equity,  # pyright: ignore[reportPrivateUsage]
    delist_note,
    render_report,
)
from bt.core.events import DelistRecord
from bt.runs.config import RunConfig
from bt.runs.fingerprint import SymbolCoverage
from bt.runs.meta import RunMeta
from bt.strategy import registry
from bt.strategy.base import Intent, NoAction, Strategy
from bt.strategy.context import Context
from bt.strategy.registry import register
from tests.support.tax_settings import tax_dict

D1 = datetime(2024, 1, 1, tzinfo=UTC)


class RptTest(Strategy):
    class Params(BaseModel):
        a: int = 1

    def on_bar(self, ctx: Context) -> Intent:
        return NoAction()


@pytest.fixture(autouse=True)
def _rpttest_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))  # pyright: ignore[reportPrivateUsage]
    register("rpttest")(RptTest)


def make_config(end: str = "2024-01-05") -> RunConfig:
    return RunConfig.model_validate(
        {
            "run": {
                "strategy": "rpttest",
                "start": "2024-01-01",
                "end": end,
                "initial_equity": 1000,
                "report_currency": "INR",
                "report_fx": 85,
            },
            "universe": {"symbols": ["AAAUSDT", "BBBUSDT"]},
            "params": {"a": 3},
            "costs": {"slippage": {"bps": 10}, "tax": tax_dict("per_disposal")},
        }
    )


def make_equity() -> pl.DataFrame:
    eq = [1000.0, 1028.97949, 1038.97949, 1048.97949, 1057.84006]
    n = len(eq)
    ts = [D1 + timedelta(days=i) for i in range(n)]
    z = [0.0] * n
    return pl.DataFrame(
        {
            "ts": ts,
            "close_ts": [t + timedelta(days=1) for t in ts],
            "equity_pre_tax": eq,
            "equity_after_tax": eq,
            "cash": eq,
            "gross_exposure": z,
            "net_exposure": z,
            "drawdown": z,
            "realized_pnl": z,
            "fees_paid": z,
            "slippage_paid": z,
            "funding_paid": z,
            "tax_paid": z,
        }
    ).with_columns(pl.col("ts", "close_ts").dt.cast_time_unit("us").dt.replace_time_zone("UTC"))


def make_metrics() -> dict[str, float]:
    m: dict[str, float] = {}
    for sfx in ("pre_tax", "after_tax"):
        m.update(
            {
                f"total_return_{sfx}": 0.05784006,
                f"cagr_{sfx}": 1.5,
                f"vol_annual_{sfx}": 0.2,
                f"sharpe_{sfx}": 2.0,
                f"sortino_{sfx}": 3.0,
                f"max_drawdown_{sfx}": -0.01,
                f"max_drawdown_days_{sfx}": 2.0,
                f"calmar_{sfx}": 4.0,
                f"final_equity_report_{sfx}": 89916.4051,
            }
        )
    m.update(
        {
            "initial_equity_usdt": 1000.0,
            "initial_equity_report": 85000.0,
            "n_bars": 5.0,
            "cost_fees_report": 91.7949,
            "cost_fees_usdt": 1.07994,
            "cost_fees_frac": 0.00107994,
            "cost_slippage_report": 91.8,
            "cost_slippage_usdt": 1.08,
            "cost_slippage_frac": 0.00108,
            "cost_funding_report": 0.0,
            "cost_funding_usdt": 0.0,
            "cost_funding_frac": 0.0,
            "cost_tax_report": 0.0,
            "cost_tax_usdt": 0.0,
            "cost_tax_frac": 0.0,
            "cost_total_report": 183.5949,
            "cost_total_usdt": 2.15994,
            "cost_total_frac": 0.00215994,
            "traded_notional_usdt": 2000.0,
            "turnover_annual": 100.0,
            "exposure_time": 0.5,
            "avg_gross_leverage": 0.5,
            "n_fills": 2.0,
            "n_buys": 1.0,
            "n_sells": 1.0,
            "win_rate": 1.0,
            "avg_trade_pnl_usdt": 57.8,
            "n_orders": 10.0,
            "n_rejected": 0.0,
            "n_canceled": 0.0,
            "n_skipped": 0.0,
            "liquidated": 0.0,
        }
    )
    for k in BENCHMARK_KEYS:
        m[k] = math.nan
    return m


def make_meta(**kw: object) -> RunMeta:
    base = RunMeta(
        run_id="20240101-rpttest-abcd1234",
        strategy="rpttest",
        hash8="abcd1234",
        config_sha256="a" * 64,
        data_sha256="b" * 64,
        git_commit="0123456789abcdef",
        git_dirty=False,
        versions=(("python", "3.12"),),
        started_at=D1,
        finished_at=D1,
        coverage=(
            SymbolCoverage("AAAUSDT", 5, 0, D1, D1 + timedelta(days=4)),
            SymbolCoverage("BBBUSDT", 4, 1, D1, D1 + timedelta(days=4)),
        ),
        killed_at=None,
        liquidated=False,
    )
    return replace(base, **kw)  # pyright: ignore[reportArgumentType]


def render(
    m: dict[str, float] | None = None,
    meta: RunMeta | None = None,
    config: RunConfig | None = None,
    equity: pl.DataFrame | None = None,
    width: int = 100,
) -> str:
    return render_report(
        config or make_config(),
        m or make_metrics(),
        make_equity() if equity is None else equity,
        meta or make_meta(),
        width=width,
    )


def warning_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.startswith(WARNING_PREFIX)]


def test_contents() -> None:
    text = render()
    lines = text.splitlines()
    assert sum("5.78%" in ln for ln in lines if ln.startswith("Total return")) == 1
    total = next(ln for ln in lines if ln.startswith("Total return"))
    assert total.count("5.78%") == 2
    for s in ("91.79", "1.08", "0.108%", "89,916.41", "n/a", SURVIVORSHIP_NOTE):
        assert s in text
    assert "capital 1,000.00 USDT (= 85,000.00 INR at 85 INR/USDT)" in lines
    assert "strategy rpttest  params a=3" in lines
    assert "code 0123456789  hash abcd1234" in lines


def test_section_order() -> None:
    text = render()
    titles = [
        "backshots run ",
        "Performance",
        "Costs",
        "Activity",
        "Yearly returns",
        "Equity curve (after tax, INR)",
        "Warnings",
    ]
    pos = [text.index("\n" + t if i else t) for i, t in enumerate(titles)]
    assert pos == sorted(pos)


def test_cost_table_rows() -> None:
    lines = render().splitlines()
    for label in ("Fees", "Slippage", "Funding", "Tax", "Total"):
        assert sum(ln.startswith(label) for ln in lines) >= 1
    for label in ("Funding", "Tax"):
        row = next(ln for ln in lines if ln.startswith(label + " "))
        assert "0.00" in row
        assert "0.000%" in row


def test_yearly_one_row() -> None:
    lines = render().splitlines()
    i = lines.index("Yearly returns")
    block = lines[i + 1 : lines.index("", i)]
    rows = block[2:]
    assert len(rows) == 1
    assert rows[0].startswith("2024")
    assert rows[0].count("5.78%") == 2


def test_default_warning_is_missing_bar_only() -> None:
    w = warning_lines(render())
    assert len(w) == 1
    assert w[0].startswith("WARNING: BBBUSDT has 1 missing bar(s) between its first and last bar; ")


def test_all_warning_kinds_in_order() -> None:
    m = make_metrics()
    m["liquidated"] = 1.0
    m["n_rejected"] = 1.0
    meta = make_meta(killed_at=D1 + timedelta(days=2), git_dirty=True)
    text = render(m, meta)
    w = warning_lines(text)
    assert len(w) == 5
    assert w[0] == "WARNING: liquidation occurred; the run counts as failed."
    assert w[1] == (
        "WARNING: drawdown kill switch fired at 2024-01-03 00:00; positions were flattened."
    )
    assert "1 of 10 orders rejected or skipped (10.00%)" in w[2]
    assert "BBBUSDT" in w[3]
    assert "dirty" in w[4]


def test_no_warnings() -> None:
    meta = make_meta(coverage=())
    text = render(meta=meta)
    assert warning_lines(text) == []
    assert text.splitlines()[-1] == "No warnings."


def test_reject_fraction_below_threshold() -> None:
    m = make_metrics()
    m["n_rejected"] = 1.0
    m["n_orders"] = 40.0
    assert not any("rejected" in w for w in warning_lines(render(m, make_meta(coverage=()))))


def test_skipped_counts_in_denominator() -> None:
    m = make_metrics()
    m["n_skipped"] = 2.0
    w = warning_lines(render(m, make_meta(coverage=())))
    assert w == ["WARNING: 2 of 12 orders rejected or skipped (16.67%)."]


def test_window_warning() -> None:
    w = warning_lines(render(meta=make_meta(coverage=()), config=make_config(end="2024-01-06")))
    assert w == [
        "WARNING: data covers 2024-01-01 → 2024-01-05, "
        "not the configured window 2024-01-01 → 2024-01-06."
    ]


def test_window_warning_late_start() -> None:
    eq = make_equity().slice(1)
    w = warning_lines(render(meta=make_meta(coverage=()), equity=eq))
    assert len(w) == 1
    assert "data covers 2024-01-02 →" in w[0]


@pytest.mark.parametrize("width", [80, 100, 120])
def test_line_rules(width: int) -> None:
    m = make_metrics()
    m["liquidated"] = 1.0
    meta = make_meta(killed_at=D1, git_dirty=True)
    text = render(m, meta, width=width)
    assert "\x1b" not in text
    assert text.endswith("\n")
    for ln in text.splitlines():
        assert len(ln) <= width
        assert ln == ln.rstrip()


def test_width_too_small() -> None:
    with pytest.raises(ValueError, match="width"):
        render(width=79)


def _days(n: int) -> list[datetime]:
    return [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i) for i in range(n)]


def test_ascii_chart() -> None:
    out = _ascii_equity(_days(5), [100, 110, 99, 108.9, 119.79], 60)
    lines = out.splitlines()
    assert len(lines) == 12
    assert all(len(ln) <= 60 for ln in lines)
    assert "119.8" in out
    assert out == _ascii_equity(_days(5), [100, 110, 99, 108.9, 119.79], 60)
    assert "2024-01-01" in out


def test_ascii_chart_short_window_axis_has_no_repeated_dates() -> None:
    out = _ascii_equity(_days(3), [100, 110, 120], 60)
    labels = out.splitlines()[-1].split()
    assert labels
    assert len(labels) == len(set(labels))
    assert labels[0] == "2024-01-01"


def test_ascii_chart_too_few_points() -> None:
    assert _ascii_equity(_days(1), [1.0], 60) == "(not enough points to plot)"
    assert _ascii_equity([], [], 60) == "(not enough points to plot)"


def test_ascii_chart_leaves_figure_cleared() -> None:
    _ascii_equity(_days(5), [100, 110, 99, 108.9, 119.79], 60)
    out = _ascii_equity(_days(3), [5000, 5010, 5020], 60)
    assert "119.8" not in out
    assert "5020" in out


def test_determinism_and_no_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    a = render()
    b = render()
    assert a == b
    assert capsys.readouterr().out == ""


def test_nan_renders_na() -> None:
    m = make_metrics()
    m["sharpe_after_tax"] = math.nan
    row = next(ln for ln in render(m).splitlines() if ln.startswith("Sharpe"))
    cells = [c.strip() for c in row.split("|")]
    assert cells[1] == "2.00"
    assert cells[2] == "n/a"


def make_perp_config() -> RunConfig:
    cfg = make_config().model_dump(mode="json")
    cfg["universe"]["kind"] = "perp"
    cfg["costs"]["tax"] = {"model": "none"}
    return RunConfig.model_validate(cfg)


def perp_metrics() -> dict[str, float]:
    m = make_metrics()
    m.update(
        {
            "liquidated": 1.0,
            "n_liquidations": 2.0,
            "liquidation_loss_usdt": 499.5,
            "liquidation_loss_report": 42457.5,
            "missing_funding": 3.0,
            "maint_margin_rate": 0.025,
        }
    )
    return m


def test_perp_header_and_warnings() -> None:
    text = render(perp_metrics(), config=make_perp_config())
    assert (
        "Perps: isolated 2x, maint 2.5%, liquidation at bar extremes of trade prices"
        in text.splitlines()
    )
    w = warning_lines(text)
    assert w[0] == (
        "WARNING: liquidation occurred (2 position(s), 499.50 USDT of margin lost); "
        "the run counts as failed."
    )
    assert any(ln.startswith("WARNING: 3 funding event(s) missing") for ln in w)


def test_perp_header_absent_on_spot_and_spot_text_unchanged() -> None:
    text = render()
    assert "Perps:" not in text
    m = make_metrics()
    m.update({"n_liquidations": 0.0, "liquidation_loss_usdt": 0.0, "missing_funding": 0.0})
    assert render(m) == text
    assert not any("funding event" in ln for ln in warning_lines(text))


@pytest.mark.parametrize("width", [80, 100])
def test_perp_line_rules(width: int) -> None:
    text = render(
        perp_metrics(), make_meta(killed_at=D1, git_dirty=True), make_perp_config(), None, width
    )
    assert "\x1b" not in text
    for ln in text.splitlines():
        assert len(ln) <= width
        assert ln == ln.rstrip()


def tax_config(tax: str = "per_disposal", kind: str = "spot", ramp: str = "assumed") -> RunConfig:
    cfg = make_config().model_dump(mode="json")
    cfg["universe"]["kind"] = kind
    cfg["costs"]["tax"] = tax_dict(tax)
    cfg["costs"]["ramp"] = {"model": ramp}
    return RunConfig.model_validate(cfg)


def vda_metrics() -> dict[str, float]:
    m = make_metrics()
    m.update(
        {
            "cost_tax_usdt": 10.92,
            "cost_tax_report": 928.2,
            "cost_tax_frac": 0.01092,
            "tax_effective_rate": 0.312,
            "withheld_held_end_usdt": 0.0,
            "withheld_held_end_report": 0.0,
            "tax_period_2024_usdt": 10.92,
            "withheld_period_2024_usdt": 2.70,
            "withheld_released_period_2024_usdt": 2.70,
            "cost_ramp_report": 2210.10101,
            "fiat_in_report": 101010.10101,
            "ramp_on_frac": 0.01,
            "ramp_off_frac": 0.01,
            "fiat_out_report_pre_tax": 118800.0,
            "fiat_out_report_after_tax": 117000.5,
            "return_after_ramp_pre_tax": 0.17612,
            "return_after_ramp_after_tax": 0.158,
        }
    )
    return m


def test_per_disposal_tax_block() -> None:
    text = render(vda_metrics(), config=tax_config())
    lines = text.splitlines()
    assert "928.20" in text
    fy = [ln for ln in lines if ln.startswith("2024-25")]
    assert fy == [
        "2024-25  tax 928.20 INR  withheld 229.50 INR"
        "  withholding released (for this year) 229.50 INR"
    ]
    assert "2025-26" not in text
    assert TAX_NOTE in " ".join(text.split())
    assert "pre-tax" in text
    assert "after-tax" in text


def test_tax_year_labels_for_both_year_kinds() -> None:
    split = render(vda_metrics(), config=tax_config())  # starts 1 April
    assert any(ln.startswith("2024-25  tax") for ln in split.splitlines())
    assert "tax year" in split.splitlines()
    cfg = make_config().model_dump(mode="json")
    cfg["costs"]["tax"] = {
        **tax_dict("per_disposal"),
        "tax_year_start": "01-01",
        "tax_year_tz": "UTC",
    }
    plain = render(vda_metrics(), config=RunConfig.model_validate(cfg))
    assert any(ln.startswith("2024  tax") for ln in plain.splitlines())
    assert "2024-25" not in plain


def test_report_names_no_country() -> None:
    text = " ".join(render(vda_metrics(), config=tax_config()).split()).lower()
    for word in ("india", "indian", "tds", "cess", "rupee"):
        assert word not in text


def test_ramp_line_label_and_amounts() -> None:
    text = render(vda_metrics(), config=tax_config())
    assert "fiat<->USDT ramp: assumed 1% each way, unverified" in text
    assert "2,210.10" in text
    assert "Result before ramp" in text
    assert "Result after ramp" in text
    assert "118,800.00" in text


def test_ramp_none_line() -> None:
    text = render(vda_metrics(), config=tax_config(ramp="none"))
    assert NO_RAMP_LINE in text
    assert NO_RAMP_LINE == "ramp: none (zero, assumed)"


def test_pre_tax_note_only_when_tax_on() -> None:
    on = render(vda_metrics(), config=tax_config())
    assert PRE_TAX_NOTE in " ".join(on.split())
    off = render(vda_metrics(), config=tax_config("none"))
    assert "separate run with tax off" not in off


def test_spot_tax_none_after_tax_cells_show_pre_tax_values() -> None:
    text = render(vda_metrics(), config=tax_config("none"))
    assert TAX_NOT_MODELLED == "tax not modelled; after-tax = pre-tax"
    for label in ("Total return", "CAGR", "Sharpe", "Max drawdown", "Final equity"):
        row = next(ln for ln in text.splitlines() if ln.startswith(label))
        cells = [c.strip() for c in row.split("|")]
        assert cells[2] == cells[1], label
        assert cells[2] != "n/a", label
    yearly = next(ln for ln in text.splitlines() if ln.startswith("2024 |"))
    cells = [c.strip() for c in yearly.split("|")]
    assert cells[2] == cells[1]
    assert text.count(TAX_NOT_MODELLED) == 1
    assert "pending" not in text
    assert "withholding" not in text
    assert "Tax: perps not modelled" not in text


def test_perp_tax_none_reads_like_spot_none() -> None:
    text = render(vda_metrics(), config=tax_config("none", "perp"))
    assert "tax: none" in text.splitlines()
    for label in ("Total return", "Sharpe", "Final equity"):
        row = next(ln for ln in text.splitlines() if ln.startswith(label))
        cells = [c.strip() for c in row.split("|")]
        assert cells[2] == cells[1], label
    assert "CA" not in text.replace("CAGR", "")


def test_zero_costs_print_zero_not_blank() -> None:
    text = render(vda_metrics(), config=tax_config())
    row = next(ln for ln in text.splitlines() if ln.startswith("Funding"))
    assert "0.00" in row


def test_tax_row_is_zero_when_untaxed() -> None:
    for cfg in (tax_config("none"), tax_config("none", "perp")):
        text = render(vda_metrics(), config=cfg, width=80)
        row = next(ln for ln in text.splitlines() if ln.startswith("Tax "))
        assert "0.00" in row
        assert "pending" not in text


def test_default_report_currency_is_usdt() -> None:
    cfg = RunConfig.model_validate(
        {"run": {"strategy": "rpttest", "start": "2024-01-01", "end": "2024-01-05"}}
    )
    assert cfg.run.report_currency == "USDT"
    assert cfg.run.report_fx == pytest.approx(1.0, abs=1e-12)
    text = render(config=cfg)
    assert "= 85,000.00 INR" not in text
    assert "capital 1,000.00 USDT" in text
    assert "USDT/USDT" not in text
    assert "(=" not in text.split("capital", 1)[1].splitlines()[0]


def test_delist_note_text() -> None:
    zero = DelistRecord(D1, "CCCUSDT", 10.0, 50.0, "zero", 500.0)
    assert delist_note(zero) == "CCCUSDT delisted while held: 10 @ 50, value lost 500"
    last = DelistRecord(D1, "CCCUSDT", 0.125, 0.5, "last", 0.0)
    assert delist_note(last) == (
        "CCCUSDT delisted while held: 0.125 @ 0.5, sold at last close, value lost 0"
    )


def test_delistings_section_and_stale_data_warning() -> None:
    note = delist_note(DelistRecord(D1, "CCCUSDT", 10.0, 50.0, "zero", 500.0))
    text = render(meta=make_meta(coverage=(), data_notes=("quote volume derived", note)))
    assert STALE_DATA_WARNING not in " ".join(text.split())  # that needs a symbol ending early
    lines = text.splitlines()
    i = lines.index("Delistings")
    assert lines[i + 1] == note
    assert lines[i - 1] == ""
    assert not any(ln.startswith("Data: ") and "delisted" in ln for ln in lines)
    assert "Data: quote volume derived" in lines


def test_coverage_that_ends_early_or_starts_late_is_reported() -> None:
    cov = (
        SymbolCoverage("AAAUSDT", 5, 0, D1, D1 + timedelta(days=4)),
        SymbolCoverage("BBBUSDT", 3, 0, D1 + timedelta(days=2), D1 + timedelta(days=4)),
        SymbolCoverage("CCCUSDT", 2, 0, D1, D1 + timedelta(days=1)),
    )
    flat_text = " ".join(render(meta=make_meta(coverage=cov)).split())
    assert "WARNING: BBBUSDT lists at 2024-01-03." in flat_text
    assert "WARNING: CCCUSDT has its last bar at 2024-01-02; it is treated as delisted" in flat_text
    assert WARNING_PREFIX + STALE_DATA_WARNING in flat_text  # even though nothing was held
    assert "missing bar" not in flat_text


def test_no_delistings_section_without_delistings() -> None:
    text = render(meta=make_meta(coverage=()))
    assert "Delistings" not in text.splitlines()
    assert STALE_DATA_WARNING not in " ".join(text.split())


def test_liquidation_row_only_when_deferred_tax_is_positive() -> None:
    m = vda_metrics()
    assert "if closed at last price" not in render(m, config=tax_config())
    m.update(
        {
            "deferred_tax_usdt": 31.2,
            "final_equity_report_after_tax_liquidation": 90848.0,
        }
    )
    text = render(m, config=tax_config())
    (row,) = [ln for ln in text.splitlines() if "if closed at last price" in ln]
    assert "90,848.00" in row or "90848" in row


def test_tax_payable_line_only_when_positive() -> None:
    m = vda_metrics()
    assert "Tax payable at end" not in render(m, config=tax_config())
    m.update({"tax_payable_end_usdt": 304.0, "tax_payable_end_report": 25840.0})
    assert "Tax payable at end" in " ".join(render(m, config=tax_config()).split())
