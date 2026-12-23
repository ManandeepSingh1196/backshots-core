"""Instruments file: defaults, precedence, validation and merge."""

from pathlib import Path

import pytest

from bt.core.errors import DataError
from bt.core.types import Instrument, InstrumentKind
from bt.data.instruments_file import (
    INSTRUMENT_DEFAULTS,
    load_instruments_file,
    merge_instruments,
)

PERP_OK = "max_leverage = 5\nmaint_margin_rate = 0.01\n"


def load(tmp_path: Path, text: str) -> list[Instrument]:
    p = tmp_path / "i.toml"
    p.write_text(text, encoding="utf-8")
    return load_instruments_file(p)


def test_spot_defaults(tmp_path: Path) -> None:
    (i,) = load(tmp_path, '[[instrument]]\nvenue_symbol = "ABCUSDT"\nkind = "spot"\n')
    assert (i.symbol, i.venue_symbol, i.base, i.quote) == ("ABCUSDT", "ABCUSDT", "ABC", "USDT")
    assert i.kind == InstrumentKind.SPOT
    assert i.maker_fee == pytest.approx(0.001, abs=1e-12)
    assert i.taker_fee == pytest.approx(0.001, abs=1e-12)
    assert i.qty_step == pytest.approx(1e-8, abs=1e-15)
    assert i.max_leverage == pytest.approx(1.0, abs=1e-12)
    assert "max_leverage" not in INSTRUMENT_DEFAULTS["perp"]


def test_defaults_table_precedence(tmp_path: Path) -> None:
    a, b = load(
        tmp_path,
        "[defaults]\ntaker_fee = 0.0007\n"
        '[[instrument]]\nvenue_symbol = "AAAUSDT"\nkind = "spot"\n'
        '[[instrument]]\nvenue_symbol = "BBBUSDT"\nkind = "spot"\ntaker_fee = 0.0004\n',
    )
    assert a.taker_fee == pytest.approx(0.0007, abs=1e-12)
    assert b.taker_fee == pytest.approx(0.0004, abs=1e-12)


def test_perp_values_and_symbol(tmp_path: Path) -> None:
    (i,) = load(tmp_path, f'[[instrument]]\nvenue_symbol = "ABCUSDT"\nkind = "perp"\n{PERP_OK}')
    assert i.symbol == "ABCUSDT-PERP"
    assert i.max_leverage == pytest.approx(5.0, abs=1e-12)
    assert i.maint_margin_rate == pytest.approx(0.01, abs=1e-12)
    assert i.qty_step == pytest.approx(0.001, abs=1e-12)
    assert i.taker_fee == pytest.approx(0.0005, abs=1e-12)


def test_perp_missing_margin_is_error(tmp_path: Path) -> None:
    with pytest.raises(DataError, match=r"instrument\[0\].*maint_margin_rate"):
        load(
            tmp_path,
            '[[instrument]]\nvenue_symbol = "ABCUSDT"\nkind = "perp"\nmax_leverage = 5\n',
        )


def test_perp_defaults_table_satisfies(tmp_path: Path) -> None:
    (i,) = load(
        tmp_path,
        f'[defaults]\n{PERP_OK}[[instrument]]\nvenue_symbol = "ABCUSDT"\nkind = "perp"\n',
    )
    assert i.max_leverage == pytest.approx(5.0, abs=1e-12)


def test_spot_leverage_rejected(tmp_path: Path) -> None:
    with pytest.raises(DataError):
        load(
            tmp_path,
            '[[instrument]]\nvenue_symbol = "ABCUSDT"\nkind = "spot"\nmax_leverage = 3\n',
        )
    with pytest.raises(DataError):
        load(
            tmp_path,
            '[[instrument]]\nvenue_symbol = "ABCUSDT"\nkind = "spot"\nmaint_margin_rate = 0.1\n',
        )


def test_unknown_key_names_entry(tmp_path: Path) -> None:
    with pytest.raises(DataError, match=r"instrument\[0\]\.fee"):
        load(tmp_path, '[[instrument]]\nvenue_symbol = "ABCUSDT"\nkind = "spot"\nfee = 1\n')


def test_symbol_key_rejected(tmp_path: Path) -> None:
    with pytest.raises(DataError, match=r"instrument\[0\]\.symbol"):
        load(tmp_path, '[[instrument]]\nvenue_symbol = "ABCUSDT"\nkind = "spot"\nsymbol = "X"\n')


def test_quote_mismatch(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="quote"):
        load(tmp_path, '[[instrument]]\nvenue_symbol = "ABCBTC"\nkind = "spot"\n')
    (i,) = load(tmp_path, '[[instrument]]\nvenue_symbol = "ABCBTC"\nkind = "spot"\nquote = "BTC"\n')
    assert (i.base, i.quote) == ("ABC", "BTC")


@pytest.mark.parametrize(
    "extra",
    ["taker_fee = true", 'taker_fee = "0.1"', "taker_fee = nan", "taker_fee = inf", "qty_step = 0"],
)
def test_bad_numbers(tmp_path: Path, extra: str) -> None:
    with pytest.raises(DataError, match=r"instrument\[0\]"):
        load(tmp_path, f'[[instrument]]\nvenue_symbol = "ABCUSDT"\nkind = "spot"\n{extra}\n')


@pytest.mark.parametrize(
    "text",
    [
        '[[instrument]]\nkind = "spot"\n',
        '[[instrument]]\nvenue_symbol = "ABCUSDT"\n',
        '[[instrument]]\nvenue_symbol = "abc"\nkind = "spot"\n',
        '[[instrument]]\nvenue_symbol = "ABCUSDT"\nkind = "future"\n',
        "[defaults]\nbogus = 1\n",
        "[defaults]\ntaker_fee = true\n[[instrument]]\n",
        "",
        "not toml [",
        "extra = 1\n",
    ],
)
def test_structural_errors(tmp_path: Path, text: str) -> None:
    with pytest.raises(DataError):
        load(tmp_path, text)


def test_duplicate_entries(tmp_path: Path) -> None:
    e = '[[instrument]]\nvenue_symbol = "ABCUSDT"\nkind = "spot"\n'
    with pytest.raises(DataError, match=r"instrument\[1\]"):
        load(tmp_path, e + e)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DataError):
        load_instruments_file(tmp_path / "nope.toml")


def test_merge(tmp_path: Path) -> None:
    existing = load(
        tmp_path,
        '[[instrument]]\nvenue_symbol = "BTCUSDT"\nkind = "spot"\n'
        '[[instrument]]\nvenue_symbol = "ETHUSDT"\nkind = "spot"\n',
    )
    new = load(
        tmp_path,
        '[[instrument]]\nvenue_symbol = "ETHUSDT"\nkind = "spot"\ntaker_fee = 0.0002\n'
        f'[[instrument]]\nvenue_symbol = "ABCUSDT"\nkind = "perp"\n{PERP_OK}',
    )
    out = merge_instruments(existing, new)
    assert [(i.kind.value, i.venue_symbol) for i in out] == [
        ("perp", "ABCUSDT"),
        ("spot", "BTCUSDT"),
        ("spot", "ETHUSDT"),
    ]
    assert out[2].taker_fee == pytest.approx(0.0002, abs=1e-12)


@pytest.mark.parametrize("extra", ["taker_fee = 5", "maker_fee = -3", "taker_fee = 0.1"])
def test_fee_bounds(tmp_path: Path, extra: str) -> None:
    with pytest.raises(DataError, match="sane range"):
        load(tmp_path, f'[[instrument]]\nvenue_symbol = "ABCUSDT"\nkind = "spot"\n{extra}\n')


def test_margin_times_leverage_must_be_below_one(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="liquidated"):
        load(
            tmp_path,
            '[[instrument]]\nvenue_symbol = "ABCUSDT"\nkind = "perp"\n'
            "max_leverage = 125\nmaint_margin_rate = 0.5\n",
        )


def test_perp_defaults_do_not_leak_into_spot(tmp_path: Path) -> None:
    spot, perp = load(
        tmp_path,
        f'[defaults]\n{PERP_OK}[[instrument]]\nvenue_symbol = "AAAUSDT"\nkind = "spot"\n'
        '[[instrument]]\nvenue_symbol = "BBBUSDT"\nkind = "perp"\n',
    )
    assert spot.max_leverage == pytest.approx(1.0, abs=1e-12)
    assert spot.maint_margin_rate == pytest.approx(0.0, abs=1e-12)
    assert perp.max_leverage == pytest.approx(5.0, abs=1e-12)


_ENTRY = "[[instrument]]\nvenue_symbol = 'A'\nkind = 'spot'\nbase = 'A'\nquote = 'USDT'\n"
_HEX = "0x" + "f" * 5000


@pytest.mark.parametrize(
    "text",
    [
        "x = " + "9" * 5000 + "\n",
        f"[defaults]\nmin_notional = {_HEX}\n" + _ENTRY,
        _ENTRY.replace("'A'", _HEX, 1),
        "x = " + "[" * 5000 + "]" * 5000 + "\n",
    ],
    ids=["big_int", "big_hex_number", "big_hex_string", "deep"],
)
def test_huge_integer_and_deep_nesting_are_data_errors(tmp_path: Path, text: str) -> None:
    p = tmp_path / "i.toml"
    p.write_text(text)
    with pytest.raises(DataError, match=r"i\.toml"):
        load_instruments_file(p)
