"""Loads the shipped example strategies once and exposes their classes to tests."""

from pathlib import Path

from bt.examples import buy_hold, equal_weight, ma_cross
from bt.strategy.registry import EXAMPLES_PACKAGE, load_strategy_sources

EXAMPLES_DIR = Path(buy_hold.__file__).resolve().parent
EXAMPLES_SOURCE = EXAMPLES_PACKAGE
EXAMPLES_PREFIX = EXAMPLES_PACKAGE

load_strategy_sources([])

BuyHold, BuyHoldParams = buy_hold.BuyHold, buy_hold.BuyHoldParams
EqualWeight, EqualWeightParams = equal_weight.EqualWeight, equal_weight.EqualWeightParams
MACross, MACrossParams = ma_cross.MACross, ma_cross.MACrossParams

__all__ = [
    "EXAMPLES_DIR",
    "EXAMPLES_PREFIX",
    "EXAMPLES_SOURCE",
    "BuyHold",
    "BuyHoldParams",
    "EqualWeight",
    "EqualWeightParams",
    "MACross",
    "MACrossParams",
]
