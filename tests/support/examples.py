"""Loads the shipped example strategies once and exposes their classes to tests."""

from pathlib import Path

from bt.examples import buy_hold
from bt.examples.buy_hold import BuyHold, BuyHoldParams
from bt.examples.equal_weight import EqualWeight, EqualWeightParams
from bt.examples.ma_cross import MACross, MACrossParams
from bt.strategy.registry import EXAMPLES_PACKAGE, load_strategy_sources

EXAMPLES_DIR = Path(buy_hold.__file__).resolve().parent
EXAMPLES_SOURCE = EXAMPLES_PACKAGE
EXAMPLES_PREFIX = EXAMPLES_PACKAGE

load_strategy_sources([])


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
