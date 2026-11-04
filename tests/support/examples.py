"""Loads the shipped example strategies once and exposes their classes to tests."""

import sys
from pathlib import Path
from typing import TYPE_CHECKING

from bt.strategy.registry import (
    _dir_prefix,  # pyright: ignore[reportPrivateUsage]
    load_strategy_sources,
)

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "strategies"
EXAMPLES_SOURCE = str(EXAMPLES_DIR)
EXAMPLES_PREFIX = _dir_prefix(EXAMPLES_DIR)

load_strategy_sources([EXAMPLES_SOURCE])

if TYPE_CHECKING:
    from examples.strategies.buy_hold import BuyHold, BuyHoldParams
    from examples.strategies.equal_weight import EqualWeight, EqualWeightParams
    from examples.strategies.ma_cross import MACross, MACrossParams
else:
    _buy_hold = sys.modules[f"{EXAMPLES_PREFIX}.buy_hold"]
    _equal_weight = sys.modules[f"{EXAMPLES_PREFIX}.equal_weight"]
    _ma_cross = sys.modules[f"{EXAMPLES_PREFIX}.ma_cross"]
    BuyHold, BuyHoldParams = _buy_hold.BuyHold, _buy_hold.BuyHoldParams
    EqualWeight, EqualWeightParams = _equal_weight.EqualWeight, _equal_weight.EqualWeightParams
    MACross, MACrossParams = _ma_cross.MACross, _ma_cross.MACrossParams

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
