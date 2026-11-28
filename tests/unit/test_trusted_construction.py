"""Public Bar and Step constructors keep validating beside the feed's trusted path (T108)."""

import math
from datetime import UTC, datetime, timedelta

import pytest

from bt.core.errors import InvariantError
from bt.core.types import Bar, FundingEvent, Step

T0 = datetime(2024, 1, 1, tzinfo=UTC)


def _bar(**kw: float) -> Bar:
    args = {
        "open": 10.0,
        "high": 12.0,
        "low": 9.0,
        "close": 11.0,
        "volume": 5.0,
        "quote_volume": 50.0,
    }
    args.update(kw)
    return Bar("AAA", T0, **args)


@pytest.mark.parametrize(
    ("kw", "msg"),
    [
        ({"low": 0.0}, r"Bar AAA @ 2024-01-01T00:00:00\+00:00: low must be > 0"),
        ({"low": 10.5}, "low must be <= open and close"),
        ({"high": 10.5}, "high must be >= open and close"),
        ({"volume": -1.0}, "volume must be >= 0"),
        ({"quote_volume": -1.0}, "quote_volume must be >= 0"),
        ({"close": math.nan}, "Bar.close must be finite"),
        ({"volume": math.inf}, "Bar.volume must be finite"),
    ],
)
def test_public_bar_still_rejects(kw: dict[str, float], msg: str) -> None:
    with pytest.raises(InvariantError, match=msg):
        _bar(**kw)


def test_public_bar_accepts_valid_and_boundary() -> None:
    b = _bar(low=10.0, high=11.0)
    assert b.ts == T0
    assert b.low == pytest.approx(10.0, abs=1e-12)


def test_step_still_rejects_key_mismatch_lookahead_and_late_funding() -> None:
    bar = _bar()
    with pytest.raises(InvariantError, match=r"Step 2024-01-01T00:00:00\+00:00: key 'BBB' != bar"):
        Step(T0, {"BBB": bar}, ())
    with pytest.raises(InvariantError, match=r"bar AAA has ts .* \(look-ahead\)"):
        Step(T0 - timedelta(hours=1), {"AAA": bar}, ())
    ev = FundingEvent("AAA", T0 + timedelta(hours=1), 0.0001)
    with pytest.raises(InvariantError, match=r"funding AAA at .* is later"):
        Step(T0, {"AAA": bar}, (ev,))


def test_trusted_matches_public_construction() -> None:
    cols = (10.0, 12.0, 9.0, 11.0, 5.0, 50.0)
    assert Bar._trusted("AAA", T0, *cols) == Bar("AAA", T0, *cols)  # pyright: ignore[reportPrivateUsage]
    bar = _bar()
    ev = FundingEvent("AAA", T0, 0.0001)
    fast = Step._trusted(T0, {"AAA": bar}, (ev,))  # pyright: ignore[reportPrivateUsage]
    slow = Step(T0, {"AAA": bar}, (ev,))
    assert fast == slow
    assert dict(fast.bars) == dict(slow.bars)
    assert tuple(fast.funding) == tuple(slow.funding)
    with pytest.raises(TypeError):
        fast.bars["ZZZ"] = bar  # type: ignore[index]
