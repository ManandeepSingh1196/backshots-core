"""Generate the bundled SYNTHETIC sample data (random walks, not real markets).

Run: uv run python examples/generate_sample.py
Output is deterministic (fixed seed) and must match the committed CSVs byte for byte.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

SEED = 20210101
START = datetime(2021, 1, 1, tzinfo=UTC)
END = datetime(2023, 12, 31, tzinfo=UTC)
# symbol -> (start price, daily drift, daily volatility)
SYMBOLS = {"SAMPLEAUSDT": (100.0, 0.0008, 0.035), "SAMPLEBUSDT": (50.0, 0.0002, 0.045)}
HEADER = "time_ms,open,high,low,close,volume,note"
NOTE = "synthetic"


def render() -> dict[str, str]:
    """File name -> CSV text for every sample symbol."""
    rng = np.random.default_rng(SEED)
    n = (END - START).days + 1
    out: dict[str, str] = {}
    for symbol, (p0, drift, vol) in SYMBOLS.items():
        rets = rng.normal(drift, vol, n)
        intra = np.abs(rng.normal(0.0, vol / 2, (n, 2)))
        vols = rng.uniform(1_000.0, 5_000.0, n)
        lines = [HEADER]
        price = p0
        for i in range(n):
            o = round(price, 2)
            c = round(price * float(np.exp(rets[i])), 2)
            h = round(max(o, c) * (1.0 + float(intra[i, 0])), 2)
            lo = round(min(o, c) * (1.0 - min(float(intra[i, 1]), 0.5)), 2)
            ms = int((START + timedelta(days=i)).timestamp() * 1000)
            lines.append(f"{ms},{o:.2f},{h:.2f},{lo:.2f},{c:.2f},{vols[i]:.2f},{NOTE}")
            price = c
        out[f"{symbol}_1d.csv"] = "\n".join(lines) + "\n"
    return out


def main() -> None:
    target = Path(__file__).resolve().parent / "data"
    for name, text in render().items():
        (target / name).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
