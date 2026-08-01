#!/usr/bin/env python3
"""Generate the deterministic sample OHLCV dataset used by tests and the
Phase 4 verification run.

Not a source of real market data -- a reproducible synthetic geometric
random walk, seeded for stability across runs. Swap in a real historical
CSV (same schema: timestamp, open, high, low, close, volume) once live
data is wired up.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_rsi.engine.data import generate_synthetic_ohlcv  # noqa: E402

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "sample" / "btcusdt_1m_sample.csv"


def main() -> None:
    df = generate_synthetic_ohlcv(
        n_bars=5000,
        start="2024-01-01T00:00:00Z",
        freq="1min",
        start_price=42000.0,
        drift=0.00001,
        volatility=0.0015,
        seed=42,
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(df)} bars to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
