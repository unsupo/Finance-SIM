#!/usr/bin/env python3
"""CLI wrapper around finance_rsi.data.yahoo.fetch_adjusted_ohlcv --
fetches split/dividend-adjusted daily OHLCV and writes it to data/sample/
in the schema BacktestRunner expects.

The actual fetching logic lives in the package (src/finance_rsi/data/yahoo.py),
not here: this script is a thin CLI entry point, and other package code
(e.g. YahooFinancePriceRepository) depends on the package implementation,
never on this script.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_rsi.data.yahoo import fetch_adjusted_ohlcv  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("symbol")
    parser.add_argument("--range", default="10y", dest="range_")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    df = fetch_adjusted_ohlcv(args.symbol, args.range_)
    out_path = Path(
        args.out or f"data/sample/{args.symbol.lower()}_{args.range_}_daily.csv"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} bars ({df['timestamp'].min().date()} to "
          f"{df['timestamp'].max().date()}) to {out_path}")


if __name__ == "__main__":
    main()
