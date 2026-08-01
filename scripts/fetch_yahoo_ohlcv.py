#!/usr/bin/env python3
"""Fetch split/dividend-adjusted daily OHLCV from Yahoo Finance's chart API
and write it in the schema BacktestRunner expects (timestamp, open, high,
low, close, volume).

Raw OHLC is rescaled by the adjclose/close ratio so a single BUY-and-hold
backtest correctly reflects total return (splits + dividends), the same way
a real brokerage statement would. This is real market data, not a
reproducible synthetic fixture -- rerunning later will pull an updated
window and won't byte-for-byte match a prior run.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import pandas as pd

_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"


def fetch_adjusted_ohlcv(symbol: str, range_: str = "10y") -> pd.DataFrame:
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?range={range_}&interval=1d&events=div,splits"
    )
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)

    result = data["chart"]["result"][0]
    timestamps = result["timestamp"]
    quote = result["indicators"]["quote"][0]
    adjclose = result["indicators"]["adjclose"][0]["adjclose"]

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(timestamps, unit="s", utc=True).normalize(),
            "open": quote["open"],
            "high": quote["high"],
            "low": quote["low"],
            "close": quote["close"],
            "volume": quote["volume"],
            "adjclose": adjclose,
        }
    ).dropna()

    # Rescale OHLC by the split/dividend adjustment factor so the whole bar
    # (not just the close) reflects total return -- otherwise a strategy
    # that trades intrabar would see a discontinuity at every split/dividend.
    factor = df["adjclose"] / df["close"]
    for col in ("open", "high", "low", "close"):
        df[col] = df[col] * factor

    return df[["timestamp", "open", "high", "low", "close", "volume"]]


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
