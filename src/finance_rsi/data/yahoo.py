"""Yahoo Finance-backed PriceRepository implementation.

``fetch_adjusted_ohlcv`` lives here (not in scripts/fetch_yahoo_ohlcv.py)
because it's real, reusable package logic that other parts of
finance_rsi depend on -- a script in scripts/ should be a thin CLI
wrapper *around* the package, never the other way around. A package
module importing from the top-level scripts/ directory would break the
moment finance_rsi is installed/used standalone.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
from pathlib import Path

import pandas as pd

from finance_rsi.data.repositories import PriceRepository
from finance_rsi.engine.data import load_ohlcv_csv

_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"


def fetch_adjusted_ohlcv(symbol: str, range_: str = "10y") -> pd.DataFrame:
    """Split/dividend-adjusted daily OHLCV in the schema BacktestRunner
    expects (timestamp, open, high, low, close, volume).

    Raw OHLC is rescaled by the adjclose/close ratio so a single
    buy-and-hold backtest correctly reflects total return (splits +
    dividends), the same way a real brokerage statement would. This is
    real market data, not a reproducible synthetic fixture -- rerunning
    later pulls an updated window and won't byte-for-byte match a prior
    run.
    """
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


_DISK_CACHE_TTL_SECONDS = 24 * 3600
"""Unlike SEC EDGAR filings (immutable once filed -- cached forever is
correct), a given ticker's OHLCV keeps growing a new bar every trading
day, and today's still-forming bar can revise until market close. Caching
indefinitely would silently freeze a window's "today" at whenever it was
first fetched. 24h is long enough to make repeated runs in one research
session (the common case -- this project's testbed gets re-run many times
against the same tickers while iterating) nearly free, short enough that
the cache can't go stale across days without a natural refresh."""


class YahooFinancePriceRepository(PriceRepository):
    """In-memory cached within one process (a rebalance loop over many
    sectors/years re-requests the same tickers repeatedly), and disk
    cached across processes/runs (mirroring SecEdgarFundamentalsRepository/
    SecFramesUniverseRepository's pattern) -- without this, every fresh
    process (including every StrategyTestBed(..., max_workers>1) worker,
    which each start with an empty in-memory cache) re-fetches every
    ticker over the network from scratch, even for a ticker some other
    part of the same run already pulled seconds earlier.
    """

    def __init__(self, range_: str = "10y", cache_dir: str | Path = "/tmp/yahoo_ohlcv_cache") -> None:
        self._range = range_
        self._cache: dict[str, pd.DataFrame] = {}
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, ticker: str) -> Path:
        return self._cache_dir / f"{ticker}_{self._range}.csv"

    def get_ohlcv(self, ticker: str) -> pd.DataFrame:
        if ticker in self._cache:
            return self._cache[ticker]

        path = self._cache_path(ticker)
        df = None
        if path.exists() and (time.time() - path.stat().st_mtime) < _DISK_CACHE_TTL_SECONDS:
            try:
                df = load_ohlcv_csv(path)
            except Exception:
                # A concurrent writer (another ProcessPoolExecutor worker or
                # ThreadPoolExecutor thread racing on the same ticker before
                # the atomic-rename fix below existed, or any other reader
                # catching the file mid-write) can leave a truncated/
                # interleaved CSV on disk. Treat it as a cache miss and
                # refetch rather than propagating a ParserError that has
                # nothing to do with the actual market data.
                df = None

        if df is None:
            df = fetch_adjusted_ohlcv(ticker, self._range)
            # Write-then-rename, not a direct write: concurrent workers
            # (multiple ProcessPoolExecutor processes, or multiple
            # ThreadPoolExecutor threads within one process) can race to
            # cache the same ticker at the same time. Two writers
            # interleaving on the same open file handle corrupts it (this
            # is exactly what happened before this fix: "Expected 6 fields
            # in line 79, saw 10"). os.replace is atomic on POSIX and
            # Windows, so every reader sees either the old file or a
            # complete new one, never a partial write.
            tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
            df.to_csv(tmp_path, index=False)
            os.replace(tmp_path, path)

        self._cache[ticker] = df
        return df
