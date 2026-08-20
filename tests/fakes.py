"""Shared in-memory fakes for tests that need a PriceRepository/
UniverseRepository/FundamentalsRepository without a real network dependency.

Extracted from test_testbed.py -- test_loop.py's harness-enabled test needs
the exact same synthetic price repository, and duplicating it a second time
per file is exactly the kind of copy hand-rolled once too often this
project keeps DRY-ing out elsewhere (see combine_sleeves, RotationRunner,
agents/compiler.py).
"""

from __future__ import annotations

import pandas as pd

from finance_rsi.data.repositories import (
    FundamentalsRepository,
    PointInTimeFundamentals,
    PriceRepository,
    UniverseRepository,
)
from finance_rsi.engine.data import generate_synthetic_ohlcv


class FakePriceRepository(PriceRepository):
    """Synthetic OHLCV spanning any window under test -- proves calling
    code wires correctly into BacktestRunner/RotationRunner without a real
    network dependency."""

    def __init__(self, seed_by_ticker: dict[str, int]) -> None:
        self._seed_by_ticker = seed_by_ticker
        self._cache: dict[str, pd.DataFrame] = {}

    def get_ohlcv(self, ticker: str) -> pd.DataFrame:
        if ticker not in self._cache:
            self._cache[ticker] = generate_synthetic_ohlcv(
                n_bars=1200, freq="1D", start="2018-01-01T00:00:00Z", start_price=100.0,
                drift=0.0004, volatility=0.01, seed=self._seed_by_ticker[ticker],
            )
        return self._cache[ticker]


class FakeUniverseRepository(UniverseRepository):
    def __init__(self, membership: dict[str, list[str]]) -> None:
        self._membership = membership

    def get_candidates(self, sector: str, as_of: str, top_n: int) -> list[str]:
        return self._membership.get(sector, [])[:top_n]

    def sectors(self) -> list[str]:
        return list(self._membership)


class FakeFundamentalsRepository(FundamentalsRepository):
    def __init__(self, data: dict[str, PointInTimeFundamentals]) -> None:
        self._data = data

    def get(self, ticker: str, as_of: str) -> PointInTimeFundamentals | None:
        return self._data.get(ticker)


def make_fundamentals(ticker: str, eps: float, *, as_of: str = "2018-01-01") -> PointInTimeFundamentals:
    return PointInTimeFundamentals(
        ticker=ticker, as_of=as_of, eps_diluted=eps, net_income=eps * 1e8, stockholders_equity=1e9
    )
