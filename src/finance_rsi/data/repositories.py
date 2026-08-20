"""Repository pattern: abstracts *where* fundamentals/price/universe data
comes from behind a stable interface, so stock-selection logic (ranking,
screening) depends only on these contracts -- never on SEC EDGAR or Yahoo
Finance specifics.

Why this matters here specifically: earlier in this project, SEC/Yahoo
fetching logic and the value+quality scoring formula were both written
inline, together, in throwaway analysis scripts, three separate times for
three separate experiments. Swapping a data source (e.g. "use a bulk
S&P 500 constituents file instead of SEC's frames API for universe
membership") meant rewriting the whole script. With this boundary, it
means writing one new class -- calling code (selection strategies,
backtests) never changes, and tests can substitute a fake in-memory
repository instead of hitting a real network endpoint.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class PointInTimeFundamentals:
    """Fundamentals as they were actually known on ``as_of`` -- i.e. only
    using filings with a filed date strictly before ``as_of``. See
    FundamentalsRepository.get for the contract this must satisfy."""

    ticker: str
    as_of: str
    eps_diluted: float
    net_income: float
    stockholders_equity: float

    @property
    def roe(self) -> float:
        return self.net_income / self.stockholders_equity if self.stockholders_equity else float("nan")


class FundamentalsRepository(ABC):
    """Point-in-time company fundamentals, keyed by ticker and as-of date."""

    @abstractmethod
    def get(self, ticker: str, as_of: str) -> PointInTimeFundamentals | None:
        """Most recent fundamentals *filed* strictly before ``as_of``
        (YYYY-MM-DD). Must never use data that wasn't yet public knowledge
        on that date -- this is the point-in-time correctness contract
        every implementation has to uphold. Returns None if no usable
        filing exists (e.g. pre-IPO, or missing required concepts)."""


class PriceRepository(ABC):
    """Historical daily OHLCV, and point-in-time price lookups."""

    @abstractmethod
    def get_ohlcv(self, ticker: str) -> pd.DataFrame:
        """Full available daily OHLCV history: timestamp, open, high, low,
        close, volume (split/dividend-adjusted)."""

    def get_price_on_or_before(self, ticker: str, as_of: str) -> float | None:
        """Default implementation built on get_ohlcv -- concrete repos only
        need to implement fetching, not this lookup, unless they have a
        more efficient path (e.g. a direct point-in-time price endpoint)."""
        df = self.get_ohlcv(ticker)
        ts = pd.Timestamp(as_of, tz="UTC")
        subset = df[df["timestamp"] <= ts]
        return float(subset["close"].iloc[-1]) if len(subset) else None


class UniverseRepository(ABC):
    """Point-in-time sector membership: "who were the biggest N companies
    in this sector, as of this date" -- must be constructed without
    hindsight (i.e. not "who is currently well-known"), or every backtest
    built on top of it inherits survivorship bias baked into the universe
    itself, independent of how careful the ranking/selection logic is.
    """

    @abstractmethod
    def get_candidates(self, sector: str, as_of: str, top_n: int) -> list[str]:
        """Tickers ranked by point-in-time size within ``sector``, largest
        first, truncated to ``top_n``."""

    @abstractmethod
    def sectors(self) -> list[str]:
        """The sector labels this repository knows how to screen for."""
