"""Composes UniverseRepository + FundamentalsRepository + PriceRepository
+ RankingStrategy to answer one question: "what's the #1 pick in this
universe, as of this date." This is the single place that composition
happens -- callers (rotation-leg planning, backtests) never touch SEC/
Yahoo specifics or the scoring formula directly, and swapping any one
piece (a different universe source, a different ranking strategy) doesn't
require touching this class's callers.
"""

from __future__ import annotations

from dataclasses import dataclass

from finance_rsi.data.repositories import FundamentalsRepository, PriceRepository, UniverseRepository
from finance_rsi.selection.ranking import RankingStrategy


@dataclass(frozen=True)
class TopPick:
    sector: str
    as_of: str
    ticker: str | None
    """None if no candidate in the universe had usable fundamentals+price
    on this date -- callers must handle this (e.g. skip the rebalance)."""


class TopPickSelector:
    def __init__(
        self,
        universe_repo: UniverseRepository,
        fundamentals_repo: FundamentalsRepository,
        price_repo: PriceRepository,
        ranking_strategy: RankingStrategy,
        *,
        candidates_per_sector: int = 30,
    ) -> None:
        self._universe_repo = universe_repo
        self._fundamentals_repo = fundamentals_repo
        self._price_repo = price_repo
        self._ranking_strategy = ranking_strategy
        self._candidates_per_sector = candidates_per_sector

    def pick(self, sector: str, as_of: str) -> TopPick:
        tickers = self._universe_repo.get_candidates(sector, as_of, self._candidates_per_sector)

        fundamentals = []
        prices: dict[str, float] = {}
        for ticker in tickers:
            f = self._fundamentals_repo.get(ticker, as_of)
            if f is None:
                continue
            price = self._price_repo.get_price_on_or_before(ticker, as_of)
            if price is None:
                continue
            fundamentals.append(f)
            prices[ticker] = price

        best_ticker = self._ranking_strategy.best(fundamentals, prices)
        return TopPick(sector=sector, as_of=as_of, ticker=best_ticker)

    def pick_all_sectors(self, as_of: str) -> dict[str, TopPick]:
        return {sector: self.pick(sector, as_of) for sector in self._universe_repo.sectors()}
