"""Cross-sectional test of a RankingStrategy's actual selection skill,
independent of portfolio-level market-regime luck.

``testbed/robustness.py`` answers "did the whole portfolio beat VTI" -- with
only a handful of independent time windows available (this project's
point-in-time data starts ~2011), that question has very little statistical
power (typically 3 independent 5-year periods). This module asks a
different, much higher-power question instead: across every individual
sector-year pick a RankingStrategy ever made, did the #1-ranked ticker
actually outperform its own peer group's forward return more often than
chance? Five sectors x ~15 annual rebalances is ~75 trials instead of ~3 --
because it tests the *selection mechanism* directly (decoupled from which
particular market regime the portfolio happened to compound through),
rather than one portfolio's single path through market history.
"""

from __future__ import annotations

import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from finance_rsi.data.repositories import FundamentalsRepository, PriceRepository, UniverseRepository
from finance_rsi.selection.ranking import RankingStrategy
from finance_rsi.utils.statistics import binomial_two_sided_p_value


@dataclass(frozen=True)
class CrossSectionalTrial:
    """One sector-year pick, evaluated against its own peer candidates'
    forward returns over the same holding period."""

    sector: str
    as_of: str
    picked_ticker: str
    picked_forward_return_pct: float
    peer_median_forward_return_pct: float
    peer_count: int


@dataclass(frozen=True)
class CrossSectionalTestResult:
    trials: list[CrossSectionalTrial]

    wins: int
    """Picks whose forward return beat their peer group's median."""

    losses: int
    ties: int

    win_rate_p_value: float
    """Binomial two-sided p-value of wins/losses against a 50/50 null --
    with dozens of trials instead of a handful of time windows, this test
    actually has statistical power."""

    mean_excess_return_pct: float
    """Mean(picked_return - peer_median_return) across all trials -- the
    average edge (or deficit) per pick, in percentage points."""


class CrossSectionalPickTester:
    """Composes the same four dependencies as ``selection/selector.py``'s
    ``TopPickSelector`` (repository pattern -- no SEC/Yahoo specifics here),
    but instead of returning only the #1 pick, keeps the full ranked list
    to compare the pick's actual forward-return outcome against its
    runner-up peers'.
    """

    def __init__(
        self,
        universe_repo: UniverseRepository,
        fundamentals_repo: FundamentalsRepository,
        price_repo: PriceRepository,
        ranking_strategy: RankingStrategy,
        *,
        candidates_per_sector: int = 30,
        peer_sample_size: int = 10,
        max_workers: int = 1,
    ) -> None:
        self._universe_repo = universe_repo
        self._fundamentals_repo = fundamentals_repo
        self._price_repo = price_repo
        self._ranking_strategy = ranking_strategy
        self._candidates_per_sector = candidates_per_sector
        self._peer_sample_size = peer_sample_size
        self._max_workers = max_workers
        """> 1 prefetches every unique candidate ticker's OHLCV via a
        ThreadPoolExecutor before running any trials. Threads, not
        processes (contrast StrategyTestBed's max_workers, which must use
        processes because of NautilusTrader's Rust logger): this is plain
        blocking network I/O (urllib), which releases the GIL while
        waiting on a response, so threads give real concurrency here
        without any of the pickling/process-isolation concerns a
        NautilusTrader backtest run has. This is what actually addresses
        the runtime cost -- ranking up to ``candidates_per_sector``
        candidates per sector-year touches far more tickers than the
        handful any one strategy ever picks."""

    def _forward_return_pct(self, ticker: str, start_date: str, end_date: str) -> float | None:
        start_price = self._price_repo.get_price_on_or_before(ticker, start_date)
        end_price = self._price_repo.get_price_on_or_before(ticker, end_date)
        if start_price is None or end_price is None or start_price <= 0:
            return None
        return 100.0 * (end_price / start_price - 1.0)

    def _trial(self, sector: str, as_of: str, next_date: str) -> CrossSectionalTrial | None:
        candidates = self._universe_repo.get_candidates(sector, as_of, self._candidates_per_sector)

        fundamentals, prices = [], {}
        for ticker in candidates:
            f = self._fundamentals_repo.get(ticker, as_of)
            if f is None:
                continue
            price = self._price_repo.get_price_on_or_before(ticker, as_of)
            if price is None:
                continue
            fundamentals.append(f)
            prices[ticker] = price

        ranking = self._ranking_strategy.rank(fundamentals, prices)
        if len(ranking) < 2:
            return None  # need a pick plus at least one peer to compare against

        picked_ticker = str(ranking.iloc[0]["ticker"])
        peer_tickers = [str(t) for t in ranking.iloc[1 : 1 + self._peer_sample_size]["ticker"]]

        picked_return = self._forward_return_pct(picked_ticker, as_of, next_date)
        if picked_return is None:
            return None

        peer_returns = [
            r for r in (self._forward_return_pct(t, as_of, next_date) for t in peer_tickers) if r is not None
        ]
        if not peer_returns:
            return None

        return CrossSectionalTrial(
            sector=sector,
            as_of=as_of,
            picked_ticker=picked_ticker,
            picked_forward_return_pct=picked_return,
            peer_median_forward_return_pct=statistics.median(peer_returns),
            peer_count=len(peer_returns),
        )

    def run(self, sectors: list[str], rebalance_dates: list[str]) -> CrossSectionalTestResult:
        """``rebalance_dates`` must be chronologically sorted -- each
        consecutive pair ``(rebalance_dates[i], rebalance_dates[i+1])``
        becomes one trial's holding period per sector, so N dates produce
        N-1 trials per sector."""
        self._prefetch_candidate_prices(sectors, rebalance_dates)

        trials: list[CrossSectionalTrial] = []
        for sector in sectors:
            for i in range(len(rebalance_dates) - 1):
                trial = self._trial(sector, rebalance_dates[i], rebalance_dates[i + 1])
                if trial is not None:
                    trials.append(trial)
        return _summarize(trials)

    def _prefetch_candidate_prices(self, sectors: list[str], rebalance_dates: list[str]) -> None:
        if self._max_workers <= 1:
            return  # sequential fallback: _trial() fetches lazily as before

        tickers: set[str] = set()
        for sector in sectors:
            for as_of in rebalance_dates:
                tickers.update(self._universe_repo.get_candidates(sector, as_of, self._candidates_per_sector))

        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            # get_ohlcv populates the PriceRepository's own cache as a side
            # effect -- every _trial() call below hits that warm cache
            # instead of fetching, regardless of what concrete
            # PriceRepository implementation this is (not Yahoo-specific).
            list(executor.map(self._price_repo.get_ohlcv, tickers))


def _summarize(trials: list[CrossSectionalTrial]) -> CrossSectionalTestResult:
    wins = sum(1 for t in trials if t.picked_forward_return_pct > t.peer_median_forward_return_pct)
    losses = sum(1 for t in trials if t.picked_forward_return_pct < t.peer_median_forward_return_pct)
    ties = len(trials) - wins - losses
    p_value = binomial_two_sided_p_value(wins, wins + losses)
    mean_excess = (
        statistics.mean(t.picked_forward_return_pct - t.peer_median_forward_return_pct for t in trials)
        if trials
        else 0.0
    )
    return CrossSectionalTestResult(
        trials=trials, wins=wins, losses=losses, ties=ties,
        win_rate_p_value=p_value, mean_excess_return_pct=mean_excess,
    )
