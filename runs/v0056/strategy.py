"""Runs a strategy that rotates its entire capital pool sequentially across
a series of instruments -- e.g. "hold whichever stock currently ranks #1
on some signal, rotate to the new #1 when it changes."

``BacktestRunner`` runs one strategy against one instrument for a whole
backtest, which is the right primitive for most strategies (including
independent multi-asset sleeves, e.g. the GTAA strategies elsewhere in this
project -- see the framework memory for why those don't need this).
Sequential rotation is different: it's *one* capital pool moving through
*different* instruments over time, which NautilusTrader has no native
single-simulation primitive for (each instrument needs its own venue/engine
setup). ``RotationRunner`` is the reusable, tested version of what would
otherwise be hand-chained analysis-script glue every time -- callers
specify *what* to hold and *when*, not how fills, position-ID collisions,
tax netting, or equity-curve stitching work.

The output is a normal ``BacktestRunResult``, so ``compute_metrics(...,
taxes=...)`` and everything downstream (VersionStore, chart comparisons)
work completely unchanged -- a rotation is invisible past this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

import pandas as pd

from finance_rsi.engine.buy_and_hold_strategy import BuyAndHoldConfig, BuyAndHoldStrategy
from finance_rsi.engine.config import EngineConfig
from finance_rsi.engine.data import bar_type_1day, make_equity_instrument, ohlcv_to_bars
from finance_rsi.engine.runner import BacktestRunner, BacktestRunResult

_EXIT_FILL_BUFFER_DAYS = 10
"""Extra calendar days of data fed past each leg's intended end date, so
the exit order (submitted once price data reaches that date) has at least
one more bar to actually fill on. Without this, the exit is submitted but
the backtest ends before it can be processed -- confirmed by tracing a run
where the SELL order was INITIALIZED but the engine tore down before it
reached the matching engine, leaving the position open with $0 realized
gain despite `close_on_stop`-style intent. See BuyAndHoldConfig.exit_date."""


@dataclass(frozen=True)
class RotationLeg:
    ticker: str
    start: pd.Timestamp
    stop: pd.Timestamp
    """Intended end of this holding period (start of the next leg, or the
    overall backtest end for the last leg)."""


class RotationRunner:
    """Chains BuyAndHoldStrategy runs across a sequence of instruments,
    carrying capital from one leg's exit into the next leg's entry, and
    returns one combined BacktestRunResult.
    """

    def __init__(self, engine_config: EngineConfig) -> None:
        self.engine_config = engine_config

    def run(
        self,
        legs: list[RotationLeg],
        ohlcv_by_ticker: dict[str, pd.DataFrame],
        *,
        starting_balance: Decimal,
    ) -> BacktestRunResult:
        if not legs:
            raise ValueError("RotationRunner.run() needs at least one leg")

        capital = starting_balance
        equity_segments: list[pd.Series] = []
        position_frames: list[pd.DataFrame] = []
        fill_frames: list[pd.DataFrame] = []
        first_leg_result: BacktestRunResult | None = None

        for i, leg in enumerate(legs):
            df = ohlcv_by_ticker[leg.ticker]
            is_last_leg = i == len(legs) - 1
            data_end = leg.stop if is_last_leg else leg.stop + pd.Timedelta(days=_EXIT_FILL_BUFFER_DAYS)
            window = df[(df["timestamp"] >= leg.start) & (df["timestamp"] <= data_end)].reset_index(drop=True)
            if len(window) < 2:
                raise ValueError(f"Not enough bars for {leg.ticker} {leg.start.date()}-{leg.stop.date()}")

            instrument = make_equity_instrument(leg.ticker, "SIM")
            bar_type = bar_type_1day(instrument.id)
            bars = ohlcv_to_bars(
                window, bar_type,
                price_precision=instrument.price_precision,
                size_precision=instrument.size_precision,
            )
            leg_config = self.engine_config.model_copy(
                update={"venue": self.engine_config.venue.model_copy(update={"starting_balance": capital})}
            )
            strategy = BuyAndHoldStrategy(
                config=BuyAndHoldConfig(
                    instrument_id=instrument.id,
                    bar_type=bar_type,
                    exit_date=None if is_last_leg else str(leg.stop.date()),
                )
            )
            result = BacktestRunner(leg_config).run(
                instrument=instrument, bar_type=bar_type, bars=bars, strategy=strategy
            )
            if first_leg_result is None:
                first_leg_result = result

            equity = result.equity_curve[result.equity_curve.index <= leg.stop]
            equity_segments.append(equity)
            capital = Decimal(str(float(equity.iloc[-1])))

            # Position/order IDs restart from "-000" in every fresh
            # BacktestEngine, so the same ticker appearing in two different
            # legs collides on the exact same label after a naive concat --
            # this is what broke calculate_tax_liability's row lookups the
            # first time this was hand-rolled in an analysis script. Prefix
            # with the leg index to guarantee uniqueness.
            positions = result.positions_report.copy()
            positions.index = [f"leg{i}-{idx}" for idx in positions.index]
            position_frames.append(positions)

            fills = result.fills_report.copy()
            fills.index = [f"leg{i}-{idx}" for idx in fills.index]
            fill_frames.append(fills)

        combined_equity = pd.concat(equity_segments).sort_index()
        combined_equity = combined_equity[~combined_equity.index.duplicated(keep="last")]

        combined_cfg = self.engine_config.model_copy(
            update={"venue": self.engine_config.venue.model_copy(update={"starting_balance": starting_balance})}
        )

        return BacktestRunResult(
            engine_config=combined_cfg,
            instrument=first_leg_result.instrument,
            result=first_leg_result.result,
            fills_report=pd.concat(fill_frames),
            positions_report=pd.concat(position_frames),
            account_report=first_leg_result.account_report,
            equity_curve=combined_equity,
        )


"""Combines N independent (parallel, non-interacting) sleeve results into
one equal-weighted portfolio BacktestRunResult.

Distinct from ``rotation.py``'s ``RotationRunner``, which chains legs
*sequentially* (one capital pool moving through different instruments over
time). This module is for sleeves that run *simultaneously* and never
interact -- e.g. the GTAA-style "5 asset classes, each independently
trend-timed" strategy, or "5 sector picks, each independently rotated."

This combine logic (reindex equity curves to a common date range and sum,
concatenate positions/fills with collision-proof index labels) was
hand-rolled three separate times in analysis scripts before being
extracted here -- the same "should be handled automatically behind the
scenes" problem RotationRunner was built to fix for sequential legs.
"""

from __future__ import annotations

from decimal import Decimal

import pandas as pd

from finance_rsi.engine.runner import BacktestRunResult


def combine_sleeves(results: list[BacktestRunResult], total_capital: Decimal) -> BacktestRunResult:
    if not results:
        raise ValueError("combine_sleeves() needs at least one result")

    index = pd.date_range(
        min(r.equity_curve.index.min() for r in results),
        max(r.equity_curve.index.max() for r in results),
        freq="D",
        tz="UTC",
    )
    combined_equity = sum(r.equity_curve.reindex(index).ffill().fillna(0) for r in results)

    # Each sleeve is a fresh BacktestEngine, so position/order IDs restart
    # from "-000" independently in every sleeve -- concatenating naively
    # collides whenever two sleeves happen to trade the same ticker (this
    # broke calculate_tax_liability's row lookups the first time this
    # combine logic was hand-rolled, before RotationRunner's identical fix
    # was extracted the same way).
    positions_frames, fills_frames = [], []
    for i, r in enumerate(results):
        positions = r.positions_report.copy()
        positions.index = [f"sleeve{i}-{idx}" for idx in positions.index]
        positions_frames.append(positions)

        fills = r.fills_report.copy()
        fills.index = [f"sleeve{i}-{idx}" for idx in fills.index]
        fills_frames.append(fills)

    combined_cfg = results[0].engine_config.model_copy(
        update={"venue": results[0].engine_config.venue.model_copy(update={"starting_balance": total_capital})}
    )

    return BacktestRunResult(
        engine_config=combined_cfg,
        instrument=results[0].instrument,
        result=results[0].result,
        fills_report=pd.concat(fills_frames),
        positions_report=pd.concat(positions_frames),
        account_report=results[0].account_report,
        equity_curve=combined_equity,
    )


"""Strategy pattern: pluggable stock-scoring methodologies.

``TopPickSelector`` (selector.py) depends only on the ``RankingStrategy``
interface, never on what specific formula is behind it. Swapping
value+quality for pure momentum, a different factor blend, or an entirely
different model means writing one new class here -- the selector, the
repositories, and every backtest built on top of them are unchanged. This
is exactly the generalization the original value+quality formula needed:
it was written inline, once, coupled to one specific analysis script.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from finance_rsi.data.repositories import PointInTimeFundamentals


class RankingStrategy(ABC):
    @abstractmethod
    def rank(
        self, candidates: list[PointInTimeFundamentals], prices: dict[str, float]
    ) -> pd.DataFrame:
        """Full ranking, best first. Must include a ``ticker`` column and
        a ``score`` column; implementations may add extra columns for
        debugging/inspection. ``prices`` maps ticker -> point-in-time
        price, for strategies that need it (e.g. earnings yield);
        strategies that don't need price are free to ignore it."""

    def best(
        self, candidates: list[PointInTimeFundamentals], prices: dict[str, float]
    ) -> str | None:
        """Convenience built on ``rank`` -- the common case callers want."""
        ranking = self.rank(candidates, prices)
        return str(ranking.iloc[0]["ticker"]) if len(ranking) else None


class ValueQualityRankingStrategy(RankingStrategy):
    """50/50 blend of earnings yield (value) and ROE (quality) percentile
    ranks within the candidate set.

    ROE is winsorized (capped, not excluded) at ``roe_cap`` before
    ranking: buyback-heavy companies can report a tiny equity base that
    makes ROE balloon to triple digits, which isn't a real quality signal
    -- it's a book-value artifact. Lockheed Martin showed ~7,600% ROE
    uncapped in this project's own data.
    """

    def __init__(
        self,
        *,
        value_weight: float = 0.5,
        quality_weight: float = 0.5,
        roe_cap: float = 0.60,
    ) -> None:
        if abs(value_weight + quality_weight - 1.0) > 1e-9:
            raise ValueError("value_weight + quality_weight must sum to 1.0")
        self.value_weight = value_weight
        self.quality_weight = quality_weight
        self.roe_cap = roe_cap

    def rank(
        self, candidates: list[PointInTimeFundamentals], prices: dict[str, float]
    ) -> pd.DataFrame:
        rows = []
        for c in candidates:
            price = prices.get(c.ticker)
            if price is None or price <= 0 or c.eps_diluted <= 0:
                continue
            rows.append(
                {
                    "ticker": c.ticker,
                    "earnings_yield": c.eps_diluted / price,
                    "roe": min(c.roe, self.roe_cap),
                }
            )
        df = pd.DataFrame(rows)
        if len(df) == 0:
            return df

        df["ey_rank"] = df["earnings_yield"].rank(pct=True)
        df["roe_rank"] = df["roe"].rank(pct=True)
        df["score"] = self.value_weight * df["ey_rank"] + self.quality_weight * df["roe_rank"]
        return df.sort_values("score", ascending=False).reset_index(drop=True)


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
