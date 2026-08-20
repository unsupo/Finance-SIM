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
