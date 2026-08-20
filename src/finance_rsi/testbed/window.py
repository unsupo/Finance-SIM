"""Time windows the testbed evaluates every strategy over."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TimeWindow:
    label: str
    start: str
    """YYYY-MM-DD, inclusive."""

    end: str
    """YYYY-MM-DD, inclusive."""

    @property
    def horizon(self) -> str:
        """Which bucket this window's score contributes to in the final
        ranking (see testbed/scoring.py's RankingWeights) -- computed from
        the window's actual span rather than passed in separately, so a
        window's label/dates and its horizon bucket can never drift out of
        sync (e.g. a window actually spanning 9 years mislabeled "long"
        when a real 10y window exists elsewhere)."""
        years = (pd.Timestamp(self.end) - pd.Timestamp(self.start)).days / 365.0
        return f"{round(years)}y"
