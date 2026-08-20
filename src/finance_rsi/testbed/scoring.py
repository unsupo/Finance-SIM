"""Composite strategy ranking: combines post-tax annualized return
("efficacy") and max drawdown ("risk") across an arbitrary set of
time-horizon buckets (1y, 2y, 5y, 10y, 15y, ...) into one weighted score
per strategy.

Efficacy and risk are normalized *within* each window before weighting, so
a strategy isn't penalized just because a window was a bad decade for
everyone -- ranking is always relative to the other strategies that traded
through the exact same real market conditions. Horizons are not
hardcoded to "short"/"long": a strategy that's great over 15 years but
mediocre over 1-2 years (or vice versa) should be visible as such in the
per-horizon score columns, not averaged away into two buckets.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class RunOutcome:
    """One strategy's result in one time window -- the atomic unit scoring
    operates on. The composite score (see ``rank_strategies``) is
    deliberately built from only ``post_tax_cagr_pct``/``max_drawdown_pct``
    -- everything below is real, professional-grade signal (risk-adjusted
    return, downside behavior, cost realism, benchmark alignment) that's
    reported per-run for a human (or the Judge Agent) to weigh, rather than
    folded into one more number that would just re-hide the same
    trade-offs a single composite score already risks hiding."""

    strategy: str
    window_label: str
    horizon: str
    post_tax_cagr_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    post_tax_return_pct: float

    sortino_ratio: float = 0.0
    """Sharpe using downside deviation only -- upside volatility isn't a
    risk. See utils/metrics.py's BacktestMetrics.sortino_ratio."""

    max_drawdown_duration_days: float = 0.0
    """Longest stretch (days) spent below a prior equity peak."""

    turnover_rate: float = 0.0
    """Gross notional traded as a multiple of *starting* capital -- the
    operational-realism/cost-scaling signal (high turnover -> more tax
    events and fee drag, already reflected in post_tax_cagr_pct, but
    visible here as its own diagnostic). Caveat: dividing by starting (not
    current) balance means a strategy whose capital compounded a lot will
    show inflated turnover in later trades even at an unchanged trading
    *frequency* -- see total_trades for a size-independent count."""

    total_trades: int = 0
    """Raw count of closed round-trip trades -- unlike turnover_rate, not
    affected by how much the strategy's capital grew, so it's the cleaner
    signal for "how many manual rebalancing/tax-lot-tracking decisions did
    this actually require.\""""

    tax_liability: float = 0.0

    beta: float | None = None
    """vs. the testbed's designated benchmark (StrategyTestBed's
    ``benchmark_name``). None if no benchmark was configured, or this
    outcome *is* the benchmark."""

    alpha_pct: float | None = None
    """Annualized return beyond what beta-exposure to the benchmark alone
    predicts. None under the same conditions as ``beta``."""

    tracking_error_pct: float | None = None
    """Annualized stdev of (this strategy's return - benchmark's return).
    None under the same conditions as ``beta``."""

    alpha_t_stat: float | None = None
    """OLS t-statistic for alpha_pct. None under the same conditions as
    ``beta``. See utils/metrics.py's BenchmarkRelativeMetrics."""

    alpha_p_value: float | None = None
    """Two-tailed p-value for alpha_t_stat under the null that true alpha
    is zero -- < 0.05 is the conventional "distinguishable from a coin
    flip" bar. None under the same conditions as ``beta``."""


_DEFAULT_HORIZON_WEIGHTS = {"1y": 0.10, "2y": 0.15, "5y": 0.25, "10y": 0.25, "15y": 0.25}


@dataclass(frozen=True)
class RankingWeights:
    horizon_weights: dict[str, float] = field(default_factory=lambda: dict(_DEFAULT_HORIZON_WEIGHTS))
    """Weight per horizon bucket (e.g. {"1y": 0.1, "5y": 0.25, ...}), must
    sum to 1.0. If the outcomes being ranked include a horizon this dict
    doesn't cover, ``rank_strategies`` falls back to equal-weighting
    whichever horizons are actually present rather than silently dropping
    one -- see its docstring."""

    efficacy: float = 0.6
    risk: float = 0.4

    def __post_init__(self) -> None:
        if abs(sum(self.horizon_weights.values()) - 1.0) > 1e-9:
            raise ValueError("horizon_weights must sum to 1.0")
        if abs(self.efficacy + self.risk - 1.0) > 1e-9:
            raise ValueError("efficacy + risk weights must sum to 1.0")


def _normalize(values: dict[str, float], *, higher_is_better: bool) -> dict[str, float]:
    """Min-max scale to [0, 1] within one window's set of strategies. All
    strategies tied (e.g. a single-strategy window) score 1.0 -- there's no
    relative information to rank on, so no strategy is penalized for it."""
    lo, hi = min(values.values()), max(values.values())
    if hi == lo:
        return {k: 1.0 for k in values}
    return {k: (v - lo) / (hi - lo) if higher_is_better else (hi - v) / (hi - lo) for k, v in values.items()}


def _horizon_sort_key(horizon: str) -> tuple[int, float | str]:
    """Sorts "Ny"-shaped horizons (what TimeWindow.horizon actually
    produces) in numeric order; any other label sorts after, alphabetically
    -- keeps the ranking table's column order sane without assuming every
    caller's horizon labels are span-derived (tests use plain strings)."""
    try:
        return (0, float(horizon.rstrip("yY")))
    except ValueError:
        return (1, horizon)


def rank_strategies(outcomes: list[RunOutcome], weights: RankingWeights = RankingWeights()) -> pd.DataFrame:
    """Rank strategies by a weighted blend of normalized efficacy and risk,
    itself blended across whichever horizon buckets the outcomes actually
    cover.

    Multiple windows sharing a horizon (e.g. three different "5y" slices
    of history) are averaged within that horizon before the cross-horizon
    blend is applied. The returned table includes one ``{horizon}_score``
    column per bucket present, specifically so a strategy that's only
    strong at one horizon length is visible in the table, not hidden
    inside an average.

    Horizon weights are renormalized over the horizons actually present in
    ``outcomes`` (e.g. running only 1y/2y windows still produces a valid
    composite using just those two, reweighted to sum to 1) -- a horizon
    with no configured weight falls back to an equal share rather than
    silently contributing zero.
    """
    df = pd.DataFrame([o.__dict__ for o in outcomes])
    horizon_scores: dict[tuple[str, str], list[float]] = defaultdict(list)

    for (_window_label, horizon), group in df.groupby(["window_label", "horizon"]):
        cagr_norm = _normalize(dict(zip(group["strategy"], group["post_tax_cagr_pct"])), higher_is_better=True)
        dd_norm = _normalize(dict(zip(group["strategy"], group["max_drawdown_pct"])), higher_is_better=False)
        for strategy in group["strategy"]:
            score = weights.efficacy * cagr_norm[strategy] + weights.risk * dd_norm[strategy]
            horizon_scores[(strategy, horizon)].append(score)

    horizons_present = sorted(df["horizon"].unique(), key=_horizon_sort_key)
    raw = {h: weights.horizon_weights.get(h, 0.0) for h in horizons_present}
    total = sum(raw.values())
    if total <= 0:
        raw = {h: 1.0 for h in horizons_present}
        total = len(horizons_present)
    norm_weights = {h: w / total for h, w in raw.items()}

    rows = []
    for strategy in df["strategy"].unique():
        row: dict[str, object] = {"strategy": strategy}
        composite = 0.0
        for h in horizons_present:
            scores = horizon_scores.get((strategy, h), [])
            avg = sum(scores) / len(scores) if scores else 0.0
            row[f"{h}_score"] = avg
            composite += norm_weights[h] * avg
        row["composite_score"] = composite
        rows.append(row)

    ranking = pd.DataFrame(rows).sort_values("composite_score", ascending=False).reset_index(drop=True)
    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    return ranking
