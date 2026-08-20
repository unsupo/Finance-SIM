"""Statistical rigor on top of the raw composite ranking: is an apparent
edge distinguishable from noise, and how much of the testbed's evidence is
actually independent.

Two problems the composite score alone doesn't address:

1. A window's alpha (``utils/metrics.py``'s ``compute_benchmark_relative_
   metrics``) is a point estimate. "+2.7% alpha" and "+27% alpha" look
   equally meaningful without a significance test -- one could easily be
   noise, the other can't. ``alpha_p_value`` already answers this per
   window; this module doesn't recompute it, it just reads it off
   ``RunOutcome``.

2. ``StrategyTestBed``'s windows are usually *not* independent samples --
   ``scripts/rank_strategies.py``'s 10 windows share most of their
   underlying history with each other (three of them are literally
   sub-periods of two others). "10 windows agreed" overstates the
   evidence unless you know how many of those windows are genuinely
   distinct periods. ``independent_subset`` answers exactly that, and
   ``summarize_robustness`` runs a sign test (binomial, against a 50/50
   coin-flip null) using only that independent subset -- the actual,
   correct way to ask "is this a coin flip," as opposed to eyeballing a
   composite score built from correlated data.

3. A composite_score and a p-value are two different pieces of
   information, and reporting them as two separate columns/sections still
   leaves it up to whoever's reading to mentally combine "how good does
   this look" with "how much should I trust that." ``confidence_adjusted_
   ranking`` collapses both into one sortable ``holistic_score`` per
   strategy via significance-weighted shrinkage toward the benchmark.
"""

from __future__ import annotations

import bisect
import statistics
from dataclasses import dataclass

import pandas as pd

from finance_rsi.testbed.scoring import RunOutcome
from finance_rsi.testbed.window import TimeWindow
from finance_rsi.utils.statistics import binomial_two_sided_p_value, continuous_effect_p_value


def independent_subset(windows: list[TimeWindow]) -> list[TimeWindow]:
    """Maximal-*coverage* non-overlapping subset: among all sets of
    pairwise non-overlapping windows, returns the one spanning the most
    total calendar time -- classic weighted interval scheduling (DP,
    weight = window duration), not the simpler "maximize count" greedy.

    The distinction matters here specifically: given this project's actual
    window list (three tiling 5y windows 2011-2016/2016-2021/2021-2026,
    plus several shorter and overlapping ones), a naive "maximize count"
    greedy can end up preferring two noisy 1-year windows plus one 5-year
    window -- three windows, but leaving a 6-year gap uncovered -- over the
    three 5-year windows that tile the entire 15-year span with zero gaps.
    More windows isn't better evidence if the windows it picks are shorter
    and less informative than ones it left on the table; total independent
    coverage is the more meaningful notion of "how much evidence do we
    actually have," so that's what this optimizes for.
    """
    if not windows:
        return []

    by_end = sorted(windows, key=lambda w: pd.Timestamp(w.end))
    ends = [pd.Timestamp(w.end) for w in by_end]
    starts = [pd.Timestamp(w.start) for w in by_end]
    durations = [(e - s).days for s, e in zip(starts, ends)]

    n = len(by_end)
    # predecessor[i] = index of the latest window that ends on or before
    # window i's start (i.e. the last compatible, non-overlapping window),
    # or -1 if none. `ends` is sorted, so binary search finds it.
    predecessor = [bisect.bisect_right(ends, starts[i]) - 1 for i in range(n)]

    best_total = [0] * (n + 1)  # best_total[i] = max coverage using windows[:i]
    take = [False] * n
    for i in range(n):
        skip = best_total[i]
        take_value = durations[i] + best_total[predecessor[i] + 1]
        if take_value > skip:
            best_total[i + 1] = take_value
            take[i] = True
        else:
            best_total[i + 1] = skip

    chosen: list[TimeWindow] = []
    i = n - 1
    while i >= 0:
        if take[i]:
            chosen.append(by_end[i])
            i = predecessor[i]
        else:
            i -= 1
    return list(reversed(chosen))


@dataclass(frozen=True)
class RobustnessReport:
    strategy: str
    independent_windows: list[str]
    """Labels of the windows actually used -- i.e. the maximal
    non-overlapping subset, not every window the testbed ran."""

    wins_vs_benchmark: int
    losses_vs_benchmark: int
    ties_vs_benchmark: int

    win_rate_p_value: float
    """Two-sided binomial p-value of the *raw return* win/loss record
    (post_tax_cagr_pct) against a 50/50 coin-flip null, computed using
    *only* the independent windows above. High (e.g. > 0.05) means "can't
    statistically distinguish this raw-return record from a coin flip."
    Raw return conflates two things: genuine skill, and simply carrying
    more market (beta) exposure than the benchmark -- see
    alpha_win_rate_p_value for the lens that separates them."""

    alpha_wins_vs_benchmark: int
    alpha_losses_vs_benchmark: int
    """Same sign-test, but on alpha_pct (beta-adjusted excess return)
    instead of raw post_tax_cagr_pct -- isolates whether the strategy beat
    its own beta-implied benchmark exposure, not just whether it beat the
    benchmark's raw number. A strategy that's simply more market-sensitive
    than the benchmark can win on raw CAGR in a strong market while having
    no real (or even negative) alpha -- this is the lens that would catch
    that, which win_rate_p_value alone cannot."""

    alpha_win_rate_p_value: float

    cagr_effect_p_value: float
    """Continuous (magnitude-aware), not sign-only, p-value on the same
    independent-window CAGR gaps that produce wins_vs_benchmark/
    losses_vs_benchmark above -- see utils/statistics.py's
    continuous_effect_p_value. This is what confidence_adjusted_ranking
    actually uses; win_rate_p_value/alpha_win_rate_p_value are kept mainly
    for the human-readable W-L record. A sign-only test at n=3 can only
    ever produce p=0.25 or p=1.0, which makes a strategy with a big,
    somewhat-consistent edge indistinguishable from one with a tiny,
    inconsistent edge whenever neither happens to be unanimous -- exactly
    the failure mode that made three very differently-performing
    strategies (very different composite_scores) all land on identical
    confidence=0.0 in an earlier version of this ranking."""

    alpha_effect_p_value: float
    """Same continuous test, on the independent windows' alpha_pct values
    directly (already benchmark-relative, so no gap needed)."""

    significant_alpha_windows: list[str]
    """Every window (independent or not -- more data points here is fine,
    unlike the win-rate tests above) where alpha_p_value < 0.05, i.e. where
    the excess return was large enough relative to its own volatility to
    be distinguishable from zero in that window alone."""


def summarize_robustness(
    outcomes: list[RunOutcome], windows: list[TimeWindow], *, strategy: str, benchmark_name: str
) -> RobustnessReport:
    independent_labels = {w.label for w in independent_subset(windows)}
    by_key = {(o.strategy, o.window_label): o for o in outcomes}

    wins = losses = ties = 0
    alpha_wins = alpha_losses = 0
    cagr_gaps: list[float] = []
    alpha_values: list[float] = []
    for label in independent_labels:
        this = by_key.get((strategy, label))
        bench = by_key.get((benchmark_name, label))
        if this is None or bench is None:
            continue
        cagr_gaps.append(this.post_tax_cagr_pct - bench.post_tax_cagr_pct)
        if this.post_tax_cagr_pct > bench.post_tax_cagr_pct:
            wins += 1
        elif this.post_tax_cagr_pct < bench.post_tax_cagr_pct:
            losses += 1
        else:
            ties += 1

        if this.alpha_pct is not None:
            alpha_values.append(this.alpha_pct)
            if this.alpha_pct > 0:
                alpha_wins += 1
            elif this.alpha_pct < 0:
                alpha_losses += 1

    p_value = binomial_two_sided_p_value(wins, wins + losses)  # ties don't count as evidence either way
    alpha_p_value = binomial_two_sided_p_value(alpha_wins, alpha_wins + alpha_losses)
    cagr_effect_p_value = continuous_effect_p_value(cagr_gaps)
    alpha_effect_p_value = continuous_effect_p_value(alpha_values) if alpha_values else 1.0

    significant_alpha_windows = [
        o.window_label
        for o in outcomes
        if o.strategy == strategy and o.alpha_p_value is not None and o.alpha_p_value < 0.05
    ]

    return RobustnessReport(
        strategy=strategy,
        independent_windows=sorted(independent_labels),
        wins_vs_benchmark=wins,
        losses_vs_benchmark=losses,
        ties_vs_benchmark=ties,
        win_rate_p_value=p_value,
        alpha_wins_vs_benchmark=alpha_wins,
        alpha_losses_vs_benchmark=alpha_losses,
        alpha_win_rate_p_value=alpha_p_value,
        cagr_effect_p_value=cagr_effect_p_value,
        alpha_effect_p_value=alpha_effect_p_value,
        significant_alpha_windows=significant_alpha_windows,
    )


def _normalized_effort_gaps(
    outcomes: list[RunOutcome], strategies: pd.Series, benchmark_name: str, *, metric
) -> dict[str, float]:
    """For each non-benchmark strategy, how much more of ``metric`` (e.g.
    turnover_rate or total_trades) it averages above the benchmark,
    min-max normalized to [0, 1] across the compared strategies -- 0.0 for
    a strategy at or below the benchmark's own level, 1.0 for whichever
    strategy has the largest gap. Averaged across *all* windows the
    testbed ran (not just the independent subset used for significance
    testing): this is a descriptive "how much effort does this typically
    take" estimate, not a hypothesis test, so using more data makes it a
    better estimate rather than overstating independent evidence.
    """
    avg_by_strategy: dict[str, float] = {}
    for strategy_name in strategies:
        values = [metric(o) for o in outcomes if o.strategy == strategy_name]
        avg_by_strategy[strategy_name] = statistics.mean(values) if values else 0.0

    benchmark_avg = avg_by_strategy.get(benchmark_name, 0.0)
    gaps = {s: max(0.0, avg_by_strategy[s] - benchmark_avg) for s in strategies if s != benchmark_name}
    max_gap = max(gaps.values()) if gaps else 0.0
    return {s: (gap / max_gap if max_gap > 0 else 0.0) for s, gap in gaps.items()}


def confidence_adjusted_ranking(
    ranking: pd.DataFrame,
    outcomes: list[RunOutcome],
    windows: list[TimeWindow],
    *,
    benchmark_name: str,
    practicality_weight: float = 0.10,
) -> pd.DataFrame:
    """Collapses ``testbed/scoring.py``'s per-horizon composite_score *and*
    this module's robustness significance testing into one sortable number
    per strategy: ``holistic_score``.

    The composite score alone answers "what's our best point estimate of
    this strategy's risk-adjusted return." It does not answer "how much
    should we trust that estimate" -- a strategy that scores well only
    because of one lucky window looks identical, in that column alone, to
    one with a real, consistent edge. Reporting composite_score as "the"
    ranking (which is exactly what get asked for when someone wants "one
    number") would silently launder that distinction away.

    The fix: shrink each non-benchmark strategy's composite_score toward
    the *benchmark's own* composite_score by (1 - confidence), where
    confidence = 1 - max(cagr_effect_p_value, alpha_effect_p_value) (both
    from summarize_robustness, built from only the independent/non-
    overlapping windows). Two lenses, combined conservatively (the
    *larger*, i.e. least-significant, p-value wins): raw return
    (cagr_effect_p_value) conflates skill with simply carrying more market
    exposure than the benchmark, and alpha (alpha_effect_p_value) is the
    beta-adjusted lens that separates them. A strategy only keeps
    confidence if *both* lenses agree there's a real effect -- if either
    one says "consistent with no effect," that's what gets used. This
    matters concretely: a strategy can win on raw CAGR in a strong market
    purely by being more volatile/market-sensitive than the benchmark
    while having no real (or negative) alpha, and the raw-return lens
    alone would silently credit that as a real edge.

    Both lenses are the *continuous*, magnitude-aware test
    (``utils/statistics.py``'s ``continuous_effect_p_value``, a one-sample
    t-test on the actual per-window values), not a sign-only binomial win/
    loss count -- an earlier version of this function used the binomial
    version and, at only 3 independent windows available, it can only ever
    produce two possible p-values (0.25 or 1.0). That meant three
    strategies with wildly different composite_scores (and wildly
    different underlying record *shapes* -- a big win offset by two modest
    losses looks nothing like three consistent, similar-sized losses) all
    landed on the exact same confidence=0.0, which is more informative
    than it should be: it says "equally unproven," not "equally likely to
    be real." The continuous version uses each window's actual excess
    return, so a small-but-consistent effect and a noisy effect dominated
    by one outlier -- which a sign-only test cannot tell apart even though
    they represent very different evidence -- get meaningfully different
    confidence.

    A strategy with the binding p-value at (or near) 1.0 gets confidence
    at (or near) 0 and its holistic_score approaches the benchmark's own
    score -- "statistically indistinguishable from the benchmark," not
    "ranked at face value on an unproven point estimate." A strategy with
    a strong, significant record on *both* lenses keeps nearly all of its
    raw composite_score's distance from the benchmark. Confidence is now a
    continuum, not a near-binary floor.

    This is a transparent, monotonic heuristic (not a rigorous Bayesian
    posterior) -- documented as such rather than oversold.

    It also applies a *slight*, explicitly separate ``practicality_weight``
    penalty for operational effort above the benchmark's -- averaged
    equally from two signals, both already computed per-run:
    turnover_rate (gross notional traded, a proxy for tax-lot/capital
    friction) and total_trades (a raw decision count). Turnover alone is
    a biased effort signal on its own: it divides by *starting* capital,
    so a strategy whose balance compounded a lot shows inflated turnover
    in later trades even at an unchanged trading *frequency* -- exactly
    what happened for the strategy that grew the most in this project's
    real runs. total_trades isn't affected by capital size at all, so
    blending the two keeps "traded a lot of dollars" and "made a lot of
    decisions" from being conflated into one misleading number.

    Deliberately small and separate from the confidence shrinkage above,
    which is grounded in actual significance testing -- there's no
    equally principled "market price" for a unit of manual effort, so this
    stays a minor tie-breaker, not something that can flip a strategy with
    a real, significant edge below the benchmark on its own. It only ever
    pulls a strategy *down*, never up: the benchmark's own effort level is
    the zero point.
    """
    if benchmark_name not in set(ranking["strategy"]):
        raise ValueError(f"benchmark_name {benchmark_name!r} not present in ranking")

    ranking = ranking.copy()
    benchmark_score = float(ranking.loc[ranking["strategy"] == benchmark_name, "composite_score"].iloc[0])

    normalized_turnover_gaps = _normalized_effort_gaps(
        outcomes, ranking["strategy"], benchmark_name, metric=lambda o: o.turnover_rate
    )
    normalized_trade_count_gaps = _normalized_effort_gaps(
        outcomes, ranking["strategy"], benchmark_name, metric=lambda o: float(o.total_trades)
    )

    confidences: list[float] = []
    holistic_scores: list[float] = []
    practicality_penalties: list[float] = []
    for row in ranking.itertuples(index=False):
        if row.strategy == benchmark_name:
            confidences.append(1.0)
            practicality_penalties.append(0.0)
            holistic_scores.append(row.composite_score)
            continue
        report = summarize_robustness(outcomes, windows, strategy=row.strategy, benchmark_name=benchmark_name)
        p_values = [report.cagr_effect_p_value]
        if report.alpha_wins_vs_benchmark + report.alpha_losses_vs_benchmark > 0:
            # Only include the alpha lens if it actually had trials to
            # evaluate -- an *absent* lens should abstain from the
            # combination, not silently act as "found nothing" and veto
            # a real result the other lens did have evidence for.
            p_values.append(report.alpha_effect_p_value)
        binding_p_value = max(p_values)
        confidence = 1.0 - binding_p_value
        confidences.append(confidence)

        blended_gap = (normalized_turnover_gaps[row.strategy] + normalized_trade_count_gaps[row.strategy]) / 2.0
        penalty = practicality_weight * blended_gap
        practicality_penalties.append(penalty)

        shrunk = benchmark_score + confidence * (row.composite_score - benchmark_score)
        holistic_scores.append(shrunk - penalty)

    ranking["confidence"] = confidences
    ranking["practicality_penalty"] = practicality_penalties
    ranking["holistic_score"] = holistic_scores
    ranking = ranking.sort_values("holistic_score", ascending=False).reset_index(drop=True)
    ranking["rank"] = range(1, len(ranking) + 1)
    return ranking
