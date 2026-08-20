"""Generic statistical primitives with no dependency on any other layer of
this project -- kept here specifically so both ``testbed/robustness.py``
(which depends on ``selection/``) and ``selection/cross_sectional.py``
(which must never depend back on ``testbed/``) can share the same tests
without creating an import cycle. ``utils/metrics.py`` also uses
``two_tailed_normal_p_value`` for alpha significance -- one implementation,
not three copies.
"""

from __future__ import annotations

import math
import statistics as _statistics


def binomial_two_sided_p_value(successes: int, trials: int, null_probability: float = 0.5) -> float:
    """Exact two-sided binomial (sign) test p-value against a null win
    rate of ``null_probability`` (default 50/50 -- "wins and losses are a
    coin flip, no real edge"). With very few trials, this will almost
    always report "can't reject the coin-flip null" even for a real edge
    -- that's the honest limit of what little data can prove, not a flaw
    in the test itself.

    Note this only uses each trial's *sign* (win/loss), discarding how
    large the win or loss was -- with very few trials that makes it a
    coarse, nearly-binary instrument (e.g. at n=3 the only possible
    p-values are 0.25 or 1.0). See ``continuous_effect_p_value`` for a
    magnitude-aware alternative.
    """
    if trials == 0:
        return 1.0

    def _pmf(k: int) -> float:
        return math.comb(trials, k) * (null_probability**k) * ((1 - null_probability) ** (trials - k))

    observed = _pmf(successes)
    return float(sum(_pmf(k) for k in range(trials + 1) if _pmf(k) <= observed + 1e-12))


def two_tailed_normal_p_value(t_stat: float) -> float:
    """Normal approximation to the two-tailed p-value of a t-statistic --
    exact enough once there are more than ~30 observations, and still a
    reasonable approximation at small n where an exact t-distribution
    would be more correct but isn't worth adding scipy as a dependency
    for."""
    z = abs(t_stat)
    return float(2.0 * (1.0 - 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))))


def continuous_effect_p_value(values: list[float]) -> float:
    """One-sample t-test-style two-tailed p-value for whether the mean of
    ``values`` differs from zero -- e.g. one number per independent time
    window (a paired CAGR gap, or an alpha estimate already relative to a
    benchmark). Unlike ``binomial_two_sided_p_value``, this uses each
    value's actual *magnitude*, not just its sign: three windows of
    [-1pp, -1pp, -1pp] and three windows of [-40pp, +38pp, -1pp] both
    "lose" 2-of-3 on a sign-only test, but the first is a small, highly
    consistent effect and the second is noise dominated by one outlier --
    a magnitude-aware test tells them apart, a sign-only one cannot.

    Needs at least 2 values to estimate variance; returns 1.0 (no
    evidence) below that, and treats a mean that isn't at least itself
    the direction of any real value (all identical, zero variance) as
    maximally confident when nonzero, uninformative when the mean is
    exactly zero -- a degenerate edge case, not the typical path.
    """
    n = len(values)
    if n < 2:
        return 1.0

    mean = _statistics.mean(values)
    stdev = _statistics.stdev(values)  # sample stdev, ddof=1
    if stdev == 0:
        return 0.0 if mean != 0 else 1.0

    t_stat = mean / (stdev / math.sqrt(n))
    return two_tailed_normal_p_value(t_stat)
