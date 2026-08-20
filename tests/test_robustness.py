from __future__ import annotations

import pytest

from finance_rsi.testbed.robustness import RobustnessReport, independent_subset, summarize_robustness
from finance_rsi.testbed.scoring import RunOutcome
from finance_rsi.testbed.window import TimeWindow


def test_independent_subset_drops_overlapping_windows():
    windows = [
        TimeWindow(label="2011-2016", start="2011-08-01", end="2016-08-01"),
        TimeWindow(label="2016-2021", start="2016-08-01", end="2021-08-01"),
        TimeWindow(label="2021-2026", start="2021-08-01", end="2026-08-01"),
        # Overlaps both the first and second window -- must be dropped.
        TimeWindow(label="2011-2021", start="2011-08-01", end="2021-08-01"),
        # Overlaps everything -- must be dropped.
        TimeWindow(label="2011-2026", start="2011-08-01", end="2026-08-01"),
    ]

    result = independent_subset(windows)

    assert {w.label for w in result} == {"2011-2016", "2016-2021", "2021-2026"}


def test_independent_subset_keeps_back_to_back_non_overlapping_windows():
    windows = [
        TimeWindow(label="a", start="2020-01-01", end="2021-01-01"),
        TimeWindow(label="b", start="2021-01-01", end="2022-01-01"),
    ]
    assert len(independent_subset(windows)) == 2


def test_independent_subset_prefers_total_coverage_over_raw_count():
    # Two short windows (1y each) are individually compatible with the
    # first 5y window and with each other -- a "maximize count" greedy
    # would pick [5y, 1y, 1y] (3 windows, 7y covered, gap in the middle).
    # The right answer covers more total history with the same window
    # count: the three 5y windows tile 2011-2026 with zero gaps.
    windows = [
        TimeWindow(label="2011-2016 (5y)", start="2011-08-01", end="2016-08-01"),
        TimeWindow(label="2016-2021 (5y)", start="2016-08-01", end="2021-08-01"),
        TimeWindow(label="2021-2026 (5y)", start="2021-08-01", end="2026-08-01"),
        TimeWindow(label="2018-2019 (1y)", start="2018-08-01", end="2019-08-01"),
        TimeWindow(label="2025-2026 (1y)", start="2025-08-01", end="2026-08-01"),
    ]

    result = independent_subset(windows)

    assert {w.label for w in result} == {"2011-2016 (5y)", "2016-2021 (5y)", "2021-2026 (5y)"}


def _outcome(
    strategy: str,
    window_label: str,
    cagr: float,
    alpha_p: float | None = None,
    alpha_pct: float | None = None,
    turnover_rate: float = 0.0,
    total_trades: int = 0,
) -> RunOutcome:
    return RunOutcome(
        strategy=strategy, window_label=window_label, horizon="5y",
        post_tax_cagr_pct=cagr, max_drawdown_pct=10.0, sharpe_ratio=1.0, post_tax_return_pct=cagr,
        alpha_p_value=alpha_p, alpha_pct=alpha_pct, turnover_rate=turnover_rate, total_trades=total_trades,
    )


def test_summarize_robustness_counts_wins_only_on_independent_windows():
    windows = [
        TimeWindow(label="2011-2016", start="2011-08-01", end="2016-08-01"),
        TimeWindow(label="2016-2021", start="2016-08-01", end="2021-08-01"),
        TimeWindow(label="2021-2026", start="2021-08-01", end="2026-08-01"),
        # Overlapping aggregate window -- Strategy wins here too, but it
        # must NOT be double-counted as a 4th independent trial.
        TimeWindow(label="2011-2026", start="2011-08-01", end="2026-08-01"),
    ]
    outcomes = [
        _outcome("Strategy", "2011-2016", cagr=5.0),
        _outcome("Benchmark", "2011-2016", cagr=10.0),  # Strategy loses
        _outcome("Strategy", "2016-2021", cagr=15.0),
        _outcome("Benchmark", "2016-2021", cagr=10.0),  # Strategy wins
        _outcome("Strategy", "2021-2026", cagr=20.0),
        _outcome("Benchmark", "2021-2026", cagr=10.0),  # Strategy wins
        _outcome("Strategy", "2011-2026", cagr=20.0),
        _outcome("Benchmark", "2011-2026", cagr=10.0),  # would also be a win, but not independent
    ]

    report = summarize_robustness(outcomes, windows, strategy="Strategy", benchmark_name="Benchmark")

    assert isinstance(report, RobustnessReport)
    assert set(report.independent_windows) == {"2011-2016", "2016-2021", "2021-2026"}
    assert report.wins_vs_benchmark == 2
    assert report.losses_vs_benchmark == 1
    assert report.ties_vs_benchmark == 0
    # 2/3 wins is close to a coin flip -- should not be a low p-value.
    assert report.win_rate_p_value > 0.3


def _non_overlapping_windows(n: int) -> list[TimeWindow]:
    return [TimeWindow(label=f"w{i}", start=f"{2000 + i}-01-01", end=f"{2001 + i}-01-01") for i in range(n)]


def test_confidence_adjusted_ranking_collapses_to_benchmark_score_when_record_is_a_coin_flip():
    import pandas as pd

    from finance_rsi.testbed.robustness import confidence_adjusted_ranking

    windows = _non_overlapping_windows(2)
    outcomes = [
        _outcome("Benchmark", "w0", cagr=10.0),
        _outcome("TiedFlip", "w0", cagr=15.0),  # win
        _outcome("Benchmark", "w1", cagr=10.0),
        _outcome("TiedFlip", "w1", cagr=5.0),  # loss -- 1W-1L, p == 1.0 exactly
    ]
    ranking = pd.DataFrame(
        {"strategy": ["Benchmark", "TiedFlip"], "composite_score": [0.50, 0.90]}
    )

    result = confidence_adjusted_ranking(ranking, outcomes, windows, benchmark_name="Benchmark")

    by_strategy = result.set_index("strategy")
    assert by_strategy.loc["TiedFlip", "confidence"] == pytest.approx(0.0)
    assert by_strategy.loc["TiedFlip", "holistic_score"] == pytest.approx(by_strategy.loc["Benchmark", "holistic_score"])
    assert by_strategy.loc["Benchmark", "holistic_score"] == pytest.approx(0.50)


def test_confidence_adjusted_ranking_keeps_most_of_the_gap_for_a_confident_record():
    import pandas as pd

    from finance_rsi.testbed.robustness import confidence_adjusted_ranking

    windows = _non_overlapping_windows(4)
    outcomes = [_outcome("Benchmark", f"w{i}", cagr=10.0) for i in range(4)]
    outcomes += [_outcome("StrongEdge", f"w{i}", cagr=20.0) for i in range(4)]  # wins all 4 -> low p
    ranking = pd.DataFrame({"strategy": ["Benchmark", "StrongEdge"], "composite_score": [0.50, 0.90]})

    result = confidence_adjusted_ranking(ranking, outcomes, windows, benchmark_name="Benchmark")

    by_strategy = result.set_index("strategy")
    confidence = by_strategy.loc["StrongEdge", "confidence"]
    assert confidence > 0.8  # 4/4 wins is unlikely under a coin-flip null
    # holistic_score should sit close to (not exactly at) the raw composite_score of 0.90.
    assert by_strategy.loc["StrongEdge", "holistic_score"] > 0.85
    assert result.iloc[0]["strategy"] == "StrongEdge"  # still ranked #1 by holistic_score


def test_confidence_adjusted_ranking_alpha_lens_can_veto_an_impressive_cagr_record():
    # BetaRider wins on raw CAGR every time (4W-0L, p=0.125 on that lens
    # alone -- would look fairly convincing in isolation), but its alpha
    # sign is a coin flip (2 positive, 2 negative -- p=1.0): the raw-return
    # win streak isn't backed by any consistent beta-adjusted edge, it's
    # explained by carrying more market exposure than the benchmark. The
    # conservative (max-p) combination must let the weak alpha lens veto
    # the confidence the CAGR lens alone would have granted.
    import pandas as pd

    from finance_rsi.testbed.robustness import confidence_adjusted_ranking

    windows = _non_overlapping_windows(4)
    outcomes = [_outcome("Benchmark", f"w{i}", cagr=10.0) for i in range(4)]
    outcomes += [
        _outcome("BetaRider", f"w{i}", cagr=20.0, alpha_pct=(1.0 if i % 2 == 0 else -1.0)) for i in range(4)
    ]
    ranking = pd.DataFrame({"strategy": ["Benchmark", "BetaRider"], "composite_score": [0.50, 0.90]})

    result = confidence_adjusted_ranking(ranking, outcomes, windows, benchmark_name="Benchmark")

    by_strategy = result.set_index("strategy")
    # Despite a perfect 4-0 raw-CAGR record, the alpha lens found nothing
    # -- combined confidence must collapse toward 0, not toward the high
    # confidence the CAGR lens alone would imply.
    assert by_strategy.loc["BetaRider", "confidence"] == pytest.approx(0.0)
    assert by_strategy.loc["BetaRider", "holistic_score"] == pytest.approx(by_strategy.loc["Benchmark", "holistic_score"])


def test_confidence_adjusted_ranking_rejects_missing_benchmark():
    import pandas as pd

    from finance_rsi.testbed.robustness import confidence_adjusted_ranking

    ranking = pd.DataFrame({"strategy": ["A"], "composite_score": [0.5]})
    with pytest.raises(ValueError):
        confidence_adjusted_ranking(ranking, [], [], benchmark_name="NotPresent")


def test_summarize_robustness_flags_significant_alpha_windows_regardless_of_independence():
    windows = [TimeWindow(label="w1", start="2020-01-01", end="2021-01-01")]
    outcomes = [
        _outcome("Strategy", "w1", cagr=10.0, alpha_p=0.01),
        _outcome("Benchmark", "w1", cagr=5.0),
    ]
    report = summarize_robustness(outcomes, windows, strategy="Strategy", benchmark_name="Benchmark")
    assert report.significant_alpha_windows == ["w1"]


def test_confidence_adjusted_ranking_penalizes_high_turnover_even_when_tied_on_confidence():
    # HighEffort ties with the benchmark on confidence (1W-1L -> p=1.0,
    # confidence=0) exactly like the earlier "coin flip" test -- but it
    # trades 50x more than the benchmark to get there. A strategy that
    # demands vastly more manual effort/tax complexity for an *unproven*
    # edge should rank strictly *below* the benchmark, not tied with it.
    import pandas as pd

    from finance_rsi.testbed.robustness import confidence_adjusted_ranking

    windows = _non_overlapping_windows(2)
    outcomes = [
        _outcome("Benchmark", "w0", cagr=10.0, turnover_rate=1.0),
        _outcome("HighEffort", "w0", cagr=15.0, turnover_rate=50.0),  # win
        _outcome("Benchmark", "w1", cagr=10.0, turnover_rate=1.0),
        _outcome("HighEffort", "w1", cagr=5.0, turnover_rate=50.0),  # loss -- tied, p == 1.0
    ]
    ranking = pd.DataFrame({"strategy": ["Benchmark", "HighEffort"], "composite_score": [0.50, 0.90]})

    result = confidence_adjusted_ranking(ranking, outcomes, windows, benchmark_name="Benchmark")

    by_strategy = result.set_index("strategy")
    assert by_strategy.loc["HighEffort", "confidence"] == pytest.approx(0.0)
    assert by_strategy.loc["HighEffort", "practicality_penalty"] > 0.0
    assert by_strategy.loc["HighEffort", "holistic_score"] < by_strategy.loc["Benchmark", "holistic_score"]
    assert result.iloc[0]["strategy"] == "Benchmark"  # benchmark now wins the tie outright


def test_confidence_adjusted_ranking_practicality_penalty_stays_slight_for_a_real_edge():
    # A strategy with a genuinely strong, significant edge should not have
    # that edge erased by a *slight* turnover penalty -- it's a
    # tie-breaker, not a dominant factor.
    import pandas as pd

    from finance_rsi.testbed.robustness import confidence_adjusted_ranking

    windows = _non_overlapping_windows(4)
    outcomes = [_outcome("Benchmark", f"w{i}", cagr=10.0, turnover_rate=1.0) for i in range(4)]
    outcomes += [
        _outcome("StrongEdge", f"w{i}", cagr=20.0, turnover_rate=50.0, alpha_pct=5.0) for i in range(4)
    ]
    ranking = pd.DataFrame({"strategy": ["Benchmark", "StrongEdge"], "composite_score": [0.50, 0.90]})

    result = confidence_adjusted_ranking(ranking, outcomes, windows, benchmark_name="Benchmark")

    by_strategy = result.set_index("strategy")
    assert by_strategy.loc["StrongEdge", "holistic_score"] > by_strategy.loc["Benchmark", "holistic_score"]
    assert result.iloc[0]["strategy"] == "StrongEdge"


def test_confidence_adjusted_ranking_no_penalty_when_turnover_matches_benchmark():
    import pandas as pd

    from finance_rsi.testbed.robustness import confidence_adjusted_ranking

    windows = _non_overlapping_windows(2)
    outcomes = [
        _outcome("Benchmark", "w0", cagr=10.0, turnover_rate=1.0),
        _outcome("SameEffort", "w0", cagr=15.0, turnover_rate=1.0),
        _outcome("Benchmark", "w1", cagr=10.0, turnover_rate=1.0),
        _outcome("SameEffort", "w1", cagr=5.0, turnover_rate=1.0),
    ]
    ranking = pd.DataFrame({"strategy": ["Benchmark", "SameEffort"], "composite_score": [0.50, 0.90]})

    result = confidence_adjusted_ranking(ranking, outcomes, windows, benchmark_name="Benchmark")

    assert result.set_index("strategy").loc["SameEffort", "practicality_penalty"] == pytest.approx(0.0)


def test_confidence_adjusted_ranking_trade_count_distinguishes_growth_from_trading_frequency():
    # GrewALot has high turnover purely from capital compounding (same
    # trade count as the benchmark). ManyTrades has identical turnover but
    # far more actual trade decisions. Blending trade count in must make
    # ManyTrades' penalty strictly larger than GrewALot's, even though
    # turnover alone can't tell them apart.
    import pandas as pd

    from finance_rsi.testbed.robustness import confidence_adjusted_ranking

    windows = _non_overlapping_windows(2)
    outcomes = [
        _outcome("Benchmark", "w0", cagr=10.0, turnover_rate=1.0, total_trades=2),
        _outcome("Benchmark", "w1", cagr=10.0, turnover_rate=1.0, total_trades=2),
        _outcome("GrewALot", "w0", cagr=15.0, turnover_rate=50.0, total_trades=2),
        _outcome("GrewALot", "w1", cagr=5.0, turnover_rate=50.0, total_trades=2),
        _outcome("ManyTrades", "w0", cagr=15.0, turnover_rate=50.0, total_trades=100),
        _outcome("ManyTrades", "w1", cagr=5.0, turnover_rate=50.0, total_trades=100),
    ]
    ranking = pd.DataFrame(
        {"strategy": ["Benchmark", "GrewALot", "ManyTrades"], "composite_score": [0.5, 0.8, 0.8]}
    )

    result = confidence_adjusted_ranking(ranking, outcomes, windows, benchmark_name="Benchmark")
    by_strategy = result.set_index("strategy")

    assert (
        by_strategy.loc["ManyTrades", "practicality_penalty"]
        > by_strategy.loc["GrewALot", "practicality_penalty"]
    )


def test_confidence_is_graduated_not_binary_for_same_sign_pattern_different_consistency():
    # Both TightEdge and NoisyEdge have the same 2W-1L sign pattern vs the
    # benchmark across 3 independent windows -- a sign-only (binomial)
    # test cannot tell them apart (both would land on the identical
    # p=1.0). TightEdge's excess returns are small but consistent;
    # NoisyEdge's are huge but nearly cancel out. The continuous,
    # magnitude-aware test must score them differently -- this is the
    # whole point of switching off the binomial sign test for confidence.
    import pandas as pd

    from finance_rsi.testbed.robustness import confidence_adjusted_ranking

    windows = _non_overlapping_windows(3)
    outcomes = [_outcome("Benchmark", f"w{i}", cagr=10.0) for i in range(3)]
    tight_gaps = [3.0, 3.0, -1.0]  # 2W-1L, small & consistent
    noisy_gaps = [30.0, 30.0, -58.0]  # 2W-1L, huge & nearly cancels out
    outcomes += [_outcome("TightEdge", f"w{i}", cagr=10.0 + g) for i, g in enumerate(tight_gaps)]
    outcomes += [_outcome("NoisyEdge", f"w{i}", cagr=10.0 + g) for i, g in enumerate(noisy_gaps)]
    ranking = pd.DataFrame(
        {"strategy": ["Benchmark", "TightEdge", "NoisyEdge"], "composite_score": [0.5, 0.7, 0.7]}
    )

    result = confidence_adjusted_ranking(ranking, outcomes, windows, benchmark_name="Benchmark")
    by_strategy = result.set_index("strategy")

    assert by_strategy.loc["TightEdge", "confidence"] > by_strategy.loc["NoisyEdge", "confidence"]
