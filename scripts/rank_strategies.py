#!/usr/bin/env python3
"""Single command: ranks every strategy in this project by risk-adjusted,
post-tax efficacy across a short-term and a long-term real-market window.

    python3 scripts/rank_strategies.py

Every strategy runs against real SEC EDGAR / Yahoo Finance data through the
same StrategyTestBed (finance_rsi.testbed), so this replaces hand-rolling a
new one-off comparison script every time a strategy needs to be checked
against a different decade -- see finance_rsi/testbed/ for the Strategy-
pattern adapters and the composite scoring formula.
"""

from __future__ import annotations

import os
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from finance_rsi.data.sec_edgar import SecEdgarFundamentalsRepository, SecFramesUniverseRepository
from finance_rsi.data.yahoo import YahooFinancePriceRepository
from finance_rsi.engine.config import TaxConfig
from finance_rsi.selection.cross_sectional import CrossSectionalPickTester
from finance_rsi.selection.ranking import ValueQualityRankingStrategy
from finance_rsi.testbed.adapters import (
    AgentGeneratedStrategyAdapter,
    BuyAndHoldAdapter,
    MomentumTimingAdapter,
    NaiveMeanReversionAdapter,
    SectorRotationAdapter,
)
from finance_rsi.testbed.matrix import StrategyTestBed
from finance_rsi.testbed.robustness import confidence_adjusted_ranking, summarize_robustness
from finance_rsi.testbed.window import TimeWindow

# Used two ways: StrategyTestBed (ProcessPoolExecutor, one worker process
# per (strategy, window) backtest) and CrossSectionalPickTester
# (ThreadPoolExecutor, prefetching candidate tickers' OHLCV). Capped at 4 --
# Yahoo's disk cache (data/yahoo.py) now means most fetches across workers
# are cache hits rather than redundant network calls, so this is mostly
# bounded by local CPU/disk, not network concurrency limits.
MAX_WORKERS = min(4, os.cpu_count() or 1)

# Annual rebalance dates spanning the same 2011-2026 range WINDOWS covers,
# for the cross-sectional pick test below -- independent of any one
# window's start/end, since this test evaluates every sector-year decision
# on its own, not as part of one particular portfolio's path.
CROSS_SECTIONAL_REBALANCE_DATES = [f"{y}-08-01" for y in range(2011, 2027)]

BENCHMARK_TICKER = "VTI"
# VTI is a diversified index fund (Vanguard Total Stock Market ETF), not a
# single-stock pick -- the strategy name should say so, since "beat the
# index fund" and "beat this one stock" are different, easily-conflated
# claims (see project_empirical_findings.md).
BENCHMARK_ASSET_LABEL = f"Index Fund ({BENCHMARK_TICKER})"
BENCHMARK_STRATEGY_NAME = f"Buy&Hold {BENCHMARK_ASSET_LABEL}"

WINDOWS = [
    # 1y: a calm year and a recent one -- short horizons are where
    # regime-dependence shows up most, so two contrasting single years
    # rather than one.
    TimeWindow(label="2018-2019 (1y)", start="2018-08-01", end="2019-08-01"),
    TimeWindow(label="2025-2026 (1y)", start="2025-08-01", end="2026-08-01"),
    # 2y: one spans the COVID crash + V-recovery, a genuine stress test.
    TimeWindow(label="2018-2020 (2y)", start="2018-08-01", end="2020-08-01"),
    TimeWindow(label="2024-2026 (2y)", start="2024-08-01", end="2026-08-01"),
    # 5y: three non-overlapping slices covering the full 2011-2026 span.
    TimeWindow(label="2011-2016 (5y)", start="2011-08-01", end="2016-08-01"),
    TimeWindow(label="2016-2021 (5y)", start="2016-08-01", end="2021-08-01"),
    TimeWindow(label="2021-2026 (5y)", start="2021-08-01", end="2026-08-01"),
    # 10y: two overlapping decades.
    TimeWindow(label="2011-2021 (10y)", start="2011-08-01", end="2021-08-01"),
    TimeWindow(label="2016-2026 (10y)", start="2016-08-01", end="2026-08-01"),
    # 15y: the full span, one window.
    TimeWindow(label="2011-2026 (15y)", start="2011-08-01", end="2026-08-01"),
]


def main() -> None:
    # 20y, not the 10y default: the 2011-08-01 rebalance/window start needs
    # ~15 years of history from today (2026), and Momentum's 210-day SMA
    # needs a bit of runway before that.
    price_repo = YahooFinancePriceRepository(range_="20y")
    fundamentals_repo = SecEdgarFundamentalsRepository()
    universe_repo = SecFramesUniverseRepository()
    ranking_strategy = ValueQualityRankingStrategy()

    strategies = [
        BuyAndHoldAdapter(BENCHMARK_TICKER, price_repo, asset_label=BENCHMARK_ASSET_LABEL),
        NaiveMeanReversionAdapter(BENCHMARK_TICKER, price_repo),
        MomentumTimingAdapter(BENCHMARK_TICKER, price_repo),
        SectorRotationAdapter(universe_repo, fundamentals_repo, price_repo, ranking_strategy),
    ]

    candidate_path = Path(__file__).parent.parent / "runs" / "v0532" / "strategy.py"
    if candidate_path.exists():
        with open(candidate_path, "r") as f:
            strategy_source = f.read()
        strategies.append(
            AgentGeneratedStrategyAdapter(
                "RSI Pullback (v0532)",
                strategy_source,
                BENCHMARK_TICKER,
                price_repo,
            )
        )

    tax_config = TaxConfig(
        account_type="TAXABLE",
        short_term_rate=Decimal("0.37"),
        long_term_rate=Decimal("0.15"),
        wash_sale_enabled=True,
    )

    testbed = StrategyTestBed(
        strategies, WINDOWS, starting_balance=Decimal("10000"), tax_config=tax_config,
        benchmark_name=BENCHMARK_STRATEGY_NAME, max_workers=MAX_WORKERS,
    )
    result = testbed.run()

    print("\n=== Per-run outcomes ===")
    for o in result.outcomes:
        if o.beta is not None:
            sig = "*" if o.alpha_p_value is not None and o.alpha_p_value < 0.05 else " "
            bench = (
                f"  beta {o.beta:5.2f}  alpha {o.alpha_pct:+6.2f}%{sig} (p={o.alpha_p_value:.3f})  "
                f"track.err {o.tracking_error_pct:5.2f}%"
            )
        else:
            bench = "  (benchmark)" if o.strategy == BENCHMARK_STRATEGY_NAME else ""
        print(
            f"{o.strategy:32s} {o.window_label:16s} post-tax CAGR {o.post_tax_cagr_pct:+7.2f}%  "
            f"max DD {o.max_drawdown_pct:6.2f}% ({o.max_drawdown_duration_days:5.0f}d)  "
            f"Sharpe {o.sharpe_ratio:5.2f}  Sortino {o.sortino_ratio:5.2f}  "
            f"turnover {o.turnover_rate:4.2f}x  trades {o.total_trades:3d}{bench}"
        )
    print("(* = alpha statistically significant at p < 0.05, i.e. distinguishable from a coin flip)")

    print("\n=== Composite ranking (efficacy 60% / risk 40%, weighted across horizons) ===")
    print(result.ranking.to_string(index=False))
    print(f"\nBenchmark for beta/alpha/tracking-error: {BENCHMARK_STRATEGY_NAME}")

    print("\n=== HOLISTIC RANKING: composite score shrunk toward the benchmark by (1 - significance) ===")
    print(
        "(one number per strategy -- an impressive composite_score backed by a weak/insignificant\n"
        " win-rate record collapses toward the benchmark's own score instead of standing at face value)"
    )
    holistic = confidence_adjusted_ranking(
        result.ranking, result.outcomes, WINDOWS, benchmark_name=BENCHMARK_STRATEGY_NAME
    )
    print(
        holistic[
            ["rank", "strategy", "composite_score", "confidence", "practicality_penalty", "holistic_score"]
        ].to_string(index=False)
    )

    print("\n=== Robustness: is the record vs. benchmark distinguishable from a coin flip? ===")
    print("(uses only the maximal set of non-overlapping/independent windows -- see testbed/robustness.py)")
    for strategy in strategies:
        if strategy.name == BENCHMARK_STRATEGY_NAME:
            continue
        report = summarize_robustness(
            result.outcomes, WINDOWS, strategy=strategy.name, benchmark_name=BENCHMARK_STRATEGY_NAME
        )
        print(
            f"\n{strategy.name}: over {len(report.independent_windows)} independent windows "
            f"{report.independent_windows}"
        )
        print(
            f"  raw-return lens:   {report.wins_vs_benchmark}W-{report.losses_vs_benchmark}L"
            f"-{report.ties_vs_benchmark}T (sign-only p={report.win_rate_p_value:.3f})"
            f"  continuous p = {report.cagr_effect_p_value:.3f}"
            f"{'  (not distinguishable from noise)' if report.cagr_effect_p_value >= 0.05 else '  (statistically distinguishable)'}"
        )
        print(
            f"  alpha (beta-adj.) lens: {report.alpha_wins_vs_benchmark}W-{report.alpha_losses_vs_benchmark}L"
            f" (sign-only p={report.alpha_win_rate_p_value:.3f})"
            f"  continuous p = {report.alpha_effect_p_value:.3f}"
            f"{'  (not distinguishable from noise)' if report.alpha_effect_p_value >= 0.05 else '  (statistically distinguishable)'}"
        )
        print(f"  windows with statistically significant alpha (p<0.05): {report.significant_alpha_windows or 'none'}")

    print("\n=== Cross-sectional pick test: does the ranking methodology itself have skill? ===")
    print(
        "(tests every individual sector-year pick against its own peer candidates' forward return --\n"
        " ~75 independent-ish trials instead of ~3, decoupled from portfolio-level market-regime luck)"
    )
    pick_tester = CrossSectionalPickTester(
        universe_repo, fundamentals_repo, price_repo, ranking_strategy, max_workers=MAX_WORKERS
    )
    cross_sectional = pick_tester.run(universe_repo.sectors(), CROSS_SECTIONAL_REBALANCE_DATES)
    print(
        f"{cross_sectional.wins}W-{cross_sectional.losses}L-{cross_sectional.ties}T over "
        f"{len(cross_sectional.trials)} sector-year picks"
    )
    print(f"  mean excess return per pick vs. peer median: {cross_sectional.mean_excess_return_pct:+.2f}pp")
    print(
        f"  win-rate vs. 50/50 coin flip: p = {cross_sectional.win_rate_p_value:.3f}"
        f"{'  (not distinguishable from a coin flip)' if cross_sectional.win_rate_p_value >= 0.05 else '  (statistically distinguishable)'}"
    )

    print("\n=== Comparison charts ===")
    for path in result.chart_paths:
        print(path)


if __name__ == "__main__":
    main()
