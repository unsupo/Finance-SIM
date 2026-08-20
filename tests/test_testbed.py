from __future__ import annotations

from decimal import Decimal

import pandas as pd
import pytest

from finance_rsi.controller.memory import VersionStore
from finance_rsi.selection.ranking import ValueQualityRankingStrategy
from finance_rsi.testbed.adapters import (
    BuyAndHoldAdapter,
    MomentumTimingAdapter,
    NaiveMeanReversionAdapter,
    SectorRotationAdapter,
)
from finance_rsi.testbed.matrix import StrategyTestBed
from finance_rsi.testbed.scoring import RankingWeights, RunOutcome, rank_strategies
from finance_rsi.testbed.window import TimeWindow
from tests.fakes import FakeFundamentalsRepository, FakePriceRepository, FakeUniverseRepository, make_fundamentals

_WINDOW = TimeWindow(label="test window", start="2019-01-01", end="2020-06-01")


def test_buy_and_hold_adapter_runs_over_window():
    adapter = BuyAndHoldAdapter("AAA", FakePriceRepository({"AAA": 1}))
    result = adapter.run(_WINDOW, Decimal("10000"))
    assert len(result.equity_curve) > 100
    assert result.equity_curve.index.min() >= pd.Timestamp(_WINDOW.start, tz="UTC")


def test_naive_mean_reversion_adapter_runs_over_window():
    adapter = NaiveMeanReversionAdapter("AAA", FakePriceRepository({"AAA": 2}))
    result = adapter.run(_WINDOW, Decimal("10000"))
    assert len(result.equity_curve) > 100


def test_momentum_adapter_runs_over_window():
    adapter = MomentumTimingAdapter("AAA", FakePriceRepository({"AAA": 3}))
    result = adapter.run(_WINDOW, Decimal("10000"))
    assert len(result.equity_curve) > 100


def test_sector_rotation_adapter_combines_sleeves_across_sectors():
    universe = FakeUniverseRepository({"Tech": ["GOODCO"], "Utilities": ["UTILCO"]})
    fundamentals = FakeFundamentalsRepository(
        {"GOODCO": make_fundamentals("GOODCO", eps=10.0), "UTILCO": make_fundamentals("UTILCO", eps=3.0)}
    )
    prices = FakePriceRepository({"GOODCO": 4, "UTILCO": 5})
    adapter = SectorRotationAdapter(universe, fundamentals, prices, ValueQualityRankingStrategy())

    result = adapter.run(_WINDOW, Decimal("10000"))
    assert len(result.equity_curve) > 100
    assert result.positions_report.index.is_unique


def test_strategy_testbed_computes_benchmark_relative_metrics_when_configured(tmp_path):
    price_repo = FakePriceRepository({"BENCH": 10, "OTHER": 11})
    benchmark = BuyAndHoldAdapter("BENCH", price_repo)
    other = BuyAndHoldAdapter("OTHER", price_repo)
    store = VersionStore(root=tmp_path / "runs", use_git=False)

    testbed = StrategyTestBed(
        [benchmark, other], [_WINDOW], version_store=store, benchmark_name=benchmark.name
    )
    result = testbed.run()

    by_strategy = {o.strategy: o for o in result.outcomes}
    assert by_strategy[benchmark.name].beta is None  # the benchmark is never scored against itself
    assert by_strategy[other.name].beta is not None
    assert by_strategy[other.name].tracking_error_pct is not None
    assert result.results[(benchmark.name, _WINDOW.label)] is not None


def test_strategy_testbed_skips_benchmark_metrics_when_not_configured(tmp_path):
    price_repo = FakePriceRepository({"BENCH": 12, "OTHER": 13})
    store = VersionStore(root=tmp_path / "runs", use_git=False)

    testbed = StrategyTestBed(
        [BuyAndHoldAdapter("BENCH", price_repo), BuyAndHoldAdapter("OTHER", price_repo)],
        [_WINDOW], version_store=store,
    )
    result = testbed.run()

    assert all(o.beta is None for o in result.outcomes)


def test_strategy_testbed_max_workers_matches_sequential_results(tmp_path):
    # Same strategies/windows run both sequentially and via a process pool
    # -- results must be numerically identical either way, proving
    # parallel execution doesn't silently change what gets computed.
    price_repo = FakePriceRepository({"AAA": 21, "BBB": 22})
    windows = [
        TimeWindow(label="w1", start="2019-01-01", end="2019-08-01"),
        TimeWindow(label="w2", start="2019-08-01", end="2020-06-01"),
    ]

    def _build_strategies():
        return [BuyAndHoldAdapter("AAA", price_repo), BuyAndHoldAdapter("BBB", price_repo)]

    sequential = StrategyTestBed(
        _build_strategies(), windows, version_store=VersionStore(root=tmp_path / "seq", use_git=False),
    ).run()
    parallel = StrategyTestBed(
        _build_strategies(), windows, version_store=VersionStore(root=tmp_path / "par", use_git=False),
        max_workers=2,
    ).run()

    seq_by_key = {(o.strategy, o.window_label): o.post_tax_cagr_pct for o in sequential.outcomes}
    par_by_key = {(o.strategy, o.window_label): o.post_tax_cagr_pct for o in parallel.outcomes}
    assert seq_by_key.keys() == par_by_key.keys()
    for key in seq_by_key:
        assert seq_by_key[key] == pytest.approx(par_by_key[key])

    assert len(parallel.results) == 4  # 2 strategies x 2 windows


def _outcome(strategy: str, window_label: str, horizon: str, cagr: float, dd: float) -> RunOutcome:
    return RunOutcome(
        strategy=strategy, window_label=window_label, horizon=horizon,
        post_tax_cagr_pct=cagr, max_drawdown_pct=dd, sharpe_ratio=1.0, post_tax_return_pct=cagr,
    )


def test_rank_strategies_prefers_higher_return_lower_drawdown():
    outcomes = [
        _outcome("Good", "w1", "long", cagr=20.0, dd=5.0),
        _outcome("Bad", "w1", "long", cagr=2.0, dd=40.0),
    ]
    ranking = rank_strategies(outcomes)
    assert ranking.iloc[0]["strategy"] == "Good"
    assert ranking.iloc[0]["rank"] == 1
    assert ranking.iloc[0]["composite_score"] > ranking.iloc[1]["composite_score"]


def test_rank_strategies_averages_across_windows_within_a_horizon():
    outcomes = [
        _outcome("A", "w1", "short", cagr=10.0, dd=10.0),
        _outcome("B", "w1", "short", cagr=5.0, dd=10.0),
        _outcome("A", "w2", "short", cagr=5.0, dd=10.0),
        _outcome("B", "w2", "short", cagr=10.0, dd=10.0),
    ]
    ranking = rank_strategies(outcomes)
    # A wins w1, B wins w2 -- averaged, they must tie exactly.
    a_score = ranking.set_index("strategy").loc["A", "composite_score"]
    b_score = ranking.set_index("strategy").loc["B", "composite_score"]
    assert a_score == pytest.approx(b_score)


def test_rank_strategies_blends_arbitrary_horizons_by_weight():
    outcomes = [
        _outcome("LongTermWinner", "w_long", "10y", cagr=20.0, dd=5.0),
        _outcome("LongTermWinner", "w_short", "1y", cagr=1.0, dd=40.0),
        _outcome("ShortTermWinner", "w_long", "10y", cagr=1.0, dd=40.0),
        _outcome("ShortTermWinner", "w_short", "1y", cagr=20.0, dd=5.0),
    ]
    long_favoring = rank_strategies(outcomes, RankingWeights(horizon_weights={"10y": 0.9, "1y": 0.1}))
    assert long_favoring.iloc[0]["strategy"] == "LongTermWinner"

    short_favoring = rank_strategies(outcomes, RankingWeights(horizon_weights={"10y": 0.1, "1y": 0.9}))
    assert short_favoring.iloc[0]["strategy"] == "ShortTermWinner"


def test_rank_strategies_reveals_a_strategy_optimal_only_at_one_horizon():
    # OnlyGoodShortTerm should win the 1y column but lose overall once 10y
    # and 15y (where it's mediocre) are weighted in -- this is the exact
    # failure mode a coarse short/long binary would hide.
    outcomes = [
        _outcome("OnlyGoodShortTerm", "w1", "1y", cagr=30.0, dd=5.0),
        _outcome("OnlyGoodShortTerm", "w2", "10y", cagr=5.0, dd=30.0),
        _outcome("OnlyGoodShortTerm", "w3", "15y", cagr=5.0, dd=30.0),
        _outcome("ConsistentAllHorizons", "w1", "1y", cagr=10.0, dd=15.0),
        _outcome("ConsistentAllHorizons", "w2", "10y", cagr=15.0, dd=10.0),
        _outcome("ConsistentAllHorizons", "w3", "15y", cagr=15.0, dd=10.0),
    ]
    ranking = rank_strategies(outcomes, RankingWeights(horizon_weights={"1y": 0.1, "10y": 0.45, "15y": 0.45}))
    assert ranking.set_index("strategy").loc["OnlyGoodShortTerm", "1y_score"] == 1.0
    assert ranking.iloc[0]["strategy"] == "ConsistentAllHorizons"


def test_rank_strategies_falls_back_to_equal_weight_for_unconfigured_horizons():
    outcomes = [
        _outcome("A", "w1", "3y", cagr=10.0, dd=10.0),
        _outcome("B", "w1", "3y", cagr=5.0, dd=10.0),
    ]
    # "3y" has no entry in the default horizon_weights -- must not silently
    # score everything 0.0, it should fall back to using it directly.
    ranking = rank_strategies(outcomes)
    assert ranking.iloc[0]["strategy"] == "A"
    assert ranking.iloc[0]["composite_score"] > 0.0


def test_ranking_weights_reject_weights_that_do_not_sum_to_one():
    with pytest.raises(ValueError):
        RankingWeights(horizon_weights={"1y": 0.5, "10y": 0.6})
