from __future__ import annotations

import pytest

from finance_rsi.data.repositories import PointInTimeFundamentals
from finance_rsi.selection.ranking import ValueQualityRankingStrategy


def _f(ticker: str, eps: float, net_income: float, equity: float) -> PointInTimeFundamentals:
    return PointInTimeFundamentals(
        ticker=ticker, as_of="2020-01-01", eps_diluted=eps, net_income=net_income, stockholders_equity=equity
    )


def test_higher_earnings_yield_and_roe_ranks_first():
    strategy = ValueQualityRankingStrategy()
    candidates = [
        _f("CHEAP_PROFITABLE", eps=10.0, net_income=1000, equity=2000),  # EY=10/50=0.20, ROE=0.50
        _f("EXPENSIVE_WEAK", eps=1.0, net_income=100, equity=2000),  # EY=1/50=0.02, ROE=0.05
    ]
    prices = {"CHEAP_PROFITABLE": 50.0, "EXPENSIVE_WEAK": 50.0}

    ranking = strategy.rank(candidates, prices)
    assert ranking.iloc[0]["ticker"] == "CHEAP_PROFITABLE"
    assert strategy.best(candidates, prices) == "CHEAP_PROFITABLE"


def test_roe_is_capped_not_excluded():
    # Buyback-distorted tiny equity base: real net income, unreal ROE.
    strategy = ValueQualityRankingStrategy(roe_cap=0.60)
    candidates = [_f("BUYBACK_HEAVY", eps=5.0, net_income=1000, equity=13)]  # ROE ~ 76.9 uncapped
    prices = {"BUYBACK_HEAVY": 100.0}

    ranking = strategy.rank(candidates, prices)
    assert ranking.iloc[0]["roe"] == pytest.approx(0.60)


def test_negative_eps_excluded():
    strategy = ValueQualityRankingStrategy()
    candidates = [_f("LOSS_MAKER", eps=-2.0, net_income=-500, equity=1000)]
    prices = {"LOSS_MAKER": 20.0}
    assert strategy.best(candidates, prices) is None


def test_missing_price_excluded():
    strategy = ValueQualityRankingStrategy()
    candidates = [_f("NO_PRICE", eps=5.0, net_income=500, equity=1000)]
    assert strategy.best(candidates, prices={}) is None


def test_weights_must_sum_to_one():
    with pytest.raises(ValueError):
        ValueQualityRankingStrategy(value_weight=0.5, quality_weight=0.6)


def test_pure_value_strategy_ignores_roe_via_zero_weight():
    strategy = ValueQualityRankingStrategy(value_weight=1.0, quality_weight=0.0)
    candidates = [
        _f("CHEAP_LOW_QUALITY", eps=10.0, net_income=10, equity=1000),  # EY high, ROE tiny
        _f("EXPENSIVE_HIGH_QUALITY", eps=1.0, net_income=900, equity=1000),  # EY low, ROE huge
    ]
    prices = {"CHEAP_LOW_QUALITY": 50.0, "EXPENSIVE_HIGH_QUALITY": 50.0}
    assert strategy.best(candidates, prices) == "CHEAP_LOW_QUALITY"
