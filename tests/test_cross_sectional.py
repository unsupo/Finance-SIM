from __future__ import annotations

import pandas as pd
import pytest

from finance_rsi.data.repositories import PriceRepository
from finance_rsi.selection.cross_sectional import CrossSectionalPickTester
from finance_rsi.selection.ranking import ValueQualityRankingStrategy
from tests.fakes import FakeFundamentalsRepository, FakeUniverseRepository, make_fundamentals


class FixedPathPriceRepository(PriceRepository):
    """Deterministic per-ticker price path keyed by date -- lets tests
    construct an exact, known "picked ticker beats/loses its peers"
    scenario instead of relying on a random walk. Tracks get_ohlcv calls
    so tests can verify the prefetch path actually ran."""

    def __init__(self, prices_by_ticker_and_date: dict[str, dict[str, float]]) -> None:
        self._prices = prices_by_ticker_and_date
        self.ohlcv_call_count = 0

    def get_ohlcv(self, ticker: str) -> pd.DataFrame:
        self.ohlcv_call_count += 1
        return pd.DataFrame({"timestamp": [], "open": [], "high": [], "low": [], "close": [], "volume": []})

    def get_price_on_or_before(self, ticker: str, as_of: str) -> float | None:
        by_date = self._prices.get(ticker, {})
        eligible = [d for d in by_date if d <= as_of]
        if not eligible:
            return None
        return by_date[max(eligible)]


def test_cross_sectional_tester_counts_a_win_when_pick_beats_peer_median():
    universe = FakeUniverseRepository({"Tech": ["WINNER", "LOSER1", "LOSER2"]})
    fundamentals = FakeFundamentalsRepository(
        {
            "WINNER": make_fundamentals("WINNER", eps=10.0),  # best value+quality -> ranked #1
            "LOSER1": make_fundamentals("LOSER1", eps=1.0),
            "LOSER2": make_fundamentals("LOSER2", eps=0.5),
        }
    )
    prices = FixedPathPriceRepository(
        {
            "WINNER": {"2020-01-01": 100.0, "2021-01-01": 150.0},  # +50%
            "LOSER1": {"2020-01-01": 100.0, "2021-01-01": 105.0},  # +5%
            "LOSER2": {"2020-01-01": 100.0, "2021-01-01": 95.0},  # -5%
        }
    )
    tester = CrossSectionalPickTester(universe, fundamentals, prices, ValueQualityRankingStrategy())

    result = tester.run(["Tech"], ["2020-01-01", "2021-01-01"])

    assert result.wins == 1
    assert result.losses == 0
    assert len(result.trials) == 1
    assert result.trials[0].picked_ticker == "WINNER"
    assert result.mean_excess_return_pct == pytest.approx(50.0 - 0.0)  # peer median (LOSER1, LOSER2) = 0%


def test_cross_sectional_tester_counts_a_loss_when_pick_trails_peer_median():
    universe = FakeUniverseRepository({"Tech": ["PICK", "PEER1", "PEER2"]})
    fundamentals = FakeFundamentalsRepository(
        {
            "PICK": make_fundamentals("PICK", eps=10.0),
            "PEER1": make_fundamentals("PEER1", eps=1.0),
            "PEER2": make_fundamentals("PEER2", eps=0.5),
        }
    )
    prices = FixedPathPriceRepository(
        {
            "PICK": {"2020-01-01": 100.0, "2021-01-01": 101.0},  # +1%
            "PEER1": {"2020-01-01": 100.0, "2021-01-01": 150.0},  # +50%
            "PEER2": {"2020-01-01": 100.0, "2021-01-01": 140.0},  # +40%
        }
    )
    tester = CrossSectionalPickTester(universe, fundamentals, prices, ValueQualityRankingStrategy())

    result = tester.run(["Tech"], ["2020-01-01", "2021-01-01"])

    assert result.wins == 0
    assert result.losses == 1


def test_cross_sectional_tester_runs_one_trial_per_sector_per_consecutive_date_pair():
    universe = FakeUniverseRepository({"Tech": ["A", "B"], "Health": ["C", "D"]})
    fundamentals = FakeFundamentalsRepository(
        {t: make_fundamentals(t, eps=float(i + 1)) for i, t in enumerate(["A", "B", "C", "D"])}
    )
    prices = FixedPathPriceRepository(
        {
            t: {"2020-01-01": 100.0, "2021-01-01": 110.0, "2022-01-01": 120.0}
            for t in ["A", "B", "C", "D"]
        }
    )
    tester = CrossSectionalPickTester(universe, fundamentals, prices, ValueQualityRankingStrategy())

    result = tester.run(["Tech", "Health"], ["2020-01-01", "2021-01-01", "2022-01-01"])

    # 2 sectors x 2 consecutive-date pairs = 4 trials.
    assert len(result.trials) == 4


def test_cross_sectional_tester_skips_sectors_with_fewer_than_two_usable_candidates():
    universe = FakeUniverseRepository({"Tiny": ["ONLYONE"]})
    fundamentals = FakeFundamentalsRepository({"ONLYONE": make_fundamentals("ONLYONE", eps=10.0)})
    prices = FixedPathPriceRepository({"ONLYONE": {"2020-01-01": 100.0, "2021-01-01": 110.0}})
    tester = CrossSectionalPickTester(universe, fundamentals, prices, ValueQualityRankingStrategy())

    result = tester.run(["Tiny"], ["2020-01-01", "2021-01-01"])

    assert result.trials == []
    assert result.win_rate_p_value == 1.0


def test_cross_sectional_tester_prefetches_via_get_ohlcv_when_parallel():
    universe = FakeUniverseRepository({"Tech": ["A", "B", "C"]})
    fundamentals = FakeFundamentalsRepository(
        {t: make_fundamentals(t, eps=float(i + 1)) for i, t in enumerate(["A", "B", "C"])}
    )
    prices = FixedPathPriceRepository(
        {t: {"2020-01-01": 100.0, "2021-01-01": 110.0} for t in ["A", "B", "C"]}
    )
    tester = CrossSectionalPickTester(
        universe, fundamentals, prices, ValueQualityRankingStrategy(), max_workers=2
    )

    tester.run(["Tech"], ["2020-01-01", "2021-01-01"])

    # One get_ohlcv call per unique candidate ticker during the prefetch pass.
    assert prices.ohlcv_call_count == 3


def test_cross_sectional_tester_does_not_prefetch_when_sequential():
    universe = FakeUniverseRepository({"Tech": ["A", "B"]})
    fundamentals = FakeFundamentalsRepository(
        {t: make_fundamentals(t, eps=float(i + 1)) for i, t in enumerate(["A", "B"])}
    )
    prices = FixedPathPriceRepository({t: {"2020-01-01": 100.0, "2021-01-01": 110.0} for t in ["A", "B"]})
    tester = CrossSectionalPickTester(universe, fundamentals, prices, ValueQualityRankingStrategy())  # default max_workers=1

    tester.run(["Tech"], ["2020-01-01", "2021-01-01"])

    assert prices.ohlcv_call_count == 0  # only get_price_on_or_before is used sequentially
