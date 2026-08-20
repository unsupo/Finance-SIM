from __future__ import annotations

import pandas as pd

from finance_rsi.data.repositories import (
    FundamentalsRepository,
    PointInTimeFundamentals,
    PriceRepository,
    UniverseRepository,
)
from finance_rsi.selection.ranking import ValueQualityRankingStrategy
from finance_rsi.selection.selector import TopPickSelector


class FakeUniverseRepository(UniverseRepository):
    """In-memory universe: proves TopPickSelector works against the
    interface alone, with no SEC/Yahoo network dependency."""

    def __init__(self, membership: dict[str, list[str]]) -> None:
        self._membership = membership

    def get_candidates(self, sector: str, as_of: str, top_n: int) -> list[str]:
        return self._membership.get(sector, [])[:top_n]

    def sectors(self) -> list[str]:
        return list(self._membership)


class FakeFundamentalsRepository(FundamentalsRepository):
    def __init__(self, data: dict[str, PointInTimeFundamentals]) -> None:
        self._data = data

    def get(self, ticker: str, as_of: str) -> PointInTimeFundamentals | None:
        return self._data.get(ticker)


class FakePriceRepository(PriceRepository):
    def __init__(self, prices: dict[str, float]) -> None:
        self._prices = prices

    def get_ohlcv(self, ticker: str) -> pd.DataFrame:
        raise NotImplementedError("selector only needs point-in-time price lookups")

    def get_price_on_or_before(self, ticker: str, as_of: str) -> float | None:
        return self._prices.get(ticker)


def _f(ticker: str, eps: float, net_income: float, equity: float) -> PointInTimeFundamentals:
    return PointInTimeFundamentals(
        ticker=ticker, as_of="2020-01-01", eps_diluted=eps, net_income=net_income, stockholders_equity=equity
    )


def _build_selector():
    universe = FakeUniverseRepository(
        {
            "Tech": ["GOODCO", "MEDIOCRECO"],
            "Utilities": ["UTILCO"],
        }
    )
    fundamentals = FakeFundamentalsRepository(
        {
            "GOODCO": _f("GOODCO", eps=10.0, net_income=1000, equity=2000),
            "MEDIOCRECO": _f("MEDIOCRECO", eps=1.0, net_income=100, equity=2000),
            "UTILCO": _f("UTILCO", eps=3.0, net_income=300, equity=1000),
        }
    )
    prices = FakePriceRepository({"GOODCO": 50.0, "MEDIOCRECO": 50.0, "UTILCO": 30.0})
    return TopPickSelector(universe, fundamentals, prices, ValueQualityRankingStrategy())


def test_pick_selects_best_ranked_ticker_in_sector():
    selector = _build_selector()
    pick = selector.pick("Tech", "2020-01-01")
    assert pick.ticker == "GOODCO"
    assert pick.sector == "Tech"


def test_pick_all_sectors_covers_every_sector():
    selector = _build_selector()
    picks = selector.pick_all_sectors("2020-01-01")
    assert set(picks) == {"Tech", "Utilities"}
    assert picks["Utilities"].ticker == "UTILCO"


def test_pick_returns_none_when_no_usable_candidate():
    universe = FakeUniverseRepository({"Empty": ["NODATA"]})
    fundamentals = FakeFundamentalsRepository({})  # NODATA has no fundamentals on file
    prices = FakePriceRepository({})
    selector = TopPickSelector(universe, fundamentals, prices, ValueQualityRankingStrategy())

    pick = selector.pick("Empty", "2020-01-01")
    assert pick.ticker is None
