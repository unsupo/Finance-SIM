"""Strategy pattern: every backtestable strategy in this project (single-
ticker or multi-sleeve) exposes the same ``run(window, starting_balance) ->
BacktestRunResult`` contract, so the testbed can drive an arbitrary set of
strategies over an arbitrary set of windows without knowing anything about
how each one actually trades.

This is the direct fix for repeatedly hand-rolling a new one-off analysis
script every time a strategy needed to be tested against a different
decade: each concrete adapter here wraps an already-built, already-tested
strategy/runner (BuyAndHoldStrategy, NaiveBuyLowSellHighStrategy,
MomentumTimingStrategy, RotationRunner + combine_sleeves) and adapts it to
be generic over ``TimeWindow`` instead of hard-coded dates.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from decimal import Decimal

import pandas as pd
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType
from nautilus_trader.trading.strategy import Strategy

from finance_rsi.agents.compiler import compile_strategy_classes, instantiate_strategy
from finance_rsi.data.repositories import FundamentalsRepository, PriceRepository, UniverseRepository
from finance_rsi.engine.buy_and_hold_strategy import BuyAndHoldConfig, BuyAndHoldStrategy
from finance_rsi.engine.config import CommissionMode, EngineConfig, FeeConfig, SlippageConfig, VenueConfig
from finance_rsi.engine.data import bar_type_1day, make_equity_instrument, ohlcv_to_bars
from finance_rsi.engine.momentum_timing_strategy import MomentumTimingConfig, MomentumTimingStrategy
from finance_rsi.engine.naive_buy_low_sell_high_strategy import (
    NaiveBuyLowSellHighConfig,
    NaiveBuyLowSellHighStrategy,
)
from finance_rsi.engine.portfolio import combine_sleeves
from finance_rsi.engine.rotation import RotationLeg, RotationRunner
from finance_rsi.engine.runner import BacktestRunner, BacktestRunResult
from finance_rsi.selection.ranking import RankingStrategy
from finance_rsi.selection.selector import TopPickSelector
from finance_rsi.testbed.window import TimeWindow

_DEFAULT_FEES = FeeConfig(
    maker_fee_bps=Decimal("0"),
    taker_fee_bps=Decimal("0"),
    commission_mode=CommissionMode.FIXED,
    fixed_commission_per_fill=Decimal("0"),
    spread_bps=Decimal("2"),
)
"""Same cost assumptions used throughout this project's real-market-data
comparisons (a discount/zero-commission retail broker, spread-only cost) --
kept in one place so every testbed run is on equal footing."""


def _engine_config(starting_balance: Decimal) -> EngineConfig:
    return EngineConfig(
        fees=_DEFAULT_FEES,
        slippage=SlippageConfig(prob_slippage=Decimal("0.05"), random_seed=7),
        venue=VenueConfig(account_type="CASH", starting_balance=starting_balance, currency="USD"),
    )


def _clip_to_window(df: pd.DataFrame, window: TimeWindow) -> pd.DataFrame:
    start, end = pd.Timestamp(window.start, tz="UTC"), pd.Timestamp(window.end, tz="UTC")
    return df[(df["timestamp"] >= start) & (df["timestamp"] <= end)].reset_index(drop=True)


class StrategyAdapter(ABC):
    """Uniform contract every strategy in the testbed satisfies."""

    name: str

    @abstractmethod
    def run(self, window: TimeWindow, starting_balance: Decimal) -> BacktestRunResult: ...


class _SingleTickerAdapter(StrategyAdapter):
    """Shared plumbing (clip OHLCV to window, build instrument/bars, run)
    for the three single-instrument strategies below -- only the
    Strategy/Config construction differs between them, via
    ``_build_strategy``."""

    def __init__(self, ticker: str, price_repo: PriceRepository) -> None:
        self._ticker = ticker
        self._price_repo = price_repo

    def _build_strategy(self, instrument_id: InstrumentId, bar_type: BarType) -> Strategy:
        raise NotImplementedError

    def run(self, window: TimeWindow, starting_balance: Decimal) -> BacktestRunResult:
        df = _clip_to_window(self._price_repo.get_ohlcv(self._ticker), window)
        if len(df) < 2:
            raise ValueError(f"Not enough {self._ticker} bars in window {window.label}")

        instrument = make_equity_instrument(self._ticker, "SIM")
        bar_type = bar_type_1day(instrument.id)
        bars = ohlcv_to_bars(
            df, bar_type, price_precision=instrument.price_precision, size_precision=instrument.size_precision
        )
        strategy = self._build_strategy(instrument.id, bar_type)
        return BacktestRunner(_engine_config(starting_balance)).run(
            instrument=instrument, bar_type=bar_type, bars=bars, strategy=strategy
        )


class BuyAndHoldAdapter(_SingleTickerAdapter):
    def __init__(self, ticker: str, price_repo: PriceRepository, *, asset_label: str | None = None) -> None:
        super().__init__(ticker, price_repo)
        self.name = f"Buy&Hold {asset_label or ticker}"
        """``asset_label`` exists because "Buy&Hold VTI" alone doesn't say
        *what* VTI is -- a diversified index fund, not a single-stock bet
        -- which matters for reading the ranking table correctly (e.g.
        "Buy&Hold Index Fund (VTI)" vs a hypothetical "Buy&Hold Stock
        (NVDA)"). Defaults to the bare ticker so existing callers/tests
        that don't care about the distinction are unaffected."""

    def _build_strategy(self, instrument_id: InstrumentId, bar_type: BarType) -> Strategy:
        return BuyAndHoldStrategy(config=BuyAndHoldConfig(instrument_id=instrument_id, bar_type=bar_type))


class NaiveMeanReversionAdapter(_SingleTickerAdapter):
    """The "improved" RSI mean-reversion configuration validated earlier in
    this project (trend filter + partial trim + long-term-hold preference),
    not the literal textbook baseline -- that baseline already lost to
    buy-and-hold badly enough that including it here would just be
    re-confirming a settled result instead of adding ranking information.
    """

    def __init__(self, ticker: str, price_repo: PriceRepository, *, trade_size: Decimal = Decimal("10")) -> None:
        super().__init__(ticker, price_repo)
        self.name = f"Mean-Reversion (improved) {ticker}"
        self._trade_size = trade_size

    def _build_strategy(self, instrument_id: InstrumentId, bar_type: BarType) -> Strategy:
        return NaiveBuyLowSellHighStrategy(
            config=NaiveBuyLowSellHighConfig(
                instrument_id=instrument_id,
                bar_type=bar_type,
                trade_size=self._trade_size,
                trend_filter_period=200,
                trim_fraction=Decimal("0.5"),
                require_long_term_hold=True,
            )
        )


class MomentumTimingAdapter(_SingleTickerAdapter):
    def __init__(self, ticker: str, price_repo: PriceRepository) -> None:
        super().__init__(ticker, price_repo)
        self.name = f"Momentum (10mo SMA) {ticker}"

    def _build_strategy(self, instrument_id: InstrumentId, bar_type: BarType) -> Strategy:
        return MomentumTimingStrategy(config=MomentumTimingConfig(instrument_id=instrument_id, bar_type=bar_type))


class SectorRotationAdapter(StrategyAdapter):
    """The 5-sector diversified value+quality rotation strategy, generic
    over any window: rebalance dates are derived from the window itself
    (annually, window.start to window.end) rather than hard-coded, so this
    adapter is what actually lets the same pipeline run against a
    genuinely different decade without a bespoke script.
    """

    def __init__(
        self,
        universe_repo: UniverseRepository,
        fundamentals_repo: FundamentalsRepository,
        price_repo: PriceRepository,
        ranking_strategy: RankingStrategy,
    ) -> None:
        self.name = "Diversified Sector Rotation"
        self._selector = TopPickSelector(universe_repo, fundamentals_repo, price_repo, ranking_strategy)
        self._price_repo = price_repo

    @staticmethod
    def _annual_rebalance_dates(window: TimeWindow) -> list[pd.Timestamp]:
        # tz-aware: RotationLeg.start/stop feed directly into RotationRunner,
        # which compares them against tz-aware OHLCV timestamps -- a naive
        # Timestamp here raises deep inside pandas the moment it's compared.
        start, end = pd.Timestamp(window.start, tz="UTC"), pd.Timestamp(window.end, tz="UTC")
        dates, current = [], start
        while current < end:
            dates.append(current)
            current += pd.DateOffset(years=1)
        return dates

    def run(self, window: TimeWindow, starting_balance: Decimal) -> BacktestRunResult:
        end = pd.Timestamp(window.end, tz="UTC")
        picks_by_sector: dict[str, list[tuple[pd.Timestamp, str]]] = {}
        for d in self._annual_rebalance_dates(window):
            for sector, pick in self._selector.pick_all_sectors(str(d.date())).items():
                if pick.ticker is not None:
                    picks_by_sector.setdefault(sector, []).append((d, pick.ticker))

        if not picks_by_sector:
            raise ValueError(f"No sector picks resolved for window {window.label}")

        per_sector_capital = starting_balance / len(picks_by_sector)
        sleeve_results = []
        for picks in picks_by_sector.values():
            legs = [
                RotationLeg(ticker=ticker, start=d, stop=(picks[i + 1][0] if i + 1 < len(picks) else end))
                for i, (d, ticker) in enumerate(picks)
            ]
            ohlcv_by_ticker = {leg.ticker: self._price_repo.get_ohlcv(leg.ticker) for leg in legs}
            sleeve_results.append(
                RotationRunner(_engine_config(per_sector_capital)).run(
                    legs, ohlcv_by_ticker, starting_balance=per_sector_capital
                )
            )

        return combine_sleeves(sleeve_results, starting_balance)


class AgentGeneratedStrategyAdapter(_SingleTickerAdapter):
    """Adapter pattern (GoF): adapts the ad-hoc (config_cls, strategy_cls)
    pair produced by the RSI loop's StrategyCompilerAgent -- an LLM's
    compiled proposal, not a class hand-written for this project -- to the
    same StrategyAdapter interface every other strategy here satisfies.

    This is what lets ``RsiLoopController`` benchmark an agent's proposal
    against Buy&Hold/Momentum/Sector Rotation/etc. through the exact same
    StrategyTestBed used everywhere else, instead of a second, loop-
    specific comparison mechanism. Compiling happens via
    ``agents/compiler.py``'s ``compile_strategy_classes``/
    ``instantiate_strategy`` -- the identical pipeline the loop itself uses
    to run a proposal once -- so an agent's strategy behaves the same
    whether it's evaluated by the loop directly or by the testbed.

    Stores the sanitized *source string*, not the already-compiled
    ``(strategy_cls, config_cls)`` pair, and recompiles it lazily inside
    ``_build_strategy``. Classes defined via ``exec()`` (as compiled
    strategies are, see ``utils/sanitize.py``) aren't picklable -- storing
    them would silently break ``StrategyTestBed(..., max_workers>1)``,
    which sends each adapter across a process boundary. A string always
    pickles; recompiling costs a fast AST-parse-and-exec per call, cheap
    relative to the backtest it precedes.
    """

    def __init__(self, name: str, strategy_source: str, ticker: str, price_repo: PriceRepository) -> None:
        super().__init__(ticker, price_repo)
        self.name = name
        self._strategy_source = strategy_source

    def _build_strategy(self, instrument_id: InstrumentId, bar_type: BarType) -> Strategy:
        config_cls, strategy_cls = compile_strategy_classes(self._strategy_source)
        return instantiate_strategy(strategy_cls, config_cls, instrument_id=instrument_id, bar_type=bar_type)
