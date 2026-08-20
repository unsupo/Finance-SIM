import sys
from pathlib import Path
from decimal import Decimal
import pandas as pd

# Add src to Python path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finance_rsi.agents.client import MockLLMClient
from finance_rsi.controller.loop import RsiLoopController
from finance_rsi.controller.memory import VersionStore
from finance_rsi.data.repositories import PriceRepository
from finance_rsi.engine.runner import BacktestRunner
from finance_rsi.engine.config import EngineConfig, VenueConfig, FeeConfig, CommissionMode, SlippageConfig
from finance_rsi.engine.data import bar_type_1day, generate_synthetic_ohlcv, ohlcv_to_bars, make_equity_instrument
from finance_rsi.testbed.adapters import BuyAndHoldAdapter, MomentumTimingAdapter
from finance_rsi.testbed.window import TimeWindow


class _SyntheticPriceRepository(PriceRepository):
    """Wraps this script's own synthetic OHLCV so the strategy testbed
    (normally backed by real SEC EDGAR/Yahoo data -- see
    scripts/rank_strategies.py) can benchmark the RSI loop's proposals
    without a network dependency, for this offline demo."""

    def __init__(self, ohlcv_by_ticker: dict[str, pd.DataFrame]) -> None:
        self._ohlcv_by_ticker = ohlcv_by_ticker

    def get_ohlcv(self, ticker: str) -> pd.DataFrame:
        return self._ohlcv_by_ticker[ticker]

VALID_STRATEGY_CODE = """
from decimal import Decimal
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy, StrategyConfig

class CustomConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trade_size: Decimal = Decimal("1")
    fast_period: int = 5
    slow_period: int = 15

class CustomStrategy(Strategy):
    def __init__(self, config: CustomConfig) -> None:
        super().__init__(config)
        self.fast_sma = SimpleMovingAverage(config.fast_period)
        self.slow_sma = SimpleMovingAverage(config.slow_period)
        self.instrument = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        self.register_indicator_for_bars(self.config.bar_type, self.fast_sma)
        self.register_indicator_for_bars(self.config.bar_type, self.slow_sma)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if not (self.fast_sma.initialized and self.slow_sma.initialized):
            return
        if bar.is_single_price():
            return
        qty = self.instrument.make_qty(self.config.trade_size)
        instrument_id = self.config.instrument_id
        if self.fast_sma.value > self.slow_sma.value:
            if self.portfolio.is_net_short(instrument_id):
                self.close_all_positions(instrument_id)
            if self.portfolio.is_flat(instrument_id):
                self.submit_order(self.order_factory.market(instrument_id, OrderSide.BUY, qty))
        elif self.fast_sma.value < self.slow_sma.value:
            if self.portfolio.is_net_long(instrument_id):
                self.close_all_positions(instrument_id)
            if self.portfolio.is_flat(instrument_id):
                self.submit_order(self.order_factory.market(instrument_id, OrderSide.SELL, qty))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id)
"""

def main():
    print("Loading Yahoo Finance VTI data...")
    from finance_rsi.data.yahoo import YahooFinancePriceRepository
    price_repo = YahooFinancePriceRepository(range_="20y")
    df = price_repo.get_ohlcv("VTI")

    instrument = make_equity_instrument("VTI", "SIM")
    bar_type = bar_type_1day(instrument.id)
    bars = ohlcv_to_bars(
        df,
        bar_type,
        price_precision=instrument.price_precision,
        size_precision=instrument.size_precision,
    )

    # 2. Configure running environment
    # Use standard low fees to make strategy testing clean
    cfg = EngineConfig(
        fees=FeeConfig(
            maker_fee_bps=Decimal(1),
            taker_fee_bps=Decimal(2),
            commission_mode=CommissionMode.FIXED,
            fixed_commission_per_fill=Decimal("1.00"),
            spread_bps=Decimal(1),
        ),
        slippage=SlippageConfig(prob_slippage=Decimal("0.05")),
        venue=VenueConfig(
            account_type="MARGIN",
            starting_balance=Decimal(100000),
            currency="USD",
        )
    )
    runner = BacktestRunner(cfg)
    store = VersionStore(root="runs", use_git=True)

    # Configure LLM Client
    import os
    from finance_rsi.agents.client import GeminiLLMClient

    api_key = os.environ.get("GEMINI_API_KEY")
    oauth_token = os.environ.get("GEMINI_OAUTH_TOKEN")
    openai_key = os.environ.get("OPENAI_API_KEY")
    from pathlib import Path
    agy_binary_path = Path("/Users/jonathanarndt/.local/bin/agy")

    cli_alias = os.environ.get("CLAUDE_RSI_CLI_ALIAS")
    if cli_alias:
        from finance_rsi.agents.client import ClaudeCLILLMClient, RetryingLLMClient
        print(f"Using Claude Code CLI LLM client (routing through '{cli_alias}' alias)...")
        llm_client = RetryingLLMClient(ClaudeCLILLMClient(alias=cli_alias))
    elif oauth_token or api_key:
        print("Using real Gemini LLM client (gemini-3.5-flash)...")
        llm_client = GeminiLLMClient()
    elif openai_key:
        from finance_rsi.agents.client import OpenAILLMClient
        print("Using real OpenAI LLM client (gpt-4o-mini)...")
        llm_client = OpenAILLMClient()
    elif agy_binary_path.exists():
        from finance_rsi.agents.client import AgyLLMClient
        print("Using Antigravity CLI LLM client (routing requests through local 'agy' binary)...")
        # We specify "Gemini 3.5 Flash (Low)" model config or use the CLI default
        llm_client = AgyLLMClient()
    else:
        print("No active LLM credentials or agy CLI binary found. Falling back to Mock LLM client...")
        llm_client = MockLLMClient(
            responses={
                "Technical Analyst agent": "Technical Analyst rules: cross fast/slow averages.",
                "synthesizer": "Synthesizer selected: use dynamic moving average crossover rules.",
                "Risk Manager agent": "Risk rules: trade size 1 share.",
                "Strategy Compiler agent": f"```python\n{VALID_STRATEGY_CODE}\n```",
                "Judge Agent": "Judge feedback: strategy is running, monitor commissions.",
            }
        )

    # 3. Wire up the strategy testbed comparison: every proposal this loop
    # compiles gets benchmarked against Buy&Hold and Momentum baselines
    # over this script's synthetic data window, instead of the old
    # hand-rolled single-Buy&Hold comparison + one-off plot at the end of
    # this script (see finance_rsi/testbed/ -- the same harness
    # scripts/rank_strategies.py uses against real market data).
    testbed_windows = [
        TimeWindow(label="2018-2019 (1y)", start="2018-08-01", end="2019-08-01"),
        TimeWindow(label="2025-2026 (1y)", start="2025-08-01", end="2026-08-01"),
        TimeWindow(label="2018-2020 (2y)", start="2018-08-01", end="2020-08-01"),
        TimeWindow(label="2024-2026 (2y)", start="2024-08-01", end="2026-08-01"),
        TimeWindow(label="2011-2016 (5y)", start="2011-08-01", end="2016-08-01"),
        TimeWindow(label="2016-2021 (5y)", start="2016-08-01", end="2021-08-01"),
        TimeWindow(label="2021-2026 (5y)", start="2021-08-01", end="2026-08-01"),
        TimeWindow(label="2011-2021 (10y)", start="2011-08-01", end="2021-08-01"),
        TimeWindow(label="2016-2026 (10y)", start="2016-08-01", end="2026-08-01"),
        TimeWindow(label="2011-2026 (15y)", start="2011-08-01", end="2026-08-01"),
    ]

    # "VTI" here is standing in for a diversified index fund, not a
    # single-stock pick -- the strategy name should say so (see
    # testbed/adapters.py's BuyAndHoldAdapter.asset_label).
    benchmark_name = "Buy&Hold Index Fund (VTI)"
    baseline_strategies = [
        BuyAndHoldAdapter("VTI", price_repo, asset_label="Index Fund (VTI)"),
        MomentumTimingAdapter("VTI", price_repo),
    ]

    # 4. Instantiate Loop Controller
    controller = RsiLoopController(
        version_store=store,
        llm_client=llm_client,
        runner=runner,
        instrument=instrument,
        bar_type=bar_type,
        bars=bars,
        default_strategy_source="print('baseline')",
        baseline_strategies=baseline_strategies,
        testbed_windows=testbed_windows,
        price_repo=price_repo,
        ticker="VTI",
        benchmark_name=benchmark_name,
        # 1 (sequential) unless the LLM backend actually serves concurrent
        # requests in parallel -- see RsiLoopController.compile_samples_per_attempt's
        # docstring; a single-GPU Ollama backend was observed queuing
        # concurrent candidates past ClaudeCLILLMClient's 600s timeout.
        compile_samples_per_attempt=int(os.environ.get("RSI_COMPILE_SAMPLES_PER_ATTEMPT", "1")),
    )

    # Run 5 iterations of the improvement loop -- each one runs through the
    # testbed, versioning and charting itself vs. the baselines
    # automatically (runs/comparisons/*.png), so no separate plotting step
    # is needed here.
    print("Running 5 improvement iterations...")
    last_version = "v0812"
    for i in range(5):
        try:
            last_version = controller.step(parent_version_id=last_version, label=f"RSI Improvement Iteration {i}")
        except Exception as e:
            # A round that never produces a compilable/runnable strategy
            # (exhausts controller.step's own internal compile-retry loop)
            # raises rather than returning -- don't let one bad round end
            # unattended runs. The guide/lessons files controller.step
            # already wrote to on each failed attempt (see
            # _update_guide_with_failure) persist regardless, so the next
            # round's proposals still benefit from what this one learned;
            # only last_version is left unchanged, so the next iteration
            # retries from the same parent.
            print(f"Round {i} failed and was skipped: {e}\n")
            continue
        record = store.load_version(last_version)
        critique = record.judge_feedback.get("critique", "") if record.judge_feedback else ""
        print(f"Round {i} completed -> Version {last_version}\n{critique}\n")

    print("Successfully completed! See runs/comparisons/ for the per-round comparison charts.")

if __name__ == "__main__":
    main()
