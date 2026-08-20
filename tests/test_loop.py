from __future__ import annotations

from decimal import Decimal
from pathlib import Path
import tempfile
import pytest

from finance_rsi.agents.client import MockLLMClient
from finance_rsi.controller import loop as loop_module
from finance_rsi.controller.loop import RsiLoopController
from finance_rsi.controller.memory import VersionStore
from finance_rsi.engine.runner import BacktestRunner
from finance_rsi.engine.data import generate_synthetic_ohlcv, ohlcv_to_bars, bar_type_1day, make_instrument
from finance_rsi.engine.config import EngineConfig, VenueConfig
from finance_rsi.testbed.adapters import BuyAndHoldAdapter
from finance_rsi.testbed.window import TimeWindow
from finance_rsi.utils.metrics import BacktestMetrics
from tests.fakes import FakePriceRepository


class _AlwaysBrokenPriceRepository(FakePriceRepository):
    def get_ohlcv(self, ticker: str):
        raise RuntimeError("simulated real-data fetch failure")


def _fake_metrics(net_return_pct: float) -> BacktestMetrics:
    return BacktestMetrics(
        starting_balance=10_000.0,
        ending_balance=10_000.0 * (1 + net_return_pct / 100.0),
        gross_return_pct=net_return_pct,
        net_return_pct=net_return_pct,
        cagr_pct=net_return_pct,
        sharpe_ratio=0.0,
        max_drawdown_pct=0.0,
        win_rate_pct=0.0,
        total_trades=0,
        avg_profit_per_trade=0.0,
        turnover_rate=0.0,
        total_commissions=0.0,
        total_fee_drag_pct=0.0,
        fee_drag_of_gross_pnl_pct=0.0,
        tax_liability=0.0,
        post_tax_return_pct=net_return_pct,
    )


# Minimal valid strategy code that we can return from the mock compiler
VALID_STRATEGY_CODE = """
from decimal import Decimal
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy, StrategyConfig

class MockConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trade_size: Decimal = Decimal("0.1")

class MockStrategy(Strategy):
    def __init__(self, config: MockConfig) -> None:
        super().__init__(config)
        self.instrument = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        pass

    def on_stop(self) -> None:
        pass
"""

# Compiles fine (valid syntax/class structure), but crashes on the very
# first on_bar() call: min_price is always None for Equity instruments in
# NautilusTrader (see engine/data.py's make_equity_instrument -- fixable
# for min_quantity, but NOT for min_price, which NautilusTrader's Equity
# class hardcodes to None internally regardless of what's passed to it).
# This is exactly the class of bug compile_strategy_classes/
# instantiate_strategy cannot catch, since neither ever calls on_bar().
BROKEN_STRATEGY_CODE = """
from decimal import Decimal
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy, StrategyConfig

class BrokenConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trade_size: Decimal = Decimal("1")

class BrokenStrategy(Strategy):
    def __init__(self, config: BrokenConfig) -> None:
        super().__init__(config)
        self.instrument = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        min_price_decimal = self.instrument.min_price.as_decimal()

    def on_stop(self) -> None:
        pass
"""


class _RecordingLLMClient(MockLLMClient):
    """Same routing behavior as MockLLMClient, but keeps every prompt sent
    (not just the last one) so a test can inspect what a specific agent
    call -- e.g. the technical analyst, several calls before the judge --
    actually received."""

    def __init__(self, responses: dict[str, str]) -> None:
        super().__init__(responses)
        self.prompts: list[str] = []

    def complete(self, prompt: str, system_prompt: str | None = None) -> str:
        self.prompts.append(prompt)
        return super().complete(prompt, system_prompt=system_prompt)


def test_rsi_loop_step():
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Setup Data & Engine Config
        instrument = make_instrument("BTCUSDT", "SIM")
        bar_type = bar_type_1day(instrument.id)
        df = generate_synthetic_ohlcv(
            n_bars=10, freq="1D", drift=0.0, volatility=0.01, start_price=100.0, seed=5
        )
        bars = ohlcv_to_bars(
            df,
            bar_type,
            price_precision=instrument.price_precision,
            size_precision=instrument.size_precision,
        )

        cfg = EngineConfig(
            venue=VenueConfig(starting_balance=Decimal(10000), currency="USDT")
        )
        runner = BacktestRunner(cfg)
        store = VersionStore(root=tmpdir, use_git=False)

        # 2. Configure Mock LLM Client
        # The mock responds with valid code if strategy compiler prompt is received,
        # and simple test responses for others.
        mock_client = MockLLMClient(
            responses={
                "Technical Analyst agent": "Mock analyst proposal: use basic SMA rules.",
                "synthesizer": "Mock combined technical proposal: SMA crossover",
                "Risk Manager agent": "Mock risk rules: size at 0.1 trade size.",
                "Strategy Compiler agent": f"```python\n{VALID_STRATEGY_CODE}\n```",
                "Judge Agent": "Mock Judge feedback: good Sharpe, low drawdown.",
            }
        )

        controller = RsiLoopController(
            version_store=store,
            llm_client=mock_client,
            runner=runner,
            instrument=instrument,
            bar_type=bar_type,
            bars=bars,
            default_strategy_source="print('baseline')",
        )

        # 3. Run a step
        version_id = controller.step(label="Test Loop Iteration 0")
        assert version_id == "v0000"

        # Check version store record exists and is correctly populated
        record = store.load_version(version_id)
        assert record.version_id == "v0000"
        assert record.label == "Test Loop Iteration 0"
        assert "MockStrategy" in store.load_strategy_source(version_id)
        assert record.metrics["starting_balance"] == 10000.0
        assert "Mock Judge" in record.judge_feedback["critique"]

        # Run a second step iterating on the first step
        version_id_1 = controller.step(label="Test Loop Iteration 1")
        assert version_id_1 == "v0001"
        
        record_1 = store.load_version(version_id_1)
        assert record_1.parent_version == "v0000"


def test_rsi_loop_step_with_harness_enabled_compares_against_baselines():
    """When baseline_strategies/testbed_windows/price_repo are wired up,
    step() should benchmark the compiled proposal against them via
    StrategyTestBed instead of the fixed single-instrument backtest, and
    feed the comparison into the Judge's prompt."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Constructor still requires these (backward-compat path), even
        # though harness mode doesn't use them for the actual backtest.
        instrument = make_instrument("BTCUSDT", "SIM")
        bar_type = bar_type_1day(instrument.id)
        df = generate_synthetic_ohlcv(n_bars=10, freq="1D", drift=0.0, volatility=0.01, start_price=100.0, seed=5)
        bars = ohlcv_to_bars(
            df, bar_type, price_precision=instrument.price_precision, size_precision=instrument.size_precision
        )
        cfg = EngineConfig(venue=VenueConfig(starting_balance=Decimal(10000), currency="USDT"))
        runner = BacktestRunner(cfg)
        store = VersionStore(root=tmpdir, use_git=False)

        mock_client = MockLLMClient(
            responses={
                "Technical Analyst agent": "Mock analyst proposal: use basic SMA rules.",
                "synthesizer": "Mock combined technical proposal: SMA crossover",
                "Risk Manager agent": "Mock risk rules: size at 0.1 trade size.",
                "Strategy Compiler agent": f"```python\n{VALID_STRATEGY_CODE}\n```",
                "Judge Agent": "Mock Judge feedback: good Sharpe, low drawdown.",
            }
        )

        price_repo = FakePriceRepository({"AAA": 1})
        window = TimeWindow(label="test window", start="2019-01-01", end="2020-01-01")

        controller = RsiLoopController(
            version_store=store,
            llm_client=mock_client,
            runner=runner,
            instrument=instrument,
            bar_type=bar_type,
            bars=bars,
            default_strategy_source="print('baseline')",
            baseline_strategies=[BuyAndHoldAdapter("AAA", price_repo)],
            testbed_windows=[window],
            price_repo=price_repo,
            ticker="AAA",
        )

        version_id = controller.step(label="Agent iter 0")
        record = store.load_version(version_id)

        assert "MockStrategy" in store.load_strategy_source(version_id)
        assert "Mock Judge" in record.judge_feedback["critique"]

        # The testbed saved its own versions for the baseline and the agent
        # proposal in this window, *plus* loop.py's own canonical version --
        # proves the harness path actually ran, not just the old one.
        assert len(store.list_versions()) == 3

        labels = {v.label for v in store.list_versions()}
        assert any(label.startswith("Buy&Hold AAA [test window]") for label in labels)
        assert any(label.startswith("Agent iter 0 [test window]") for label in labels)


def _build_non_harness_controller(store, mock_client):
    instrument = make_instrument("BTCUSDT", "SIM")
    bar_type = bar_type_1day(instrument.id)
    df = generate_synthetic_ohlcv(n_bars=10, freq="1D", drift=0.0, volatility=0.01, start_price=100.0, seed=5)
    bars = ohlcv_to_bars(
        df, bar_type, price_precision=instrument.price_precision, size_precision=instrument.size_precision
    )
    cfg = EngineConfig(venue=VenueConfig(starting_balance=Decimal(10000), currency="USDT"))
    runner = BacktestRunner(cfg)
    return RsiLoopController(
        version_store=store,
        llm_client=mock_client,
        runner=runner,
        instrument=instrument,
        bar_type=bar_type,
        bars=bars,
        default_strategy_source="print('baseline')",
    )


def test_rsi_loop_step_passes_previous_code_to_analyst_on_next_iteration():
    # Regression test: step() used to load the parent's strategy source
    # into a variable and then never use it anywhere -- the analyst only
    # ever saw the judge's critique text, never the actual prior
    # implementation it was critiquing. This proves the second iteration's
    # analyst prompt now actually contains the first iteration's real code.
    with tempfile.TemporaryDirectory() as tmpdir:
        store = VersionStore(root=tmpdir, use_git=False)
        client = _RecordingLLMClient(
            responses={
                "Technical Analyst agent": "Mock analyst proposal: use basic SMA rules.",
                "synthesizer": "Mock combined technical proposal: SMA crossover",
                "Risk Manager agent": "Mock risk rules: size at 0.1 trade size.",
                "Strategy Compiler agent": f"```python\n{VALID_STRATEGY_CODE}\n```",
                "Judge Agent": "Mock Judge feedback: good Sharpe, low drawdown.",
            }
        )
        controller = _build_non_harness_controller(store, client)

        controller.step(label="Iteration 0")
        client.prompts.clear()  # only care about what iteration 1 sends
        controller.step(label="Iteration 1")

        analyst_prompts = [p for p in client.prompts if "Technical Analyst agent" in p]
        assert len(analyst_prompts) == 3  # one per lens
        assert all("class MockStrategy" in p for p in analyst_prompts)


def test_rsi_loop_step_does_not_leak_testbed_stub_as_previous_code():
    # A parent_version_id can point at a StrategyTestBed-saved version
    # (e.g. any baseline run through this loop's harness mode), whose
    # strategy_source is a placeholder like "testbed adapter: Buy&Hold
    # AAA", not real Python. That must never be shown to the analyst as if
    # it were an actual implementation to iterate on.
    with tempfile.TemporaryDirectory() as tmpdir:
        store = VersionStore(root=tmpdir, use_git=False)
        client = _RecordingLLMClient(
            responses={
                "Technical Analyst agent": "Mock analyst proposal: use basic SMA rules.",
                "synthesizer": "Mock combined technical proposal: SMA crossover",
                "Risk Manager agent": "Mock risk rules: size at 0.1 trade size.",
                "Strategy Compiler agent": f"```python\n{VALID_STRATEGY_CODE}\n```",
                "Judge Agent": "Mock Judge feedback: good Sharpe, low drawdown.",
            }
        )
        price_repo = FakePriceRepository({"AAA": 1})
        window = TimeWindow(label="test window", start="2019-01-01", end="2020-01-01")
        instrument = make_instrument("BTCUSDT", "SIM")
        bar_type = bar_type_1day(instrument.id)
        df = generate_synthetic_ohlcv(n_bars=10, freq="1D", drift=0.0, volatility=0.01, start_price=100.0, seed=5)
        bars = ohlcv_to_bars(
            df, bar_type, price_precision=instrument.price_precision, size_precision=instrument.size_precision
        )
        cfg = EngineConfig(venue=VenueConfig(starting_balance=Decimal(10000), currency="USDT"))
        controller = RsiLoopController(
            version_store=store,
            llm_client=client,
            runner=BacktestRunner(cfg),
            instrument=instrument,
            bar_type=bar_type,
            bars=bars,
            default_strategy_source="print('baseline')",
            baseline_strategies=[BuyAndHoldAdapter("AAA", price_repo)],
            testbed_windows=[window],
            price_repo=price_repo,
            ticker="AAA",
        )
        controller.step(label="Agent iter 0")

        stub_version_id = next(
            v.version_id for v in store.list_versions() if v.label.startswith("Buy&Hold AAA [test window]")
        )
        assert "testbed adapter:" in store.load_strategy_source(stub_version_id)

        client.prompts.clear()
        controller.step(parent_version_id=stub_version_id, label="Agent iter 1")

        analyst_prompts = [p for p in client.prompts if "Technical Analyst agent" in p]
        assert len(analyst_prompts) == 3
        assert all("testbed adapter:" not in p for p in analyst_prompts)
        assert all("N/A -- first iteration" in p for p in analyst_prompts)


def test_best_prior_iteration_version_id_hill_climbs_not_most_recent():
    # Three real iterations saved directly (bypassing the full step()
    # pipeline, which is irrelevant here -- this tests selection logic in
    # isolation): v0 mediocre, v1 worse, v2 best. The MOST RECENT is v1
    # (worse than v0) -- a plain linear walk would build on it. Hill
    # climbing must instead pick v2, the best of all three, wherever it
    # falls in the chain.
    with tempfile.TemporaryDirectory() as tmpdir:
        store = VersionStore(root=tmpdir, use_git=False)
        cfg = EngineConfig(venue=VenueConfig(starting_balance=Decimal(10000), currency="USDT"))

        store.save_version(strategy_source="v0 code", engine_config=cfg, metrics=_fake_metrics(5.0), label="v0")
        store.save_version(strategy_source="v1 code", engine_config=cfg, metrics=_fake_metrics(-3.0), label="v1")
        store.save_version(strategy_source="v2 code", engine_config=cfg, metrics=_fake_metrics(20.0), label="v2")

        controller = RsiLoopController(
            version_store=store,
            llm_client=MockLLMClient(),
            runner=BacktestRunner(cfg),
            instrument=make_instrument("BTCUSDT", "SIM"),
            bar_type=bar_type_1day(make_instrument("BTCUSDT", "SIM").id),
            bars=[],
            default_strategy_source="print('baseline')",
        )

        assert controller._best_prior_iteration_version_id() == "v0002"  # the 20.0% return version


def test_best_prior_iteration_version_id_ignores_testbed_stub_versions():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = VersionStore(root=tmpdir, use_git=False)
        cfg = EngineConfig(venue=VenueConfig(starting_balance=Decimal(10000), currency="USDT"))

        store.save_version(strategy_source="v0 code", engine_config=cfg, metrics=_fake_metrics(5.0), label="v0")
        # A testbed baseline with a much higher return than any real
        # iteration -- must NOT be selected, it has no real source to
        # hand the analyst.
        store.save_version(
            strategy_source="testbed adapter: Buy&Hold VTI",
            engine_config=cfg,
            metrics=_fake_metrics(999.0),
            label="baseline",
        )

        controller = RsiLoopController(
            version_store=store,
            llm_client=MockLLMClient(),
            runner=BacktestRunner(cfg),
            instrument=make_instrument("BTCUSDT", "SIM"),
            bar_type=bar_type_1day(make_instrument("BTCUSDT", "SIM").id),
            bars=[],
            default_strategy_source="print('baseline')",
        )

        assert controller._best_prior_iteration_version_id() == "v0000"


def test_extract_and_persist_strategy_lesson_writes_file_and_next_step_reads_it(tmp_path, monkeypatch):
    lessons_path = tmp_path / "strategy_lessons.md"
    monkeypatch.setattr(loop_module, "_STRATEGY_LESSONS_PATH", str(lessons_path))

    with tempfile.TemporaryDirectory() as tmpdir:
        store = VersionStore(root=tmpdir, use_git=False)
        client = _RecordingLLMClient(
            responses={
                "Technical Analyst agent": "Mock analyst proposal: use basic SMA rules.",
                "synthesizer": "Mock combined technical proposal: SMA crossover",
                "Risk Manager agent": "Mock risk rules: size at 0.1 trade size.",
                "Strategy Compiler agent": f"```python\n{VALID_STRATEGY_CODE}\n```",
                "Judge Agent": "Mock Judge feedback: good Sharpe, low drawdown.",
                # Matched by the strategy-lesson-extraction prompt (contains
                # neither of the above keys), not the capability-request one
                # (that prompt doesn't mention "mentor").
                "quantitative trading strategy mentor": "- Avoid stacking three simultaneous entry filters; they tend to be mutually exclusive.",
            }
        )
        controller = _build_non_harness_controller(store, client)

        controller.step(label="Iteration 0")

        assert lessons_path.exists()
        assert "mutually exclusive" in lessons_path.read_text()

        client.prompts.clear()
        controller.step(label="Iteration 1")
        analyst_prompts = [p for p in client.prompts if "Technical Analyst agent" in p]
        assert all("mutually exclusive" in p for p in analyst_prompts)


def test_extract_and_persist_strategy_lesson_skips_write_when_none(tmp_path, monkeypatch):
    lessons_path = tmp_path / "strategy_lessons.md"
    monkeypatch.setattr(loop_module, "_STRATEGY_LESSONS_PATH", str(lessons_path))

    with tempfile.TemporaryDirectory() as tmpdir:
        store = VersionStore(root=tmpdir, use_git=False)
        # Default MockLLMClient fallback ("Mock LLM response") doesn't
        # start with "-", so nothing should be written.
        client = MockLLMClient(
            responses={
                "Technical Analyst agent": "Mock analyst proposal: use basic SMA rules.",
                "synthesizer": "Mock combined technical proposal: SMA crossover",
                "Risk Manager agent": "Mock risk rules: size at 0.1 trade size.",
                "Strategy Compiler agent": f"```python\n{VALID_STRATEGY_CODE}\n```",
                "Judge Agent": "Mock Judge feedback: good Sharpe, low drawdown.",
            }
        )
        controller = _build_non_harness_controller(store, client)
        controller.step(label="Iteration 0")

        assert not lessons_path.exists()


def test_log_capability_request_writes_when_llm_identifies_a_gap(tmp_path, monkeypatch):
    requests_path = tmp_path / "capability_requests.md"
    monkeypatch.setattr(loop_module, "_CAPABILITY_REQUESTS_PATH", str(requests_path))

    with tempfile.TemporaryDirectory() as tmpdir:
        store = VersionStore(root=tmpdir, use_git=False)
        client = MockLLMClient(
            responses={
                "Technical Analyst agent": "Mock analyst proposal: use basic SMA rules.",
                "synthesizer": "Mock combined technical proposal: SMA crossover",
                "Risk Manager agent": "Mock risk rules: size at 0.1 trade size.",
                "Strategy Compiler agent": f"```python\n{VALID_STRATEGY_CODE}\n```",
                "Judge Agent": "Mock Judge feedback: good Sharpe, low drawdown.",
                "Currently available indicators": "- Volume-weighted average price (VWAP) would help confirm breakout strength.",
            }
        )
        controller = _build_non_harness_controller(store, client)
        controller.step(label="Iteration 0")

        assert requests_path.exists()
        assert "VWAP" in requests_path.read_text()
        # Never auto-applied to the actual indicator list.
        assert "VWAP" not in controller.indicators_info


def test_smoke_test_strategy_catches_a_bug_that_only_breaks_at_runtime():
    from finance_rsi.agents.compiler import compile_strategy_classes

    with tempfile.TemporaryDirectory() as tmpdir:
        store = VersionStore(root=tmpdir, use_git=False)
        controller = _build_non_harness_controller(store, MockLLMClient())
        config_cls, strategy_cls = compile_strategy_classes(BROKEN_STRATEGY_CODE)

        # compile_strategy_classes/instantiate_strategy alone would not
        # have caught this -- it only breaks once on_bar() actually runs.
        with pytest.raises(AttributeError):
            controller._smoke_test_strategy(strategy_cls, config_cls)


def test_smoke_test_strategy_passes_a_working_strategy():
    from finance_rsi.agents.compiler import compile_strategy_classes

    with tempfile.TemporaryDirectory() as tmpdir:
        store = VersionStore(root=tmpdir, use_git=False)
        controller = _build_non_harness_controller(store, MockLLMClient())
        config_cls, strategy_cls = compile_strategy_classes(VALID_STRATEGY_CODE)

        controller._smoke_test_strategy(strategy_cls, config_cls)  # must not raise


def test_step_raises_and_declares_no_version_when_strategy_always_fails_the_smoke_test():
    # The invariant: a version is only ever declared once a proposal
    # compiles AND actually produces a result -- never on a failed
    # attempt, even after retries are exhausted. Every attempt here
    # returns the same broken code, so all max_compile_retries attempts
    # fail the smoke test and step() must raise with zero versions saved.
    with tempfile.TemporaryDirectory() as tmpdir:
        store = VersionStore(root=tmpdir, use_git=False)
        client = MockLLMClient(
            responses={
                "Technical Analyst agent": "Mock analyst proposal.",
                "synthesizer": "Mock combined proposal.",
                "Risk Manager agent": "Mock risk rules.",
                "Strategy Compiler agent": f"```python\n{BROKEN_STRATEGY_CODE}\n```",
                "Judge Agent": "Mock Judge feedback.",
            }
        )
        controller = _build_non_harness_controller(store, client)

        with pytest.raises(AttributeError):
            controller.step(label="Should never be saved")

        assert store.list_versions() == []


def test_step_raises_and_declares_no_version_when_harness_backtest_fails():
    # Same invariant, but for the harness-mode path specifically: if the
    # real backtest fails (even after passing the smoke test -- this
    # forces a runtime failure downstream of it via an intentionally
    # unusable ticker), no version -- not the loop's own canonical one,
    # and none of StrategyTestBed's per-window ones either -- may be saved.
    with tempfile.TemporaryDirectory() as tmpdir:
        store = VersionStore(root=tmpdir, use_git=False)
        client = MockLLMClient(
            responses={
                "Technical Analyst agent": "Mock analyst proposal.",
                "synthesizer": "Mock combined proposal.",
                "Risk Manager agent": "Mock risk rules.",
                "Strategy Compiler agent": f"```python\n{VALID_STRATEGY_CODE}\n```",
                "Judge Agent": "Mock Judge feedback.",
            }
        )

        price_repo = _AlwaysBrokenPriceRepository({"AAA": 1})
        window = TimeWindow(label="test window", start="2019-01-01", end="2020-01-01")
        instrument = make_instrument("BTCUSDT", "SIM")
        bar_type = bar_type_1day(instrument.id)
        df = generate_synthetic_ohlcv(n_bars=10, freq="1D", drift=0.0, volatility=0.01, start_price=100.0, seed=5)
        bars = ohlcv_to_bars(
            df, bar_type, price_precision=instrument.price_precision, size_precision=instrument.size_precision
        )
        cfg = EngineConfig(venue=VenueConfig(starting_balance=Decimal(10000), currency="USDT"))
        controller = RsiLoopController(
            version_store=store,
            llm_client=client,
            runner=BacktestRunner(cfg),
            instrument=instrument,
            bar_type=bar_type,
            bars=bars,
            default_strategy_source="print('baseline')",
            baseline_strategies=[BuyAndHoldAdapter("AAA", price_repo)],
            testbed_windows=[window],
            price_repo=price_repo,
            ticker="AAA",
        )

        with pytest.raises(RuntimeError):
            controller.step(label="Should never be saved")

        assert store.list_versions() == []
