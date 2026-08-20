from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import pandas as pd
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy, StrategyConfig

from finance_rsi.agents.client import LLMClient
from finance_rsi.agents.compiler import (
    compile_strategy_classes,
    extract_and_sanitize_strategy_source,
    instantiate_strategy,
)
from finance_rsi.agents.swarm import (
    TechnicalAnalystAgent,
    RiskManagerAgent,
    StrategyCompilerAgent,
    JudgeAgent,
    JudgeSynthesizerAgent,
)
from finance_rsi.controller.memory import VersionStore
from finance_rsi.data.repositories import PriceRepository
from finance_rsi.engine.config import EngineConfig, TaxConfig, VenueConfig
from finance_rsi.engine.data import bar_type_1day, generate_synthetic_ohlcv, make_equity_instrument, ohlcv_to_bars
from finance_rsi.engine.runner import BacktestRunner, BacktestRunResult
from finance_rsi.testbed.adapters import AgentGeneratedStrategyAdapter, StrategyAdapter
from finance_rsi.testbed.matrix import TESTBED_ADAPTER_SOURCE_PREFIX, StrategyTestBed
from finance_rsi.testbed.window import TimeWindow
from finance_rsi.utils.metrics import BacktestMetrics, compute_metrics

_SMOKE_TEST_BARS = 500
_SMOKE_TEST_SEED = 7

_STRATEGY_LESSONS_PATH = "prompts/strategy_lessons.md"
"""Cross-iteration strategy-level knowledge, distinct from
prompts/nautilus_trader_guide.md (compiler API syntax only). Every
successful step extracts one durable, reusable lesson from that
iteration's judge critique and appends it here; every analyst call in
every future step reads the *whole accumulated file*, not just the
immediate parent's critique -- otherwise a lesson learned two iterations
ago silently vanishes the moment it's no longer the direct parent."""

_CAPABILITY_REQUESTS_PATH = "prompts/capability_requests.md"
"""Indicators/capabilities the judge concludes the strategy needed but
didn't have access to. Logged for a human to review and decide whether to
add to indicators_info -- deliberately never auto-applied. Letting the
loop silently grant itself new capabilities is a different, much less
supervised thing than letting it learn API syntax or propose strategy
tweaks within an already-sandboxed space."""

_EXAMPLES_PATH = "prompts/nautilus_trader_examples.md"
"""Verified BAD->GOOD code pairs: unlike the abstract prose in
nautilus_trader_guide.md, every entry here is a real failed snippet next to
the exact fix that subsequently compiled and passed the smoke test in the
same retry loop (see the `last_failed_source` handling in step()). Few-shot
research consistently favors a handful of concrete corrected examples over
natural-language rules for code correctness."""

_GUIDE_MAX_ENTRIES = 20
_LESSONS_MAX_ENTRIES = 25
_EXAMPLES_MAX_ENTRIES = 4
"""Caps on how many entries each self-correction file keeps, applied after
every append (oldest dropped first -- full history isn't lost, it's still
in every git commit these files are swept into via VersionStore). These
exist because "Lost in the Middle" (Liu et al., arxiv 2307.03172) found
LLM recall of content buried in the middle of a long context drops sharply
compared to the start/end -- an unbounded, ever-appended file is exactly
that failure shape, and it gets worse every iteration for a loop meant to
run indefinitely. Examples get a much smaller cap than one-line rules
since each entry is a full BAD+GOOD source pair, not a single bullet.

_GUIDE_MAX_ENTRIES was 40, dropped to 20 after a live timeout:
_update_guide_with_failure's dedup check sends the *entire* guide plus the
full failed strategy source plus the error into one LLM call, on every
failed compile attempt -- at 40 entries (each 1-3 sentences) that prompt
alone got large enough to push a local model past ClaudeCLILLMClient's
600s timeout, with zero concurrency involved. Raising max_compile_retries
to 8 made this worse simply by giving this expensive call more chances to
fire per round (up to 8x vs the original 3x)."""


@dataclass
class _CandidateResult:
    """One best-of-N compiler-candidate's outcome: source is always
    populated (the raw or sanitized code, whichever stage was reached
    before failure, if any); config_cls/strategy_cls are populated only
    when error is None."""

    source: str
    config_cls: type[StrategyConfig] | None
    strategy_cls: type[Strategy] | None
    error: Exception | None


class RsiLoopController:
    """Manages the recursive self-improvement (RSI) loop end-to-end."""

    def __init__(
        self,
        *,
        version_store: VersionStore,
        llm_client: LLMClient,
        runner: BacktestRunner,
        instrument: Instrument,
        bar_type: BarType,
        bars: list[Bar],
        default_strategy_source: str,
        indicators_info: str = "SimpleMovingAverage, ExponentialMovingAverage, RelativeStrengthIndex",
        data_context_description: str = "USDT-denominated asset daily bars",
        lenses: list[str] | None = None,
        baseline_strategies: list[StrategyAdapter] | None = None,
        testbed_windows: list[TimeWindow] | None = None,
        price_repo: PriceRepository | None = None,
        ticker: str = "VTI",
        tax_config: TaxConfig | None = None,
        benchmark_name: str | None = None,
        hill_climb_metric: str = "net_return_pct",
        compile_samples_per_attempt: int = 1,
    ) -> None:
        self.version_store = version_store
        self.llm_client = llm_client
        self.runner = runner
        self.instrument = instrument
        self.bar_type = bar_type
        self.bars = bars
        self.default_strategy_source = default_strategy_source
        self.indicators_info = indicators_info
        self.data_context_description = data_context_description
        self.lenses = lenses or ["Trend Following", "Mean Reversion", "Volume & Momentum"]

        # Optional strategy-testbed comparison (see _harness_enabled below):
        # every proposal this loop compiles is benchmarked against these
        # baselines across these windows instead of running once against
        # the fixed instrument/bar_type/bars above. All must be provided
        # together to activate it -- left as None, the loop behaves exactly
        # as it did before this existed.
        self.baseline_strategies = baseline_strategies
        self.testbed_windows = testbed_windows
        self.price_repo = price_repo
        self.ticker = ticker
        self.tax_config = tax_config
        self.benchmark_name = benchmark_name
        self.hill_climb_metric = hill_climb_metric
        """When parent_version_id isn't given explicitly, step() builds on
        whichever prior *real* iteration (not a StrategyTestBed baseline --
        see _best_prior_iteration_version_id) scores highest on this
        BacktestMetrics field, not just the most recently run one. Defaults
        to net_return_pct, matching VersionStore.best_version()'s own
        default and this project's net-of-fee-first selection philosophy."""
        self.compile_samples_per_attempt = compile_samples_per_attempt
        """How many compiler candidates step() samples per compile-retry
        attempt (see the ThreadPoolExecutor usage there). 1 (default) is
        genuinely sequential -- one call, no thread pool contention.
        Anything >1 only actually parallelizes generation on an Ollama/LLM
        backend that itself serves concurrent requests in parallel (e.g.
        multiple GPUs or OLLAMA_NUM_PARALLEL>1); on a single-GPU backend
        that just queues requests, concurrent candidates were observed live
        to queue long enough to blow past ClaudeCLILLMClient's 600s
        subprocess timeout -- net slower, not faster. Exposed via
        RSI_COMPILE_SAMPLES_PER_ATTEMPT in run_rounds.py rather than
        hardcoded either way, since the right value depends on the actual
        LLM backend's concurrency, not something this code can know."""

        # Instantiate agents
        self.analyst_agent = TechnicalAnalystAgent(llm_client)
        self.risk_agent = RiskManagerAgent(llm_client)
        self.compiler_agent = StrategyCompilerAgent(llm_client)
        self.judge_agent = JudgeAgent(llm_client)
        self.judge_synthesizer = JudgeSynthesizerAgent(llm_client)

    def step(self, parent_version_id: str | None = None, label: str = "") -> str:
        """Run a single recursive improvement step and save the new version.

        Parameters
        ----------
        parent_version_id : str | None
            The version to iterate upon. If None, hill-climbs onto the
            best-scoring prior *real* iteration this loop has produced (see
            _best_prior_iteration_version_id), or starts from the default
            strategy source if none exist yet. An explicit parent_version_id
            is always respected as-is -- hill-climbing only kicks in when
            the caller doesn't specify one, e.g. to deliberately branch off
            an older version.
        label : str
            A label for the new version.
        """
        # 1. Retrieve parent version context
        if parent_version_id is None:
            parent_version_id = self._best_prior_iteration_version_id()

        feedback = ""
        previous_code = ""

        if parent_version_id is not None:
            parent_record = self.version_store.load_version(parent_version_id)
            loaded_source = self.version_store.load_strategy_source(parent_version_id)
            # A parent might be one of StrategyTestBed's own versions (any
            # baseline/comparison run this loop's harness mode saves through
            # the same VersionStore) rather than a real compiled proposal --
            # those store a placeholder ("testbed adapter: ...") in place of
            # source code. Showing that to the analyst as "previous code"
            # would be actively misleading, so only pass through a parent
            # whose source is real.
            if not loaded_source.startswith(TESTBED_ADAPTER_SOURCE_PREFIX):
                previous_code = loaded_source
            if parent_record.judge_feedback:
                if isinstance(parent_record.judge_feedback, dict):
                    feedback = parent_record.judge_feedback.get("critique", "")
                else:
                    feedback = str(parent_record.judge_feedback)

        # 2. Parallel technical analysis proposals -- each lens is an
        # independent call against the same feedback/context, so they run
        # concurrently via a thread pool rather than sequentially. These are
        # I/O-bound calls (subprocess/HTTP round trips to the LLM), so
        # threads are the right primitive here, not processes -- unlike the
        # testbed's ProcessPoolExecutor (see _run_via_testbed), which is
        # process-isolated because NautilusTrader's Rust logger is a
        # process-global singleton. Concurrent Ollama-backed calls still
        # queue on the single loaded model/GPU rather than getting a clean
        # Nx speedup, but this still overlaps each call's CLI-startup and
        # network-queueing overhead instead of paying it N times serially.
        initial_feedback = feedback or "Initial run: Optimize net Sharpe ratio and control fee drag."
        accumulated_lessons = self._read_text_if_exists(_STRATEGY_LESSONS_PATH)
        with ThreadPoolExecutor(max_workers=len(self.lenses)) as executor:
            futures = {
                lens: executor.submit(
                    self.analyst_agent.run,
                    feedback=initial_feedback,
                    indicators=self.indicators_info,
                    data_context=self.data_context_description,
                    lens=lens,
                    previous_code=previous_code,
                    accumulated_lessons=accumulated_lessons,
                )
                for lens in self.lenses
            }
            analyst_proposals = {lens: future.result() for lens, future in futures.items()}

        # 3. Judge synthesizes proposals into a single technical logic
        technical_proposal = self.judge_synthesizer.run(
            analyst_proposals=analyst_proposals,
            feedback=initial_feedback,
        )

        cfg = self.runner.engine_config
        risk_rules = self.risk_agent.run(
            technical_proposal=technical_proposal,
            max_leverage=cfg.venue.max_leverage,
            starting_balance=cfg.venue.starting_balance,
            currency=cfg.venue.currency,
        )

        # 3. Compiler Agent produces python code with self-correcting retry loop
        #
        # 8, not 3: https://arxiv.org/pdf/2604.10508 found smaller models
        # need ~8-10 attempts to approach the success ceiling that 70B+
        # models hit in 3-5, with gains dropping off past ~8. This pipeline
        # runs local Ollama-hosted models well below that size class -- 3
        # was tuned for a model tier this isn't.
        max_compile_retries = 8
        compiler_feedback = None
        strategy_source = ""
        last_failed_source: str | None = None
        last_error: Exception | None = None
        config_cls, strategy_cls = None, None

        for attempt in range(max_compile_retries):
            # compile_samples_per_attempt candidates, sampled concurrently
            # when >1 (see the attribute's docstring in __init__ for why
            # this is a per-deployment setting, not a hardcoded choice --
            # it only helps on a backend that actually serves concurrent
            # requests in parallel; on this pipeline's default single-GPU
            # Ollama setup, 1 is correct and >1 was observed live to be net
            # slower). max_workers=1 degrades to plain sequential execution,
            # not simulated concurrency -- one thread, one call, no queuing
            # against itself.
            with ThreadPoolExecutor(max_workers=self.compile_samples_per_attempt) as executor:
                futures = [
                    executor.submit(
                        self.compiler_agent.run,
                        technical_proposal=technical_proposal,
                        risk_rules=risk_rules,
                        compiler_feedback=compiler_feedback,
                    )
                    for _ in range(self.compile_samples_per_attempt)
                ]
                candidates = [self._evaluate_compiled_candidate(f.result()) for f in futures]

            passing = next((c for c in candidates if c.error is None), None)
            if passing is not None:
                strategy_source, config_cls, strategy_cls = (
                    passing.source,
                    passing.config_cls,
                    passing.strategy_cls,
                )
                if last_failed_source is not None:
                    # A real, verified BAD->GOOD pair: this exact fix
                    # actually compiled and ran, unlike the abstract prose
                    # rules _update_guide_with_failure writes. Few-shot
                    # research consistently finds concrete corrected
                    # examples outperform natural-language instructions for
                    # code correctness -- record it for future prompts.
                    self._record_before_after_example(last_failed_source, last_error, strategy_source)
                break  # Compiled AND ran cleanly on synthetic data!
            else:
                # None of the candidates passed -- use the first failure to
                # drive the existing self-correction/feedback machinery.
                # Synthesizing combined feedback across multiple different
                # failures would add complexity for unclear benefit; one
                # representative failure is what the guide/compiler-feedback
                # prompts already expect.
                failed = candidates[0]
                strategy_source, e = failed.source, failed.error
                print(f"--- COMPILATION/SMOKE-TEST ATTEMPT {attempt + 1}/{max_compile_retries} FAILED ---")
                print(f"Error: {e}")
                self._update_guide_with_failure(strategy_source, e)
                last_failed_source = strategy_source
                last_error = e

                # Format feedback to guide the next compile attempt
                compiler_feedback = (
                    f"Compilation or runtime smoke-test error: {e}\n\n"
                    f"Failed Code Snippet:\n{strategy_source}\n"
                )
                if attempt == max_compile_retries - 1:
                    print("--- MAX COMPILATION RETRIES EXCEEDED ---")
                    raise e

        # 4. Backtest -- either the harness comparison (benchmark against
        # every registered baseline across all configured windows) if one
        # was wired up, or the original single fixed-window run.
        if self._harness_enabled:
            try:
                run_result, metrics, testbed_summary = self._run_via_testbed(strategy_source, label=label)
            except Exception as e:
                self._update_guide_with_failure(strategy_source, e)
                raise e
            engine_config_for_version = run_result.engine_config
        else:
            try:
                strategy_instance = instantiate_strategy(
                    strategy_cls, config_cls, instrument_id=self.instrument.id, bar_type=self.bar_type
                )
            except Exception as e:
                print("--- CONFIG INSTANTIATION FAILED ---")
                print(f"Error: {e}")
                print("Strategy source:")
                print(strategy_source)
                print("-----------------------------------")
                self._update_guide_with_failure(strategy_source, e)
                raise e

            try:
                run_result = self.runner.run(
                    instrument=self.instrument,
                    bar_type=self.bar_type,
                    bars=self.bars,
                    strategy=strategy_instance,
                )
            except Exception as e:
                print("--- RUNNER RUN FAILED ---")
                print(f"Error: {e}")
                print("Strategy source:")
                print(strategy_source)
                print("-------------------------")
                self._update_guide_with_failure(strategy_source, e)
                raise e

            metrics = compute_metrics(run_result)
            testbed_summary = ""
            engine_config_for_version = cfg

        # 5. Judge Agent evaluation -- informed by the harness comparison
        # (this proposal's rank against established baselines across
        # multiple time horizons) when available, not just this one run's
        # raw metrics in isolation.
        judge_feedback_str = self.judge_agent.run(
            strategy_source=strategy_source,
            metrics=metrics,
            testbed_summary=testbed_summary,
        )
        judge_feedback = {"critique": judge_feedback_str}

        # 5b. Distill this iteration into durable, cross-run knowledge --
        # the same "learn from this and persist it" pattern
        # _update_guide_with_failure already uses for compiler syntax
        # errors, generalized to strategy-level lessons (5b) and to naming
        # capabilities the strategy wanted but didn't have (5c, logged for
        # human review only -- never auto-applied to indicators_info).
        self._extract_and_persist_strategy_lesson(strategy_source, judge_feedback_str)
        self._log_capability_request(judge_feedback_str)

        # 6. Save version to store
        record = self.version_store.save_version(
            strategy_source=strategy_source,
            engine_config=engine_config_for_version,
            metrics=metrics,
            equity_curve=run_result.equity_curve,
            judge_feedback=judge_feedback,
            label=label or f"Iter {len(self.version_store._read_index())}",
            parent_version=parent_version_id,
        )

        return record.version_id

    @property
    def _harness_enabled(self) -> bool:
        """True once baseline strategies, comparison windows, and a price
        repository are all wired up -- see __init__. Backward compatible by
        construction: a controller built the old way (just runner/
        instrument/bar_type/bars) leaves these None and gets the original
        single fixed-window backtest, unchanged."""
        return bool(self.baseline_strategies and self.testbed_windows and self.price_repo)

    def _run_via_testbed(self, strategy_source: str, *, label: str) -> tuple[BacktestRunResult, BacktestMetrics, str]:
        """Benchmark the compiled strategy against every baseline strategy
        across every configured window via StrategyTestBed -- the same
        harness ``scripts/rank_strategies.py`` uses, not a second,
        loop-specific comparison implementation (Adapter pattern:
        AgentGeneratedStrategyAdapter is what lets an LLM-compiled strategy
        satisfy the same StrategyAdapter interface as the hand-written
        ones). Every (strategy, window) run this produces is versioned and
        charted automatically by StrategyTestBed/VersionStore -- this
        method only needs to pick which run becomes *the* canonical
        version for this loop iteration's parent-chain.
        """
        agent_name = label or f"Agent iter {len(self.version_store._read_index())}"
        agent_adapter = AgentGeneratedStrategyAdapter(
            name=agent_name,
            strategy_source=strategy_source,
            ticker=self.ticker,
            price_repo=self.price_repo,
        )
        import os
        max_workers = min(4, os.cpu_count() or 1)
        testbed = StrategyTestBed(
            [*self.baseline_strategies, agent_adapter],
            self.testbed_windows,
            tax_config=self.tax_config,
            version_store=self.version_store,
            benchmark_name=self.benchmark_name,
            max_workers=max_workers,
            generate_charts=False,
        )
        try:
            result = testbed.run()
        except Exception as e:
            print("--- TESTBED HARNESS RUN FAILED ---")
            print(f"Error: {e}")
            print("Strategy source:")
            print(strategy_source)
            print("-----------------------------------")
            raise e

        # The longest configured window is the canonical run this
        # iteration's version/parent-chain is built from -- consistent
        # with this project's established long-term-investing framing (see
        # testbed/scoring.py's default horizon weighting).
        representative_window = max(self.testbed_windows, key=lambda w: pd.Timestamp(w.end) - pd.Timestamp(w.start))
        run_result = result.results[(agent_name, representative_window.label)]
        metrics = compute_metrics(run_result, periods_per_year=252, taxes=self.tax_config)
        testbed_summary = _format_testbed_summary(result.ranking, agent_name)
        return run_result, metrics, testbed_summary

    def _evaluate_compiled_candidate(self, compiled_code: str) -> "_CandidateResult":
        """Runs one compiler-agent output through sanitization, compilation,
        and the synthetic-data smoke test, catching failure at any of those
        three stages and reporting it uniformly -- the per-candidate unit of
        work for step()'s best-of-N sampling, safe to call concurrently
        across candidates since it only touches its own locals."""
        try:
            source = extract_and_sanitize_strategy_source(compiled_code)
        except Exception as e:
            return _CandidateResult(source=compiled_code, config_cls=None, strategy_cls=None, error=e)
        try:
            config_cls, strategy_cls = compile_strategy_classes(source)
            # Compiling/exec'ing the module only catches syntax errors and
            # import violations -- it never actually calls on_bar(), so a
            # bug that only breaks once real bar-by-bar execution happens
            # (e.g. None.as_decimal() on an unset instrument field) is
            # invisible until the real backtest, which in harness mode can
            # mean several windows across worker processes and take
            # minutes. Smoke-test on cheap synthetic data first -- same
            # retry loop, same self-correction, but the failure surfaces in
            # seconds instead of minutes.
            self._smoke_test_strategy(strategy_cls, config_cls)
            return _CandidateResult(source=source, config_cls=config_cls, strategy_cls=strategy_cls, error=None)
        except Exception as e:
            return _CandidateResult(source=source, config_cls=None, strategy_cls=None, error=e)

    def _smoke_test_strategy(self, strategy_cls: type[Strategy], config_cls: type[StrategyConfig]) -> None:
        """Runs the compiled strategy against a small amount of synthetic
        daily bars, on a throwaway instrument, before it's ever handed to
        the real backtest -- catches runtime bugs that only surface once
        on_bar() actually executes and a trade fires (e.g. the
        None.as_decimal() crash class this project hit repeatedly), which
        compile_strategy_classes/instantiate_strategy alone can't: exec'ing
        a module catches syntax/import errors, but never calls on_bar().

        Not a proof of correctness -- 500 bars of one synthetic random walk
        won't trigger every real-market edge case -- but it catches the
        broad, market-condition-independent class of runtime bugs in
        seconds, with no network access and no ProcessPoolExecutor
        overhead, instead of only discovering them after committing to the
        real (possibly multi-window, multi-minute) backtest. Raises on
        failure -- callers should treat that exactly like a compilation
        failure, since from the caller's perspective it is one: the
        strategy isn't safe to run for real yet.
        """
        instrument = make_equity_instrument("SMOKETEST", "SIM")
        bar_type = bar_type_1day(instrument.id)
        df = generate_synthetic_ohlcv(
            n_bars=_SMOKE_TEST_BARS,
            freq="1D",
            start_price=100.0,
            drift=0.0005,
            volatility=0.015,
            seed=_SMOKE_TEST_SEED,
        )
        bars = ohlcv_to_bars(
            df, bar_type, price_precision=instrument.price_precision, size_precision=instrument.size_precision
        )
        strategy = instantiate_strategy(strategy_cls, config_cls, instrument_id=instrument.id, bar_type=bar_type)
        smoke_cfg = EngineConfig(venue=VenueConfig(account_type="CASH", starting_balance=Decimal(100_000), currency="USD"))
        BacktestRunner(smoke_cfg).run(instrument=instrument, bar_type=bar_type, bars=bars, strategy=strategy)

    def _update_guide_with_failure(self, strategy_source: str, error: Exception) -> None:
        """Invokes the LLM to analyze the compilation or runtime exception,
        generate a precise reference guide rule to avoid this issue, and append
        it directly to prompts/nautilus_trader_guide.md -- unless the LLM
        judges it a duplicate of a rule already there. Deduplication happens
        at generation time (the LLM sees the existing guide and is asked to
        recognize the same underlying mistake under a different surface
        typo/name) rather than via string or embedding similarity, since the
        observed duplicates here were semantically identical but lexically
        unrelated (three separate rules for three different misspellings of
        `nautilus_trader`) -- a similarity threshold on the rule text
        wouldn't have caught that; understanding what the rule is *for*
        does."""
        guide_path = "prompts/nautilus_trader_guide.md"
        existing_guide = self._read_text_if_exists(guide_path)
        prompt = (
            "You are a Cython API expert for NautilusTrader. A strategy code block failed to compile or run.\n"
            f"Error message:\n{error}\n\n"
            f"Strategy source code:\n{strategy_source}\n\n"
            f"Existing guide rules (do not duplicate any of these):\n{existing_guide}\n\n"
            "Analyze the error message and the code. Determine the exact syntax error or API misuse.\n"
            "If this exact class of mistake is already covered by one of the existing rules above -- even if "
            "the specific names/tokens/typos differ (e.g. a different misspelled import is still the same "
            "'verify the exact API name' rule) -- respond with exactly the word DUPLICATE and nothing else.\n"
            "Otherwise, generate a concise, 1-2 sentence Markdown bullet point rule to add to the 'NautilusTrader Development Guide' to teach the Strategy Compiler how to avoid this mistake in future iterations. "
            "Focus on how to correctly call the NautilusTrader API or initialize objects. Keep it very specific.\n"
            "Only return the Markdown bullet point(s), starting with a '-' bullet, or the word DUPLICATE. Do not write any other explanation or headers."
        )
        try:
            rule = self.llm_client.complete(prompt)
            rule = rule.strip()
            if rule.upper() == "DUPLICATE":
                print("--- GUIDE RULE SKIPPED (duplicate of an existing rule) ---")
            elif rule.startswith("-"):
                with open(guide_path, "a") as f:
                    f.write(f"\n{rule}\n")
                self._consolidate_paragraph_entries(
                    guide_path, _GUIDE_MAX_ENTRIES, "NautilusTrader Development Guide (compiler API/syntax rules)"
                )
                print(f"--- AUTO-UPDATED GUIDE WITH RULE: ---\n{rule}\n--------------------------------------")
        except Exception as llm_err:
            print(f"Failed to auto-update guide: {llm_err}")

    def _record_before_after_example(
        self, bad_source: str, error: Exception | None, good_source: str
    ) -> None:
        """Appends a verified BAD->GOOD code pair to _EXAMPLES_PATH --
        'verified' meaning good_source is the exact code that just compiled
        and passed the synthetic-data smoke test in this same retry loop,
        not a guess at a fix. Caps to _EXAMPLES_MAX_ENTRIES (oldest dropped
        first) since each entry is a full source pair, not a one-line rule.
        """
        entry = (
            f"### Fixed: {error}\n\n"
            f"**BAD (failed to compile/run):**\n```python\n{bad_source}\n```\n\n"
            f"**GOOD (compiled and passed the smoke test):**\n```python\n{good_source}\n```"
        )
        with open(_EXAMPLES_PATH, "a") as f:
            f.write(f"\n{entry}\n\n---\n")
        self._cap_delimited_entries(_EXAMPLES_PATH, "\n---\n", _EXAMPLES_MAX_ENTRIES)
        print("--- RECORDED VERIFIED BAD->GOOD EXAMPLE ---")

    def _consolidate_paragraph_entries(self, path_str: str, max_entries: int, kind_description: str) -> None:
        """When a bullet-per-entry file exceeds max_entries, asks the LLM to
        merge overlapping/near-duplicate entries into fewer, more general,
        stronger ones -- instead of _cap_paragraph_entries's plain
        recency-based drop-the-oldest, which can't fix near-duplicates that
        already slipped past the append-time DUPLICATE check.

        Observed live and what motivated this: the model's habit of using
        the walrus operator (`:=`) in invalid syntax positions produced
        FOUR separate guide entries -- one each for arithmetic expressions,
        function-call arguments, type annotations, and comparisons -- none
        recognized as a duplicate of the others by the per-append dedup
        check, because each is phrased around a different specific context.
        A consolidation pass sees the whole file at once and can recognize
        "these four are all the same underlying mistake" even when a
        one-new-entry-at-a-time check couldn't.

        Falls back to plain recency-based capping if the LLM call fails or
        returns something unusable, so a bad consolidation response can't
        corrupt the file.
        """
        path = Path(path_str)
        if not path.exists():
            return
        entries = [p.strip() for p in path.read_text().split("\n\n") if p.strip()]
        if len(entries) <= max_entries:
            return
        numbered = "\n\n".join(f"{i + 1}. {e}" for i, e in enumerate(entries))
        prompt = (
            f"You are curating a {kind_description} for an automated strategy-compiler LLM. "
            f"It currently has {len(entries)} entries, over its {max_entries}-entry budget:\n\n"
            f"{numbered}\n\n"
            "Merge overlapping or near-duplicate entries -- the same underlying mistake or tendency "
            "described under different specific contexts or wording (e.g. several entries that each say "
            "'don't use the walrus operator := ' for a different syntax position should become ONE general "
            "rule covering all of them) -- into fewer, more general, stronger entries. Keep genuinely "
            "distinct guidance separate. Do not lose real information: a merged entry must still cover "
            "everything its source entries covered, not just restate one of them.\n"
            f"Return at most {max_entries} Markdown bullet points, one per entry, each starting with '-'. "
            "Only return the bullet points -- no numbering, headers, or other text."
        )
        try:
            consolidated = self.llm_client.complete(prompt).strip()
            new_entries: list[str] = []
            for line in consolidated.split("\n"):
                line = line.strip()
                if not line:
                    continue
                if line.startswith("-"):
                    new_entries.append(line)
                elif new_entries:
                    # Wrapped continuation of the previous bullet rather than
                    # a new one -- the model doesn't always keep the whole
                    # entry on a single line despite the prompt asking for it.
                    new_entries[-1] += " " + line
            if not new_entries or len(new_entries) > max_entries * 2:
                # Empty, or the model ignored the format entirely -- don't
                # risk writing something unusable over the real file.
                raise ValueError(f"unusable consolidation result ({len(new_entries)} entries)")
            path.write_text("\n\n".join(new_entries) + "\n")
            print(f"--- CONSOLIDATED {path.name}: {len(entries)} -> {len(new_entries)} entries ---")
        except Exception as e:
            print(f"Consolidation of {path.name} failed, falling back to recency-based capping: {e}")
            self._cap_paragraph_entries(path_str, max_entries)

    def _cap_paragraph_entries(self, path_str: str, max_entries: int) -> None:
        """Keeps only the most recent max_entries blank-line-separated
        paragraphs in a file (oldest dropped first). Used for the
        one-bullet-per-entry guide/lessons files; not safe for the examples
        file, whose entries contain blank lines internally (Python source),
        hence the separate delimiter-based _cap_delimited_entries."""
        path = Path(path_str)
        if not path.exists():
            return
        entries = [p.strip() for p in path.read_text().split("\n\n") if p.strip()]
        if len(entries) <= max_entries:
            return
        path.write_text("\n\n".join(entries[-max_entries:]) + "\n")

    def _cap_delimited_entries(self, path_str: str, delimiter: str, max_entries: int) -> None:
        path = Path(path_str)
        if not path.exists():
            return
        entries = [e.strip() for e in path.read_text().split(delimiter) if e.strip()]
        if len(entries) <= max_entries:
            return
        path.write_text(f"\n\n{delimiter.strip()}\n\n".join(entries[-max_entries:]) + f"\n\n{delimiter.strip()}\n")

    def _read_text_if_exists(self, path_str: str) -> str:
        """Reads and returns file content if it exists, otherwise returns empty string."""
        path = Path(path_str)
        if path.exists():
            return path.read_text()
        return ""

    def _best_prior_iteration_version_id(self) -> str | None:
        """The best-scoring version (by hill_climb_metric) this loop can
        actually build on -- i.e. a real compiled proposal, not one of
        StrategyTestBed's own baseline/comparison versions. Those share the
        same VersionStore (harness mode saves every strategy-window run
        through it) but were never produced by this recursive process and
        have no real strategy_source to hand the analyst as "previous
        code" -- VersionStore.best_version() alone can't tell the
        difference, since it just scans every version's metrics.

        This is what makes the loop hill-climb instead of drift: a plain
        linear walk (always build on whatever was generated most
        recently) has no way to notice or recover from several iterations
        in a row getting worse. Returns None if there's no real prior
        iteration yet (fresh store, or only testbed baselines in it), in
        which case step() falls back to default_strategy_source.
        """
        best_id: str | None = None
        best_score = float("-inf")
        for record in self.version_store.list_versions():
            source = self.version_store.load_strategy_source(record.version_id)
            if source.startswith(TESTBED_ADAPTER_SOURCE_PREFIX):
                continue
            score = record.metrics.get(self.hill_climb_metric, float("-inf"))
            if score > best_score:
                best_score = score
                best_id = record.version_id
        return best_id

    def _extract_and_persist_strategy_lesson(self, strategy_source: str, judge_critique: str) -> None:
        """Distills this iteration's judge critique into one durable,
        reusable strategy-level lesson and appends it to
        prompts/strategy_lessons.md -- every future step's analyst prompt
        reads the whole accumulated file (see _STRATEGY_LESSONS_PATH), not
        just the immediate parent's critique. Same pattern as
        _update_guide_with_failure, generalized from "compiler API syntax"
        to "strategy design," and run on every successful step rather than
        only on a hard failure -- a working-but-mediocre strategy still
        teaches something (e.g. a systematic tendency worth naming, not
        just a one-off bug). Deduplicated the same way as
        _update_guide_with_failure: the LLM sees the existing lessons and is
        told to recognize the same underlying tendency restated in
        different words, rather than deduping by string/embedding
        similarity after the fact.
        """
        existing_lessons = self._read_text_if_exists(_STRATEGY_LESSONS_PATH)
        prompt = (
            "You are a quantitative trading strategy mentor reviewing one iteration of an "
            "automated strategy-improvement loop.\n"
            f"Compiled strategy source:\n{strategy_source}\n\n"
            f"Judge's critique of this iteration:\n{judge_critique}\n\n"
            f"Existing lessons already recorded (do not duplicate any of these):\n{existing_lessons}\n\n"
            "Extract ONE durable, general lesson about strategy DESIGN (not code syntax) that "
            "would help avoid a systematic mistake in a FUTURE, unrelated iteration -- e.g. a "
            "tendency toward over-constrained entry conditions, a risk-sizing pattern that "
            "backfired, a signal combination that looked sound but wasn't. Write it as a single "
            "concise Markdown bullet point, general enough to still apply if the specific "
            "indicators or thresholds change.\n"
            "If there is genuinely no reusable lesson here (the critique was purely about market "
            "conditions, not the strategy's design), OR the underlying tendency is already covered "
            "by one of the existing lessons above -- even if phrased differently -- respond with "
            "exactly 'NONE'.\n"
            "Only return the bullet point (starting with '-') or the word 'NONE'. No other text."
        )
        try:
            lesson = self.llm_client.complete(prompt).strip()
            if lesson.startswith("-"):
                with open(_STRATEGY_LESSONS_PATH, "a") as f:
                    f.write(f"\n{lesson}\n")
                self._consolidate_paragraph_entries(
                    _STRATEGY_LESSONS_PATH, _LESSONS_MAX_ENTRIES, "strategy-design lessons list"
                )
                print(f"--- STRATEGY LESSON RECORDED: ---\n{lesson}\n----------------------------------")
        except Exception as llm_err:
            print(f"Failed to extract strategy lesson: {llm_err}")

    def _log_capability_request(self, judge_critique: str) -> None:
        """Asks whether this iteration's critique implies the strategy
        needed an indicator/data source/capability outside indicators_info,
        and if so, logs a request to prompts/capability_requests.md for a
        human to review. Deliberately never auto-applied: expanding
        indicators_info (or wiring in a new data feed like fundamentals or
        sentiment) is a real engineering decision -- e.g. is the data
        point-in-time correct, does querying it from inside a live
        backtest risk lookahead bias -- not something safe to let the loop
        grant itself silently.
        """
        prompt = (
            "You are reviewing one iteration of an automated trading-strategy improvement loop.\n"
            f"Currently available indicators/data: {self.indicators_info}\n"
            f"Judge's critique of this iteration:\n{judge_critique}\n\n"
            "Does this critique imply the strategy would benefit from an indicator, data source, "
            "or capability NOT in the currently available list (e.g. volume-based indicators, a "
            "volatility measure, fundamentals data, sentiment data)? If yes, respond with ONE "
            "concise Markdown bullet point naming the specific capability and why it would help. "
            "If no, respond with exactly 'NONE'.\n"
            "Only return the bullet point (starting with '-') or the word 'NONE'. No other text."
        )
        try:
            request = self.llm_client.complete(prompt).strip()
            if request.startswith("-"):
                with open(_CAPABILITY_REQUESTS_PATH, "a") as f:
                    f.write(f"\n{request}\n")
                print(f"--- CAPABILITY REQUEST LOGGED (human review needed): ---\n{request}\n" + "-" * 42)
        except Exception as llm_err:
            print(f"Failed to log capability request: {llm_err}")


def _format_testbed_summary(ranking: pd.DataFrame, agent_name: str) -> str:
    """Renders the testbed's composite ranking table as plain text for the
    Judge Agent's prompt -- e.g. "#2 Agent iter 3: composite 0.494 <== this
    proposal" alongside every baseline's rank, so the Judge critiques
    relative, cross-horizon performance instead of one run's raw numbers."""
    lines = ["Composite ranking vs. established baselines (this proposal marked):"]
    for row in ranking.itertuples(index=False):
        marker = "  <== this proposal" if row.strategy == agent_name else ""
        lines.append(f"  #{row.rank} {row.strategy}: composite {row.composite_score:.3f}{marker}")
    return "\n".join(lines)
