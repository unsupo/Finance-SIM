"""Single entry point that runs every registered strategy over every
registered time window, saves each run to VersionStore, generates a
comparison chart per window (so every comparison this produces goes
through the project's one required charting path, never a one-off plot),
and returns the composite ranking table plus the full per-dimension
breakdown (Sortino, drawdown duration, turnover, and -- when a benchmark
is designated -- beta/alpha/tracking error).

This is what ``scripts/rank_strategies.py`` calls -- the "simple command"
that replaced hand-rolling a new script every time a strategy needed to be
tested against a different decade.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import pandas as pd

from finance_rsi.controller.memory import VersionStore
from finance_rsi.engine.config import TaxConfig
from finance_rsi.engine.runner import BacktestRunResult
from finance_rsi.testbed.adapters import StrategyAdapter
from finance_rsi.testbed.scoring import RankingWeights, RunOutcome, rank_strategies
from finance_rsi.testbed.window import TimeWindow
from finance_rsi.utils.metrics import BacktestMetrics, compute_benchmark_relative_metrics, compute_metrics
from finance_rsi.utils.taxes import after_tax_equity_curve

TESTBED_ADAPTER_SOURCE_PREFIX = "testbed adapter: "
"""Prefix on the placeholder ``strategy_source`` StrategyTestBed saves for
every (strategy, window) run -- these aren't compiled Python (a
hand-written adapter like BuyAndHoldAdapter has no "source" to save), so
this marks the version as not a real strategy implementation. Exported so
callers that read strategy_source back out of VersionStore (e.g.
RsiLoopController.step(), which must not show this placeholder to an LLM
as if it were real code to iterate on) can detect it without hand-copying
the literal string."""


def _annualized_pct(start_value: float, end_value: float, days: float) -> float:
    if days <= 0 or start_value <= 0:
        return 0.0
    years = days / 365.0
    return 100.0 * ((end_value / start_value) ** (1.0 / years) - 1.0)


def _run_one_job(strategy: StrategyAdapter, window: TimeWindow, starting_balance: Decimal) -> BacktestRunResult:
    """Module-level, not a method: ``ProcessPoolExecutor`` pickles the
    callable and its arguments to send them to a worker process, and a
    bound method can't be pickled the way a plain function can. Verified
    directly (not assumed) that both a ``StrategyAdapter`` and the
    ``BacktestRunResult`` it returns -- including NautilusTrader's
    Rust-backed ``Instrument``/``BacktestResult`` objects -- round-trip
    through pickle cleanly, which is what makes this safe."""
    return strategy.run(window, starting_balance)


@dataclass
class TestBedResult:
    outcomes: list[RunOutcome]
    ranking: pd.DataFrame
    chart_paths: list[Path]
    results: dict[tuple[str, str], BacktestRunResult]
    """(strategy name, window label) -> the raw backtest result, so a
    caller that needs more than the summarized RunOutcome (e.g. the RSI
    loop wanting the actual equity curve of one particular run) doesn't
    have to re-run a backtest the testbed already ran."""


class StrategyTestBed:
    def __init__(
        self,
        strategies: list[StrategyAdapter],
        windows: list[TimeWindow],
        *,
        starting_balance: Decimal = Decimal("10000"),
        tax_config: TaxConfig | None = None,
        ranking_weights: RankingWeights = RankingWeights(),
        version_store: VersionStore | None = None,
        benchmark_name: str | None = None,
        max_workers: int = 1,
        generate_charts: bool = True,
    ) -> None:
        self._strategies = strategies
        self._windows = windows
        self._starting_balance = starting_balance
        self._tax_config = tax_config or TaxConfig(account_type="TAXABLE")
        self._ranking_weights = ranking_weights
        self._store = version_store or VersionStore()
        self._benchmark_name = benchmark_name
        """Name (StrategyAdapter.name) of the strategy every other
        strategy's beta/alpha/tracking-error is measured against, e.g.
        "Buy&Hold VTI". None (default) skips benchmark-relative metrics
        entirely -- they're the one dimension that isn't computable from a
        single run in isolation."""

        self._max_workers = max_workers
        self._generate_charts = generate_charts
        """> 1 runs every (strategy, window) backtest across a
        ProcessPoolExecutor instead of sequentially. Processes, not
        threads: NautilusTrader's Rust-side logger is a process-global
        singleton (see engine/runner.py's bypass_logging docstring), so
        true concurrent execution needs process isolation, not just the
        sequential-reuse workaround bypass_logging already provides.
        Default 1 (sequential) keeps existing behavior/ordering
        unchanged -- versioning and chart generation always happen in the
        main process either way, only the backtests themselves run in
        workers."""

    def run(self) -> TestBedResult:
        outcomes: list[RunOutcome] = []
        chart_paths: list[Path] = []

        jobs = [(strategy, window) for window in self._windows for strategy in self._strategies]
        
        cached_runs = {}  # (strategy.name, window.label) -> (version_id, metrics, after_tax_curve)
        active_jobs = []
        
        existing_versions = self._store.list_versions() if self._store else []
        versions_by_label = {}
        for v in existing_versions:
            versions_by_label.setdefault(v.label, []).append(v)
            
        for strategy, window in jobs:
            target_label = f"{strategy.name} [{window.label}]"
            from finance_rsi.testbed.adapters import AgentGeneratedStrategyAdapter
            if isinstance(strategy, AgentGeneratedStrategyAdapter):
                target_source = strategy._strategy_source
            else:
                target_source = f"{TESTBED_ADAPTER_SOURCE_PREFIX}{strategy.name}"
                
            cached_record = None
            for v in versions_by_label.get(target_label, []):
                try:
                    source = self._store.load_strategy_source(v.version_id)
                    if source.strip() == target_source.strip():
                        cached_record = v
                        break
                except Exception:
                    continue
                    
            if cached_record:
                try:
                    curve = self._store.load_equity_curve(cached_record.version_id)
                    from dataclasses import fields
                    metrics_data = {}
                    for field_info in fields(BacktestMetrics):
                        if field_info.name in cached_record.metrics:
                            metrics_data[field_info.name] = cached_record.metrics[field_info.name]
                    metrics = BacktestMetrics(**metrics_data)
                    cached_runs[(strategy.name, window.label)] = (cached_record.version_id, metrics, curve)
                except Exception:
                    active_jobs.append((strategy, window))
            else:
                active_jobs.append((strategy, window))

        active_results = self._run_jobs(active_jobs) if active_jobs else {}
        results: dict[tuple[str, str], BacktestRunResult] = {}
        for key, res in active_results.items():
            results[key] = res

        for window in self._windows:
            # Phase 1: compute each strategy's own (benchmark-independent)
            # metrics/curve from its already-completed run
            window_runs: dict[str, tuple[BacktestRunResult | None, str | None, BacktestMetrics, pd.Series]] = {}
            for strategy in self._strategies:
                key = (strategy.name, window.label)
                if key in cached_runs:
                    ver_id, metrics, curve = cached_runs[key]
                    window_runs[strategy.name] = (None, ver_id, metrics, curve)
                else:
                    result = results[key]
                    metrics = compute_metrics(result, periods_per_year=252, taxes=self._tax_config)
                    after_tax_curve = after_tax_equity_curve(
                        result.positions_report, result.equity_curve, self._tax_config
                    )
                    window_runs[strategy.name] = (result, None, metrics, after_tax_curve)

            benchmark_curve = None
            if self._benchmark_name is not None and self._benchmark_name in window_runs:
                benchmark_curve = window_runs[self._benchmark_name][3]

            # Phase 2: build outcomes (now benchmark-relative metrics are
            # computable) and persist versions/chart.
            version_ids, labels = [], []
            for strategy in self._strategies:
                result, cached_ver, metrics, after_tax_curve = window_runs[strategy.name]

                days = (after_tax_curve.index[-1] - after_tax_curve.index[0]).total_seconds() / 86400.0
                post_tax_cagr = _annualized_pct(
                    float(after_tax_curve.iloc[0]), float(after_tax_curve.iloc[-1]), days
                )

                beta = alpha_pct = tracking_error_pct = alpha_t_stat = alpha_p_value = None
                if benchmark_curve is not None and strategy.name != self._benchmark_name:
                    rel = compute_benchmark_relative_metrics(after_tax_curve, benchmark_curve, periods_per_year=252)
                    beta, alpha_pct, tracking_error_pct = rel.beta, rel.alpha_pct, rel.tracking_error_pct
                    alpha_t_stat, alpha_p_value = rel.alpha_t_stat, rel.alpha_p_value

                if cached_ver:
                    version_id = cached_ver
                else:
                    from finance_rsi.testbed.adapters import AgentGeneratedStrategyAdapter
                    if isinstance(strategy, AgentGeneratedStrategyAdapter):
                        strategy_source = strategy._strategy_source
                    else:
                        strategy_source = f"{TESTBED_ADAPTER_SOURCE_PREFIX}{strategy.name}"
                    
                    record = self._store.save_version(
                        strategy_source=strategy_source,
                        engine_config=result.engine_config,
                        metrics=metrics,
                        equity_curve=after_tax_curve,
                        label=f"{strategy.name} [{window.label}]",
                    )
                    version_id = record.version_id

                version_ids.append(version_id)
                labels.append(strategy.name)

                outcomes.append(
                    RunOutcome(
                        strategy=strategy.name,
                        window_label=window.label,
                        horizon=window.horizon,
                        post_tax_cagr_pct=post_tax_cagr,
                        max_drawdown_pct=metrics.max_drawdown_pct,
                        sharpe_ratio=metrics.sharpe_ratio,
                        post_tax_return_pct=metrics.post_tax_return_pct,
                        sortino_ratio=metrics.sortino_ratio,
                        max_drawdown_duration_days=metrics.max_drawdown_duration_days,
                        turnover_rate=metrics.turnover_rate,
                        total_trades=metrics.total_trades,
                        tax_liability=metrics.tax_liability,
                        beta=beta,
                        alpha_pct=alpha_pct,
                        tracking_error_pct=tracking_error_pct,
                        alpha_t_stat=alpha_t_stat,
                        alpha_p_value=alpha_p_value,
                    )
                )

            if self._generate_charts:
                chart_paths.append(
                    self._store.compare_versions(
                        version_ids, labels=labels, title=f"Strategy comparison: {window.label}"
                    )
                )

        ranking = rank_strategies(outcomes, self._ranking_weights)
        return TestBedResult(outcomes=outcomes, ranking=ranking, chart_paths=chart_paths, results=results)

    def _run_jobs(
        self, jobs: list[tuple[StrategyAdapter, TimeWindow]]
    ) -> dict[tuple[str, str], BacktestRunResult]:
        """Every (strategy, window) backtest is fully independent of every
        other -- no shared mutable state, nothing computed here depends on
        another job's result -- so they're all submitted at once regardless
        of which window they belong to, not window-by-window, to make full
        use of however many workers are available."""
        if self._max_workers <= 1:
            return {(s.name, w.label): s.run(w, self._starting_balance) for s, w in jobs}

        results: dict[tuple[str, str], BacktestRunResult] = {}
        with ProcessPoolExecutor(max_workers=self._max_workers) as executor:
            futures = {
                executor.submit(_run_one_job, strategy, window, self._starting_balance): (strategy.name, window.label)
                for strategy, window in jobs
            }
            for future in as_completed(futures):
                key = futures[future]
                results[key] = future.result()
        return results
