# finance-rsi

An event-driven trading simulation framework with a **Recursive
Self-Improvement (RSI) loop**: specialized sub-agents propose strategies, a
NautilusTrader-backed engine backtests them with realistic transaction
costs, and a Judge Agent critiques net-of-fee performance to guide the next
iteration.

This repo is being built in phases. **Phase 1 (this commit): the
simulation & execution engine, metrics pipeline, code sanitizer, and
versioning framework.** Phases 2-4 (agent swarm, Judge, recursive
controller) are not yet implemented -- see [Roadmap](#roadmap).

## Architecture

```
finance/
├── src/finance_rsi/
│   ├── engine/          # Phase 1: simulation & execution engine
│   │   ├── config.py       # EngineConfig / FeeConfig / SlippageConfig / VenueConfig
│   │   ├── fees.py          # CompositeFeeModel, fill/latency model builders
│   │   ├── data.py           # instrument construction, OHLCV -> Bar conversion
│   │   ├── runner.py          # BacktestRunner: the one place strategies get executed
│   │   └── example_strategy.py # minimal baseline strategy (SMA cross)
│   ├── agents/           # Phase 2: Technical Analyst / Risk Manager / Strategy Compiler
│   ├── controller/        # Phase 3 (loop) + Phase 1 (versioning)
│   │   └── memory.py          # VersionStore: versioned run history, git-backed
│   └── utils/
│       ├── metrics.py         # Sharpe, CAGR, drawdown, turnover, fee drag, ...
│       └── sanitize.py         # AST allowlist validation for generated code
├── prompts/               # Phase 2: agent prompt templates
├── data/sample/            # deterministic synthetic OHLCV fixture
├── scripts/generate_sample_data.py
├── runs/                    # VersionStore output: one directory per iteration
└── tests/
```

## Why NautilusTrader

The mission calls for production-grade accuracy over ease of iteration.
NautilusTrader's backtest engine is Rust-cored and models fills, latency,
and venue-level fee mechanics the way a real execution system does, rather
than approximating fills at the bar level (as e.g. Backtrader does). The
LLM-driven agent layer is behind a pluggable interface with a deterministic
mock implementation, so the loop runs end-to-end with no API key or cost
until a real LLM client is wired in (Phase 2).

## Transaction cost model

`CompositeFeeModel` (`engine/fees.py`) charges three additive components on
every fill, all driven by `FeeConfig` (not by however the instrument object
happened to be constructed -- see the module docstring for why that
distinction matters):

1. **Exchange maker/taker fee** -- `maker_fee_bps` / `taker_fee_bps` of
   notional, selected by the fill's actual liquidity side.
2. **Broker commission** -- `fixed_commission_per_fill` (flat) or
   `variable_commission_bps` (% of notional), via `commission_mode`.
3. **Half-spread cost** -- half of `spread_bps` of notional on every fill,
   a standard basis-points approximation of crossing the bid/ask rather
   than full L1 order-book simulation.

Slippage (`prob_slippage`) and latency (`base_latency_ms` and friends) are
modeled natively by NautilusTrader's `FillModel` / `LatencyModel`.

**Hard constraint:** strategies are judged on `net_return_pct`, not
`gross_return_pct`. `BacktestMetrics.is_overchurning()` flags exactly the
case the mission calls out -- gross PnL positive, net PnL not -- for the
Judge Agent (Phase 4) to penalize.

## Versioning framework

`VersionStore` (`controller/memory.py`) is how the project satisfies "roll
back and forth between versions of simulators and results":

- Each RSI-loop iteration is written to `runs/vNNNN/` (strategy source,
  engine config, metrics, judge feedback once Phase 4 exists) and indexed
  in `runs/index.json` for programmatic lookup.
- If the working tree is a git repo, each version is also **committed and
  tagged `vNNNN`**, so the full history is browsable with plain git:
  `git log --oneline -- runs/`, `git diff v0003 v0007`,
  `git show v0004:runs/v0004/strategy.py`.
- `store.best_version("net_return_pct")` finds the best iteration so far
  (net-of-fee by default, per the hard constraint above) -- this is what
  Phase 3's loop controller will use to pick the base for iteration N+1.
- `store.rollback_to(version_id)` is **non-destructive**: it materializes a
  past version's files into `runs/current/` without touching git history or
  other versions.
- `store.save_version(..., equity_curve=result.equity_curve)` optionally
  persists the per-bar equity curve to `equity_curve.csv`, so a comparison
  can be regenerated later from stored data alone, without re-running the
  backtest.
- **Every versioned comparison produces a chart.** `store.compare_versions([...])`
  (`utils/viz.py`) overlays two or more versions' equity curves (indexed to
  100 so different capital bases/instruments are visually comparable) and
  saves a PNG to `runs/comparisons/`, committing it alongside the versions
  it compares. This is a standing rule going forward, not a one-off --
  don't hand-write a comparison summary without also calling this.

## Code sanitizer

`utils/sanitize.py` statically validates agent-generated strategy source
via AST inspection before it's ever executed: import allowlist, a blocked
set of dynamic-execution builtins (`eval`, `exec`, `__import__`, `open`,
...), and a blocked set of dunder attributes commonly used for sandbox
escapes (`__subclasses__`, `__globals__`, ...). Validated code then runs
with a stripped-down `__builtins__`.

This is a best-effort guardrail against a malfunctioning LLM output, **not
a security boundary against adversarial code** -- real isolation against a
determined attacker needs OS-level sandboxing (subprocess + resource
limits, a restricted user, or a container), which is out of scope for
Phase 1.

## Setup

```bash
uv venv --python 3.12 .venv          # NautilusTrader/numpy/pandas don't yet support 3.14
uv pip install --python .venv/bin/python -e ".[dev]"
source .venv/bin/activate

python scripts/generate_sample_data.py   # regenerate data/sample/btcusdt_1m_sample.csv
pytest tests/ -v
```

### A NautilusTrader gotcha worth knowing

NautilusTrader's Rust-side logger is a **process-global singleton**:
constructing a second `BacktestEngine` in the same process without
`bypass_logging=True` panics with `Fatal Python error: Aborted`. Since the
RSI loop runs many backtests per process (every iteration, every fee-sweep
variant), `BacktestRunner` always passes `bypass_logging=True`. Use the
returned `BacktestRunResult` DataFrames for diagnostics instead of engine
log output.

## Roadmap

- **Phase 2** -- Sub-agent swarm: Technical Analyst, Risk Management, and
  Strategy Compiler agents behind the pluggable `LLMClient` interface, with
  prompt templates in `prompts/`.
- **Phase 3** -- Recursive loop controller wiring
  `Generate -> Compile -> Sanitize -> Backtest -> Metrics -> Judge -> VersionStore -> next iteration`.
- **Phase 4** -- Judge Agent (net-of-fee evaluator + verbal reinforcement)
  and a 3-iteration verification run against the sample data confirming the
  loop detects fee drag and steers toward lower turnover / higher edge.
