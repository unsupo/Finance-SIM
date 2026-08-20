# finance-rsi

An event-driven trading simulation framework with a **Recursive
Self-Improvement (RSI) loop**: specialized sub-agents propose strategies, a
NautilusTrader-backed engine backtests them with realistic transaction
costs, a Judge Agent critiques net-of-fee performance to guide the next
iteration, and a statistical testbed checks whether any of it actually
beats buying and holding an index fund.

All five originally-planned phases are built: the simulation & execution
engine, the sub-agent swarm, the versioned metrics/memory pipeline, the
Judge Agent, and the recursive loop controller. Beyond the original plan,
the project also grew a **strategy testbed** (statistically rigorous,
multi-window, multi-strategy comparison harness) and several **genuine
self-improvement mechanisms** for the loop itself, described below.

See [`FINDINGS.md`](FINDINGS.md) for what the testbed actually found when
pointed at real market data, and [`CHANGELOG.md`](CHANGELOG.md) for a
dated history of what changed and why.

## Architecture

```
finance/
├── src/finance_rsi/
│   ├── engine/              # Simulation & execution
│   │   ├── config.py           # EngineConfig / FeeConfig / SlippageConfig / VenueConfig / TaxConfig
│   │   ├── fees.py              # CompositeFeeModel, fill/latency model builders
│   │   ├── data.py               # instrument construction, OHLCV -> Bar conversion
│   │   ├── runner.py              # BacktestRunner: the one place strategies get executed
│   │   ├── rotation.py             # RotationRunner: one capital pool, sequential instrument rotation
│   │   ├── portfolio.py             # combine_sleeves: parallel, independent-sleeve portfolios
│   │   ├── equity_recorder.py        # per-bar mark-to-market equity curve sampling
│   │   ├── buy_and_hold_strategy.py, momentum_timing_strategy.py,
│   │   │   naive_buy_low_sell_high_strategy.py, example_strategy.py
│   │   └── ...                        # hand-written baseline strategies
│   ├── data/                 # Repository pattern: point-in-time market/fundamentals data
│   │   ├── repositories.py       # FundamentalsRepository / PriceRepository / UniverseRepository ABCs
│   │   ├── sec_edgar.py            # SEC EDGAR XBRL + "frames" API -- survivorship-bias-free universes
│   │   └── yahoo.py                 # Yahoo Finance OHLCV, disk-cached
│   ├── selection/             # Strategy pattern: pluggable stock-ranking methodology
│   │   ├── ranking.py             # RankingStrategy ABC, ValueQualityRankingStrategy
│   │   ├── selector.py             # TopPickSelector: composes repos + ranking strategy
│   │   └── cross_sectional.py       # CrossSectionalPickTester: tests the ranking methodology itself
│   ├── testbed/                # The strategy comparison harness (see below)
│   │   ├── window.py               # TimeWindow (horizon computed from span, not hardcoded)
│   │   ├── adapters.py              # StrategyAdapter ABC + one adapter per strategy type
│   │   ├── matrix.py                 # StrategyTestBed: runs every strategy x every window
│   │   ├── scoring.py                  # composite risk-adjusted ranking
│   │   └── robustness.py                # significance testing, coin-flip/confidence-adjusted ranking
│   ├── agents/                 # The RSI loop's sub-agents
│   │   ├── client.py               # pluggable LLMClient (Mock / Gemini / OpenAI / local "agy" CLI)
│   │   ├── compiler.py              # LLM-output -> sanitized source -> compiled Strategy classes
│   │   └── swarm.py                  # TechnicalAnalyst / RiskManager / StrategyCompiler / Judge agents
│   ├── controller/
│   │   ├── loop.py                 # RsiLoopController: orchestrates one recursive-improvement step
│   │   └── memory.py                 # VersionStore: versioned, git-tagged run history
│   └── utils/
│       ├── metrics.py               # Sharpe, Sortino, CAGR, drawdown(+duration), turnover, alpha/beta/tracking-error
│       ├── statistics.py             # binomial + continuous (magnitude-aware) significance tests
│       ├── taxes.py                   # US capital-gains tax liability + after-tax equity curve
│       ├── sanitize.py                 # AST allowlist validation for generated code
│       └── viz.py                       # chart generation (every versioned comparison produces one)
├── prompts/                  # Agent prompt templates + the loop's accumulating self-knowledge
│   ├── technical_analyst.txt, risk_manager.txt, strategy_compiler.txt,
│   │   judge.txt, judge_synthesizer.txt      # hand-written, static instructions
│   ├── nautilus_trader_guide.md               # auto-appended: API-usage rules learned from real failures
│   ├── strategy_lessons.md                     # auto-appended: cross-iteration strategy-design lessons
│   └── capability_requests.md                   # auto-appended: capabilities the loop wanted but didn't have (human-reviewed, never auto-granted)
├── scripts/
│   ├── rank_strategies.py     # THE command: ranks every strategy on real market data (see below)
│   ├── run_rounds.py           # drives the RSI loop for N iterations against synthetic data
│   └── fetch_yahoo_ohlcv.py, fetch_sec_fundamentals.py, generate_sample_data.py, ...
├── data/sample/                # deterministic synthetic + cached real OHLCV fixtures
├── runs/                         # VersionStore output: one directory per iteration, git-tagged
└── tests/                          # 146 tests, one file per module above
```

## Why NautilusTrader

The mission calls for production-grade accuracy over ease of iteration.
NautilusTrader's backtest engine is Rust-cored and models fills, latency,
and venue-level fee mechanics the way a real execution system does, rather
than approximating fills at the bar level (as e.g. Backtrader does). The
LLM-driven agent layer is behind a pluggable `LLMClient` interface with a
deterministic mock implementation, so the loop runs end-to-end with no API
key or cost until a real client is configured (Gemini, OpenAI, or a local
`agy` CLI wrapper -- see `agents/client.py`).

## Running in Docker

No local `.venv`/Python setup needed -- `docker compose build` builds a
single general-purpose image (`Dockerfile`) with the package installed
editable, then:

```
UID=$(id -u) GID=$(id -g) docker compose run --rm rsi-loop           # scripts/run_rounds.py
UID=$(id -u) GID=$(id -g) docker compose run --rm rank-strategies    # scripts/rank_strategies.py
```

Both services bind-mount the repo into the container and run as your host
UID/GID, so results land in the real `runs/` dir owned by you, using your
`~/.gitconfig` identity (mounted read-only) for any git operations --
identical to running the scripts locally. `rank-strategies` uses the
default `VersionStore()` (`use_git=True`), so its runs are committed and
tagged automatically, same as it's always done outside Docker. `rsi-loop`
(`scripts/run_rounds.py`) constructs its own `VersionStore(...,
use_git=False)`, so -- in Docker or not -- it writes `runs/vNNNN/` output
without committing; commit it yourself if you want the iteration in
history. No LLM API keys are wired in by default, so the RSI loop falls
back to the deterministic `MockLLMClient`; add `GEMINI_API_KEY`/
`OPENAI_API_KEY` to the `environment:` block in `docker-compose.yml` (or
pass `--env-file`) to use a real one. Any other script or `pytest` can be
run through the same image, e.g. `docker compose run --rm rsi-loop pytest`.

## The strategy testbed

`python3 scripts/rank_strategies.py` is the single command that answers
"which of these strategies is actually best, and how confident should I
be." It runs every registered strategy (Buy&Hold an index fund,
tax-aware Mean-Reversion, Meb Faber-style Momentum timing, a
survivorship-bias-free 5-sector Diversified Rotation) across ten real
market-data windows spanning 2011-2026 (1y/2y/5y/10y/15y), then:

- **Composite ranking**: post-tax CAGR + max drawdown, normalized within
  each window and blended across horizons (`testbed/scoring.py`).
- **Robustness testing**: identifies the maximal set of *genuinely
  independent* (non-overlapping) windows via weighted interval scheduling
  -- 10 correlated windows are not 10 independent data points -- and runs
  a continuous, magnitude-aware significance test (not a coarse sign-only
  binomial test) on both raw return and beta-adjusted alpha
  (`testbed/robustness.py`, `utils/statistics.py`).
- **Cross-sectional pick testing**: tests the *ranking methodology itself*
  -- did each individual sector-year pick beat its own peer candidates'
  forward return -- across ~75 trials instead of ~3, decoupled from
  portfolio-level market-regime luck (`selection/cross_sectional.py`).
- **One holistic number**: `testbed/robustness.py`'s
  `confidence_adjusted_ranking` shrinks each strategy's composite score
  toward the benchmark's own score by (1 - statistical confidence), then
  applies a small, capped practicality penalty for trade count/turnover
  above the benchmark's -- so an unproven "edge" that also demands 30-100x
  more trading than buy-and-hold doesn't win a tie for free.
- Parallelized: `ProcessPoolExecutor` for the backtest matrix (NautilusTrader's
  Rust logger is a process-global singleton, so this needs process
  isolation, not threads), `ThreadPoolExecutor` for the cross-sectional
  test's network-bound candidate-price prefetch. Yahoo OHLCV is disk-cached
  (24h TTL, atomic write-then-rename to survive concurrent workers); SEC
  EDGAR data is cached indefinitely (filings are immutable once filed).

See [`FINDINGS.md`](FINDINGS.md) for the actual result.

## The RSI loop's self-improvement mechanisms

`RsiLoopController.step()` (`controller/loop.py`) does more than generate
a new strategy each call:

- **Compile-and-smoke-test retry loop**: a compiled strategy is run
  against 500 bars of synthetic data *before* the real backtest --
  catches runtime-only bugs (e.g. `None.as_decimal()` on an unset
  instrument field) that only surface once `on_bar()` actually executes,
  in seconds instead of after committing to a possibly multi-window,
  multi-minute real backtest. Up to 3 attempts, each fed the previous
  error as feedback.
- **`nautilus_trader_guide.md`**: every compile/runtime failure triggers
  an LLM call that distills a precise, reusable API-usage rule and
  appends it -- the compiler agent re-reads the file fresh on every call.
- **`strategy_lessons.md`**: every *successful* step distills a durable,
  general lesson about strategy *design* (not syntax) from that
  iteration's judge critique, so a lesson from several iterations ago
  doesn't vanish just because it's no longer the immediate parent's
  critique.
- **`capability_requests.md`**: if a critique implies the strategy needed
  an indicator/data source it didn't have access to, that's logged for a
  human to review -- **never auto-granted**. Expanding what the loop can
  touch (e.g. wiring in fundamentals or sentiment data) is a real
  engineering decision (is it point-in-time correct, does querying it
  mid-backtest risk lookahead bias), not something safe to let an LLM
  grant itself.
- **Hill-climbing, not drift**: `step()` builds on the best-scoring prior
  *real* iteration (by net-of-fee return), not just the most recently
  generated one -- a linear walk has no way to notice or recover from
  several iterations in a row getting worse.
- **Invariant, enforced and tested**: a version is only ever declared in
  `VersionStore` once a proposal compiles, passes the smoke test, *and*
  produces a real backtest result. Every failure path re-raises before
  reaching `save_version()` -- verified directly, not just by inspection.

**Deliberately not built**: the loop cannot modify its own source code
(`finance_rsi`'s own Python), only sandboxed trading-strategy code via
`utils/sanitize.py`'s AST allowlist. Letting an LLM edit its own
control/safety logic unsupervised is a categorically different, much
higher-risk capability than generating sandboxed strategy code -- it isn't
built here without an explicit decision to accept that risk.

## Transaction cost model

`CompositeFeeModel` (`engine/fees.py`) charges five components on every fill, all driven by `FeeConfig` (not by how the instrument object happened to be constructed):

1. **Exchange maker/taker fee** -- `maker_fee_bps` / `taker_fee_bps` of notional, selected by the fill's actual liquidity side.
2. **Broker commission** -- `fixed_commission_per_fill` (flat) or `variable_commission_bps` (% of notional), via `commission_mode`.
3. **Half-spread cost** -- half of `spread_bps` of notional on every fill.
4. **Dynamic volatility-scaled spread** -- when `spread_volatility_multiplier > 0`, the spread cost scales dynamically based on the rolling historical price volatility of the instrument.
5. **Size-based market impact** -- when `market_impact_coef > 0`, trades incur an additional fee proportional to the filled quantity to simulate walking the order book:
   $$\text{impact\_cost} = \text{notional} \times (\text{market\_impact\_coef} \times \text{quantity}) / 10000$$

Slippage (`prob_slippage`) and latency (`base_latency_ms` and friends) are modeled natively by NautilusTrader's `FillModel` / `LatencyModel`.

**Hard constraint:** strategies are judged on `net_return_pct`, not `gross_return_pct`. `BacktestMetrics.is_overchurning()` flags exactly the case where gross PnL was positive but net PnL was not.

## Financing & Interest model

- **Daily borrow cost**: when `daily_borrow_rate_bps > 0` under `VenueConfig`, short and leveraged positions accrue financing fees daily. These fees are dynamically subtracted from the daily equity curve, which automatically adjust CAGR, maximum drawdown, and Sharpe ratio.
- **Risk-free adjusted Sharpe**: when `risk_free_rate > 0` under `VenueConfig`, the Sharpe ratio calculation nets out the daily equivalent of the annualized risk-free rate from the daily returns.

## Tax model

`calculate_tax_liability` (`utils/taxes.py`) computes US-style federal capital gains tax liability from `positions_report`, applied via `compute_metrics(..., taxes=TaxConfig(...))` -> `BacktestMetrics.tax_liability` / `post_tax_return_pct`. Only *realized* gains are taxed, so an open buy-and-hold position owes nothing.

- **Short-term vs. long-term**: positions held <= 365 days are taxed at `short_term_rate` (ordinary-income proxy); held > 365 days at the preferential `long_term_rate`.
- **Proportional wash-sale rule**: a loss is disallowed if the same instrument was repurchased within `wash_sale_window_days`. If the replacement position's quantity is smaller than the loss quantity, the loss is disallowed **proportionally** (upgraded from binary all-or-nothing). The disallowed amount is deferred into the replacement position's cost basis.
- **Schedule-D-style netting & carryforward**: short-term and long-term gains/losses are netted separately per tax year, cross-offset when one category is a loss, up to $3,000/year of net capital loss offsets ordinary income, and the rest carries forward.
- **Granularity**: built from `positions_report`, which is NautilusTrader's own *position*-level view -- same-direction fills into one position are blended into a single weighted-average entry price/date.
- **`after_tax_equity_curve`**: steps the pretax equity curve down at each tax-year boundary by the *cumulative* tax owed through that year -- assigns the running deduction rather than accumulating it, a real bug (understated after-tax equity ~2x) found and fixed during this project.
- **Scope**: federal only -- no state tax, NIIT, AMT, qualified-dividend treatment, or Section 1256 60/40 contracts. `TaxConfig.account_type` (`TAXABLE`/`ROTH_IRA`/`TRADITIONAL_IRA`) short-circuits to $0 tax for the latter two (exact for Roth, an intentional simplification for Traditional, which ignores the deferred withdrawal-time bill).

## Versioning framework

`VersionStore` (`controller/memory.py`) is how the project satisfies "roll
back and forth between versions of simulators and results":

- Each iteration -- whether from the RSI loop or the testbed -- is written
  to `runs/vNNNN/` (strategy source, engine config, metrics, judge feedback)
  and indexed in `runs/index.json` for programmatic lookup.
- If the working tree is a git repo, each version is also **committed and
  tagged `vNNNN`**, so the full history is browsable with plain git:
  `git log --oneline -- runs/`, `git diff v0003 v0007`,
  `git show v0004:runs/v0004/strategy.py`.
- `store.best_version("net_return_pct")` finds the best iteration so far
  (net-of-fee by default, per the hard constraint above) -- this is what
  `RsiLoopController.step()`'s hill-climbing uses to pick the base for
  iteration N+1.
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
  `StrategyTestBed` calls it automatically, once per window.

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
limits, a restricted user, or a container), which is out of scope here.

## Setup

```bash
uv venv --python 3.12 .venv          # NautilusTrader/numpy/pandas don't yet support 3.14
uv pip install --python .venv/bin/python -e ".[dev]"
source .venv/bin/activate

pytest tests/ -v                          # 146 tests
python3 scripts/rank_strategies.py         # the real-data testbed (network required)
python3 scripts/run_rounds.py               # the RSI loop against synthetic data (LLM client required, falls back to a Mock)
```

### A NautilusTrader gotcha worth knowing

NautilusTrader's Rust-side logger is a **process-global singleton**:
constructing a second `BacktestEngine` in the same process without
`bypass_logging=True` panics with `Fatal Python error: Aborted`. Since the
RSI loop and testbed run many backtests per process, `BacktestRunner`
always passes `bypass_logging=True`. Use the returned `BacktestRunResult`
DataFrames for diagnostics instead of engine log output. `StrategyTestBed(...,
max_workers>1)` sidesteps this differently -- real OS process isolation via
`ProcessPoolExecutor`, verified directly to pickle cleanly including
NautilusTrader's Rust-backed `Instrument`/`BacktestResult` objects.
