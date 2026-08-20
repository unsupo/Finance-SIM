# Changelog

All notable changes to this project will be documented in this file.

## [2026-08-20] - Observed: `gemma-abliterated:32k` stalls the loop for hours; stopped pending a model change

### Known issue (unresolved -- container manually stopped, not a code fix)
After the previous day's fixes shipped and the loop ran genuinely unattended
overnight on the `finance-rsi` LXC, it produced **zero** new versions across
**~10 hours** and **3+ full 5-round batches** (15+ consecutive round
failures) -- `v0879` remained the latest commit the entire time. Every
safety mechanism from the prior entry worked exactly as designed throughout
(no crashes, 0 unexpected container restarts, every failed round cleanly
skipped, `restart: unless-stopped` correctly cycling into fresh batches) --
this is a **model-capability/latency problem**, not an infrastructure bug:

- **`gemma-abliterated:32k` is actually a 25.8B parameter model** (`ollama
  ps` / `/api/ps` reports `parameter_size: "25.8B"`, `context_length: 65536`),
  much larger than its `:32k` tag suggests, fully loaded in VRAM (17.5GB) on
  a single-GPU Ollama host. Some generations legitimately took 15+ minutes;
  several hit `ClaudeCLILLMClient`'s 900s timeout outright (both as isolated
  compile-attempt failures and, at least once, exhausting
  `RetryingLLMClient`'s own 3-attempt budget, propagating up as `Round N
  failed and was skipped: LLM call failed after 3 attempts` -- confirming
  the round-skip safety net generalizes beyond just compiler errors).
- **The failure pattern was deterministic, not random bad luck**: with
  `run_rounds.py`'s hardcoded `last_version = "v0812"` starting parent and a
  guide file that had already stabilized, three consecutive 5-round batches
  reproduced the *exact same sequence* of errors and guide-duplicate hits
  each time. This is why the loop was manually stopped rather than left
  running -- more batches on their own were not going to break the cycle.
- Ollama itself was confirmed healthy throughout (sub-100ms API pings), and
  the LXC had ample headroom (826MB/8GB RAM used, load average ~0.37) --
  ruled out as the bottleneck early.

**Recommended next step, not yet tried**: switch `CLAUDE_RSI_CLI_ALIAS` from
`claude-abliterated` to `claude-coder` (`qwen-coder:32k` -- coder-tuned,
likely smaller and more syntax-reliable than a general-purpose 25.8B model)
via `docker-compose.yml`/`RSI_COMPILE_SAMPLES_PER_ATTEMPT`'s sibling env var,
and see whether both speed and compile success rate improve. Deliberately
not made unilaterally: `claude-abliterated` (decensored) was this session's
explicit, repeated choice from the start, not an incidental default --
swapping it is a call for whoever resumes this, not something to change
silently.

**Current state**: `rsi-loop` stopped via `docker compose stop` (not
`down`, not deleted) -- the LXC, its git repo, and everything already
pushed to `github.com/unsupo/Finance-RSI` are untouched and idle. Resume
with `ssh root@192.168.1.140 "cd /opt/finance-rsi && docker compose up -d
rsi-loop"`, or via `ansible-playbook -i inventory.ini
deploy_finance_rsi.yml` from `~/dev/homelab/infra/ansible` if resuming with
a code/config change (e.g. the model swap above) rather than as-is.

## [2026-08-19] - Compiler Self-Correction Overhaul, Durable Run History on GitHub

### Changed (raising the LLM strategy-compiler's actual compile success rate)
Two rounds of research into proven techniques for LLM code self-correction
(external-feedback retry loops are evidence-backed; intrinsic self-doubt
without new information often isn't -- see [arxiv 2406.01297](https://arxiv.org/html/2406.01297v3))
turned into four changes to `RsiLoopController.step()`'s compile/smoke-test
retry loop (`src/finance_rsi/controller/loop.py`):
- **`max_compile_retries`: 3 -> 8.** [arxiv 2604.10508](https://arxiv.org/pdf/2604.10508)
  found smaller models need ~8-10 attempts to approach the success ceiling
  70B+ models hit in 3-5, with gains dropping off past ~8. This pipeline
  runs local Ollama-hosted models well below that tier -- 3 was never tuned
  for the model class actually in use.
- **Best-of-N sampling per attempt, now configurable (`RSI_COMPILE_SAMPLES_PER_ATTEMPT`,
  default 1).** Each retry attempt can fire N independent compiler
  candidates concurrently (`_evaluate_compiled_candidate`,
  `ThreadPoolExecutor`) and take the first that compiles and passes the
  smoke test, instead of committing to one candidate per attempt -- real,
  well-evidenced effect in general (Codex pass@1 28.8% vs pass@100 70.2%).
  Shipped defaulting to N=3, then reverted to N=1 (sequential) after live
  observation on the actual production deployment: this pipeline's Ollama
  backend is single-GPU and serializes model calls regardless of how many
  are fired concurrently, so N>1 candidates don't parallelize generation,
  they queue behind each other -- and that queuing was observed pushing a
  candidate's wait past `ClaudeCLILLMClient`'s 600s subprocess timeout,
  causing an outright failure/retry a sequential call wouldn't have hit.
  Net slower on this hardware, not faster. Exposed as an env var
  (`RsiLoopController.compile_samples_per_attempt`, threaded through
  `run_rounds.py` and `docker-compose.yml`) rather than hardcoded either
  way, since the right value depends on whether the LLM backend actually
  serves concurrent requests in parallel (multiple GPUs, `OLLAMA_NUM_PARALLEL>1`),
  which this code has no way to know.
- **Correction: switching to N=1 didn't fully fix the timeouts -- the real
  cause was prompt size, not concurrency.** A 600s timeout still hit with
  sequential (N=1) execution. Pulled the actual in-flight prompt off the
  LXC and found `_update_guide_with_failure`'s duplicate-check call (added
  earlier the same day, see the dedup entry below) sends the *entire*
  current guide file plus the full failed strategy source plus the error
  into one LLM call, on every failed attempt -- at the (then) 40-entry cap,
  large enough on its own to approach a local model's practical ceiling,
  independent of any concurrency. Raising `max_compile_retries` to 8 made
  this worse simply by giving that expensive call up to 8 chances to fire
  per round instead of 3. Fixed at the actual source: `_GUIDE_MAX_ENTRIES`
  40 -> 20 (directly shrinks the recurring prompt, and helps "Lost in the
  Middle" recall too), and `ClaudeCLILLMClient`'s default timeout 600 -> 900
  (genuinely slow, large-prompt generation on a local model shouldn't be
  killed as if it were hung).
- **Verified BAD->GOOD examples, not just prose rules.** When a retry
  succeeds after a prior failure in the same round, the exact failed source
  and the exact fix that then compiled and passed are recorded to a new
  `prompts/nautilus_trader_examples.md` (`_record_before_after_example`),
  injected into the compiler prompt alongside the existing prose guide.
  Few-shot research consistently finds concrete corrected examples
  outperform natural-language instructions for code correctness -- unlike
  `nautilus_trader_guide.md`'s bullets, every entry here is something that
  demonstrably worked, not a guess.
- **Real API signatures, introspected live.** New
  `src/finance_rsi/agents/nautilus_api_reference.py` builds a reference of
  every `nautilus_trader.indicators` class's real constructor signature
  (extracted from the Cython docstring convention -- `inspect.signature()`
  on a Cython `__init__` just returns the useless
  `(self, /, *args, **kwargs)`) and real `update_raw()` signature, injected
  into the compiler prompt. Directly targets the exact failure class
  observed live (`AverageTrueRange.update_raw()` called with the wrong
  argument count) -- research finds retrieval-grounded API signatures give
  the largest gains for exactly this kind of low-frequency, underrepresented
  API. Computed fresh every call (not cached to a file) so it can never
  drift from whichever `nautilus_trader` version is actually installed.

Explicitly **not** implemented, with reasons: grammar-constrained decoding
(Ollama only exposes JSON-schema structured output, not general Python
grammar, and wouldn't catch the equally-common `AttributeError`/wrong-arg
failures anyway); temperature scheduling between attempts (the `claude` CLI
`ClaudeCLILLMClient` shells out to has no `--temperature` flag -- would
require bypassing the CLI wrapper entirely). Also worth sitting with: real
evidence exists ([arxiv 2607.26117](https://arxiv.org/html/2607.26117), ICLR
2024) that for *small* models specifically, blind resampling can outperform
informed self-repair -- everything above makes this pipeline's self-repair
mechanism better at what it does, but whether self-repair itself is the
right strategy for this model tier is still an open, unverified question.

### Added
- **`prompts/nautilus_trader_guide.md`, `strategy_lessons.md`, and the new
  `nautilus_trader_examples.md` are now recency-capped** (40/25/4 entries
  respectively) after every append, oldest dropped first. Directly counters
  ["Lost in the Middle"](https://cs.stanford.edu/~nfliu/papers/lost-in-the-middle.arxiv2023.pdf) --
  content buried in a long context gets recalled up to 30% worse than
  content at the start/end, and these files were otherwise going to grow
  forever on a loop meant to run indefinitely. Full history isn't lost --
  every append still lands in the git commits `VersionStore` makes (see
  below), just trimmed from the live prompt.
- **Guide/lesson duplicate prevention.** `_update_guide_with_failure` and
  `_extract_and_persist_strategy_lesson` now pass the existing file content
  into the same LLM call that drafts a new entry and ask it to recognize
  when the underlying mistake/tendency is already covered (`DUPLICATE`/
  `NONE`) instead of a plain string/embedding similarity check -- the
  duplicates actually observed were lexically unrelated (three guide
  entries for three different misspellings of `nautilus_trader`) but
  semantically identical, which similarity scoring wouldn't have caught.
- **`run_rounds.py` no longer dies when one round can't produce a
  compilable strategy.** `controller.step()` still raises past its retry
  budget; `run_rounds.py`'s iteration loop now catches that, logs it, and
  moves to the next round instead of letting the exception kill the whole
  process. Found live: the first unattended run on the production LXC died
  after 12 minutes with zero completed rounds, on a real bug in
  LLM-generated code. `docker-compose.yml`'s `rsi-loop` also gained
  `restart: unless-stopped` as a second line of defense, and so the loop
  runs continuously rather than as a one-shot 5-round batch.
- **Run history is durable and off-box again.** `VersionStore`
  (`controller/memory.py`) already had a git-commit-per-version mechanism;
  it was silently disabled (`use_git=False` in `run_rounds.py`) for
  everything from `v0626` onward -- 240+ versions existed only as
  uncommitted files. Re-enabled, and `_git_commit_version` now also stages
  the runtime-mutated prompt files (guide/lessons/examples) alongside each
  version, and pushes to `origin` if one is configured
  (`_git_push_if_remote_configured`, best-effort -- a push failure logs and
  is swallowed rather than breaking the loop, since local commit/tag is the
  actual durability guarantee). Wired to a private GitHub repo
  (`github.com/unsupo/Finance-RSI`) via a credential-store PAT, git-init'd
  directly on the `finance-rsi` LXC (independent of this Mac's local
  `finance` repo, which already has its own uncommitted drift). Required
  fixing a real bug in the deploy process itself: the ansible sync task's
  `delete: yes` push from this dev machine would otherwise wipe out
  everything the container generates on the LXC between deploys -- `runs/`
  and the three runtime-mutated prompt `.md` files are now excluded from
  that sync entirely; the LXC owns that state now, code deploys must never
  touch it. Also needed: `safe.directory` entries for both the host path
  (`/opt/finance-rsi`) and the container's view of it (`/app`, since
  they're the same bind-mounted directory but git's ownership check runs
  against whichever UID is asking); `.git` and `.git-credentials` chowned
  to the container's runtime UID (`501`, matching the rest of the
  rsync'd tree) since they were created as root over SSH but the container
  runs unprivileged; and a `~/.git-credentials:/home/appuser/.git-credentials:ro`
  mount alongside the existing `~/.gitconfig` one, since `$HOME` differs
  between the host (`/root`) and the container (`/home/appuser`) and only
  the gitconfig was being shared before.

## [2026-08-19] - Containerized `ClaudeCLILLMClient`, Dropped Shell Alias Indirection

### Fixed
- **`ClaudeCLILLMClient` (`src/finance_rsi/agents/client.py`) no longer shells
  out to `zsh -ic <alias>`.** Interactive zsh startup tries to seize the
  controlling terminal for job control; when this ran as a background
  subprocess of an agent's own tool-runner (not the terminal's foreground
  process group), that seizure attempt sent SIGTTIN to the *entire* calling
  process group -- observed live as an `agy` session getting suspended
  mid-RSI-loop, then repeated suspend/resume fighting over the pty leaving it
  in a broken state (`EIO` on every subsequent read, killing `agy` itself).
  The client now calls the `claude` binary directly via argv, building the
  same `ANTHROPIC_BASE_URL`/`ANTHROPIC_AUTH_TOKEN` env vars the `~/.zshrc`
  aliases (`claude-gemma`/`claude-abliterated`/etc., mirrored in the new
  `ALIAS_MODELS` map) used to set -- no shell, no tty, no `~/.zshrc`
  dependency. Also removes the shell-injection surface entirely rather than
  just mitigating it, since a plain argv list is never re-parsed.
- **Added `--bare` + a non-empty `ANTHROPIC_API_KEY`.** Even with the base-URL
  override, Claude Code separately gates on being logged into a real
  Anthropic account (OAuth/keychain) -- invisible on a dev machine with a
  cached login, but a hard failure (`Not logged in`) in a fresh container
  with neither. `--bare` (`CLAUDE_CODE_SIMPLE=1`) forces auth to come
  strictly from `ANTHROPIC_API_KEY`/`apiKeyHelper`, skipping the OAuth/keychain
  check; the key's actual value is irrelevant since only `ANTHROPIC_AUTH_TOKEN`
  is checked by the Ollama-facing endpoint. Verified end-to-end against a real
  containerized run (`docker compose run rsi-loop claude --bare --model
  gemma-abliterated:32k -p "..."` returned a real completion from the local
  Ollama host).

### Added
- **Docker support for running the RSI loop headless** (e.g. as a container
  on a Proxmox LXC, the original motivation for this change): `Dockerfile`
  now installs the Claude Code CLI itself (official install script, into
  `/home/appuser/.local/bin`); `docker-compose.yml`'s `rsi-loop` service
  gained `LOCALAI_HOST` (defaults to the LAN Ollama host) and
  `CLAUDE_RSI_CLI_ALIAS` (defaults to `claude-abliterated`), both overridable.
  Deployed live to a new `finance-rsi` LXC (192.168.1.140, homelab IaC in
  `~/dev/homelab/infra/{terraform,ansible}`) -- see that repo's own history
  for the Docker-in-LXC AppArmor/keyctl fix that was needed to get a
  container to start at all there, and [`CLAUDE.md`](CLAUDE.md) for the
  operational summary of both.

### Fixed (found during the first live unattended run on that LXC)
- **One round exhausting its compile-retry budget was killing the entire
  process.** `RsiLoopController.step()` (`src/finance_rsi/controller/loop.py`)
  already retries a failed strategy compile/smoke-test up to 3 times, but
  raises past the final failure rather than swallowing it -- and
  `scripts/run_rounds.py`'s iteration loop had no `try`/`except` around the
  `controller.step()` call, so that raise propagated all the way up and
  killed the container. Observed live: the very first unattended run died
  after 12 minutes with zero completed rounds, on a real bug in
  LLM-generated code (`AverageTrueRange.update_raw()` called with the
  wrong argument count). `run_rounds.py` now catches, logs, and skips a
  round that fails this way instead of ending the run; `docker-compose.yml`
  also gained `restart: unless-stopped` on `rsi-loop` as a second line of
  defense against whatever this doesn't catch, and to keep the loop running
  continuously rather than as a one-shot 5-round batch.
- **`prompts/nautilus_trader_guide.md` and `prompts/strategy_lessons.md`
  were accumulating duplicate rules under different wording** -- e.g. three
  separate guide entries all saying "don't typo the `nautilus_trader`
  package name," each keyed to a different specific misspelling the LLM
  happened to generate (`nautulum_trader`, `naututils_trader`,
  `nautlstr_trget`). A plain string/embedding similarity check wouldn't
  catch these (the literal text barely overlaps); `_update_guide_with_failure`
  and `_extract_and_persist_strategy_lesson` now pass the existing file's
  content to the same LLM call that drafts the new rule and ask it to
  recognize when the underlying mistake is already covered, responding
  `DUPLICATE`/`NONE` instead of appending a near-duplicate. Both files'
  existing accumulated duplicates are left as-is (not retroactively
  cleaned up) -- this only stops new ones from being added.

## [2026-08-02] - Strategy Testbed, Statistical Rigor & RSI Self-Improvement

### Added
- **Strategy testbed** (`src/finance_rsi/testbed/`): a single command,
  [`scripts/rank_strategies.py`](file:///Users/jonathanarndt/dev/finance/scripts/rank_strategies.py),
  runs every strategy against every time window through one harness and
  produces a ranked, risk-adjusted, post-tax comparison — replacing
  one-off comparison scripts. Built with Repository ([`data/`](file:///Users/jonathanarndt/dev/finance/src/finance_rsi/data)),
  Strategy (`RankingStrategy`), and Adapter (`StrategyAdapter` and its
  concrete `BuyAndHoldAdapter` / `NaiveMeanReversionAdapter` /
  `MomentumTimingAdapter` / `SectorRotationAdapter` / `AgentGeneratedStrategyAdapter`)
  patterns in [`testbed/adapters.py`](file:///Users/jonathanarndt/dev/finance/src/finance_rsi/testbed/adapters.py)
  and [`testbed/matrix.py`](file:///Users/jonathanarndt/dev/finance/src/finance_rsi/testbed/matrix.py).
  Findings from the current run are written up in [`FINDINGS.md`](file:///Users/jonathanarndt/dev/finance/FINDINGS.md).
- **Statistical rigor for the ranking** (`src/finance_rsi/testbed/robustness.py`,
  `src/finance_rsi/utils/statistics.py`): independent-window detection via
  weighted interval scheduling (`independent_subset`) so overlapping windows
  don't get double-counted as separate evidence; a magnitude-aware continuous
  effect test (`continuous_effect_p_value`) alongside the sign-only binomial
  test, since the binomial test is nearly degenerate at n=3 independent
  windows; a confidence-adjusted "holistic" score
  (`confidence_adjusted_ranking`) that shrinks a strategy's composite score
  toward the benchmark's own score by `(1 - confidence)`, where confidence
  requires *both* a raw-return lens and a beta-adjusted-alpha lens to agree
  a real effect exists; and a capped practicality penalty blending
  normalized turnover-rate and trade-count gaps above the benchmark.
- **Cross-sectional pick tester** (`src/finance_rsi/selection/cross_sectional.py`):
  tests whether a ranking methodology's #1 pick beats its own peer
  candidates' forward return at every individual (sector, rebalance-date)
  decision (~75 trials), decoupled from portfolio-level market-regime luck
  that limits portfolio backtests to ~3 independent trials.
- **Sortino ratio and max-drawdown-duration** added to `BacktestMetrics`
  ([`utils/metrics.py`](file:///Users/jonathanarndt/dev/finance/src/finance_rsi/utils/metrics.py)),
  plus `BenchmarkRelativeMetrics` (beta, alpha, tracking error, alpha
  significance) for beta-adjusted comparisons against a benchmark.
- **RSI loop self-improvement mechanisms** (`src/finance_rsi/controller/loop.py`):
  a compile-and-smoke-test retry loop (`max_compile_retries=3`) that runs a
  real, throwaway backtest on generated strategy code before it's ever
  considered for versioning — enforces the invariant that **a new version is
  only declared when the strategy actually compiles and produces a result
  in the test harness**; hill-climbing (`_best_prior_iteration_version_id`)
  so the next iteration builds on the best-scoring prior version instead of
  just the most recent one; `prompts/nautilus_trader_guide.md` (API-syntax
  lessons auto-distilled from real compile/runtime failures),
  `prompts/strategy_lessons.md` (cross-iteration strategy-*design* lessons
  distilled from every successful step's judge feedback, fed back into the
  next iteration's analyst prompt), and `prompts/capability_requests.md`
  (judge-identified capability gaps, logged for human review — never
  auto-granted).
- Parallelism: `ProcessPoolExecutor` for NautilusTrader backtests in the
  testbed (the Rust logger is a process-global singleton, ruling out
  threads) and `ThreadPoolExecutor` for network-bound price prefetching;
  an atomic-write disk cache with TTL for Yahoo Finance data
  ([`data/yahoo.py`](file:///Users/jonathanarndt/dev/finance/src/finance_rsi/data/yahoo.py)).
- `README.md` rewritten to document the testbed, the statistical rigor
  behind its ranking, and the RSI loop's self-improvement mechanisms.

### Fixed
- **Sector Rotation churned needlessly on repeated picks**: when the same
  stock was ranked #1 in a sector across consecutive rebalance dates (e.g.
  NVDA in Technology, 2019-2021), the runner sold and immediately rebought
  it, realizing unnecessary tax and inflating trade count/turnover. Fixed
  with `_merge_consecutive_same_ticker_legs`
  ([`engine/rotation.py`](file:///Users/jonathanarndt/dev/finance/src/finance_rsi/engine/rotation.py)).
  Verified on the real 2016-2026 window: trade count 44→32, turnover
  49.92x→29.57x, and post-tax CAGR actually *improved* 18.53%→19.82%.
- **`min_quantity`/`min_price` defaulted to `None`** on every instrument
  built by this project's own factories, causing recurring
  `AttributeError: 'NoneType' object has no attribute 'as_decimal'` crashes
  in agent-generated strategies that kept getting patched one call site at
  a time in `nautilus_trader_guide.md` instead of fixed at the source.
  Fixed in `make_instrument`/`make_equity_instrument`
  ([`engine/data.py`](file:///Users/jonathanarndt/dev/finance/src/finance_rsi/engine/data.py));
  confirmed via NautilusTrader's own source that `Equity.min_price` is
  hardcoded `None` internally and cannot be fixed at this layer, so that
  one field intentionally stays `None`.
- **Concurrent writers corrupted the Yahoo Finance disk cache**
  (`pandas.errors.ParserError: Expected 6 fields in line 79, saw 10`),
  found via a real crashed run. Fixed with atomic temp-file-then-`os.replace`
  writes in `YahooFinancePriceRepository`.
- **The RSI loop's technical analyst never saw the prior iteration's actual
  code**, only the judge's critique text (`parent_source` was computed but
  never used). Fixed by threading `previous_code` through to
  `TechnicalAnalystAgent`, with a guard against leaking a testbed-stub
  placeholder as if it were real strategy code.
- **A naive "maximize window count" greedy for independent-window
  selection** preferred two noisy 1-year windows plus one 5-year window
  (leaving a 6-year gap) over three 5-year windows that tile the full
  15-year span with zero gaps. Fixed by switching to weighted interval
  scheduling that maximizes total covered duration instead of window count.

## [2026-08-01] - Simulator Realism Audit & Fixes

### Added
- Created this `CHANGELOG.md` to track simulation modifications.
- Added detailed unit tests in [`test_taxes.py`](file:///Users/jonathanarndt/dev/finance/tests/test_taxes.py) to assert wash-sale loss deferrals (for open replacement positions) and basis adjustments realization (for closed replacement positions).

### Fixed
- **Equity Curve Recording**: Fixed a critical calculation bug in [`equity_recorder.py`](file:///Users/jonathanarndt/dev/finance/src/finance_rsi/engine/equity_recorder.py) where custom cash + exposure sums were double-counting exposures, misvaluing short positions, and causing unit mismatch errors in CASH accounts. Migrated completely to NautilusTrader's built-in `Portfolio.equity` method.
- **Uniform Spread Application**: Corrected `CompositeFeeModel` in [`fees.py`](file:///Users/jonathanarndt/dev/finance/src/finance_rsi/engine/fees.py) to charge the half-spread cost uniformly on all fills (both resting maker and aggressive taker fills), matching the documentation in the engine configuration.
- **US Capital Gains Tax Realism**: Redesigned wash-sale loss calculations in [`taxes.py`](file:///Users/jonathanarndt/dev/finance/src/finance_rsi/utils/taxes.py) to defer disallowed losses by adjusting the cost basis of replacement positions rather than permanently discarding them. It now handles open/closed replacement positions accurately across all tax years.
