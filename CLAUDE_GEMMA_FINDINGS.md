# Findings: Running Claude Code Against a Local `gemma4` Model ("claude-gemma")

Summary of what we learned running Gemma 4 (26B) through Claude Code, pointed at a
locally-hosted Ollama instance instead of Anthropic's API. Covers setup, verified
strengths, verified limitations, and open questions. Everything under "What it's
done well" and "Limitations" below was directly observed and independently
verified in this session (re-run, brute-forced, or cross-checked against ground
truth) — nothing here is a guess or an extrapolated benchmark claim.

## Setup

**Hardware:** AMD RX 7900 XT (20GB VRAM), Windows host on the local network,
running Ollama server (`192.168.1.203:11434`).

**Model:** `gemma4:26b` base (25.8B params, Q4_K_M quantization) → custom-tagged
as `gemma4:32k` via an Ollama Modelfile:

```
FROM gemma4:26b
PARAMETER temperature 1
PARAMETER top_k 64
PARAMETER top_p 0.95
PARAMETER num_ctx 65536          # started at 32768, doubled after diagnosing
                                  # output-cap failures (see Limitations)
PARAMETER stop <end_of_turn>
PARAMETER stop <|endoftext|>
```

Confirmed fully GPU-resident at 65536 context (`size_vram` == total model size
via `/api/ps`, no CPU fallback) — VRAM cost of doubling context was negligible
(~17.38GB → ~17.41GB), so headroom was not actually the constraint it looked
like it might be.

**Connection method:** Claude Code's native Anthropic Messages API
compatibility (Ollama v0.14.0+), *not* via a LiteLLM/OpenAI-format proxy. This
distinction mattered a lot — an earlier attempt routing through LiteLLM
translated requests to OpenAI chat-completions format, which mangled
Anthropic-style `tool_use` content blocks into plain text that Claude Code
couldn't execute (visible as raw JSON dumps printed to the terminal instead of
real tool calls). Hitting Ollama's native endpoint directly fixed this
entirely.

**Alias** (`~/.zshrc`):
```bash
alias claude-gemma='export CLAUDE_CODE_MAX_OUTPUT_TOKENS=50000 && export ANTHROPIC_BASE_URL="http://192.168.1.203:11434" && export ANTHROPIC_AUTH_TOKEN="ollama" && unset ANTHROPIC_API_KEY && claude --model gemma4:32k'
```

`CLAUDE_CODE_MAX_OUTPUT_TOKENS` defaults to 32,000 in Claude Code regardless of
backend (confirmed — this is not model-specific; real hosted Claude has the
same default, it just rarely gets close to it). It's set below `num_ctx` here
deliberately, leaving ~15K tokens of headroom for input, since output-token cap
and context window are two different ceilings and raising one without the
other is close to a no-op.

**Automation integration** (`finance_rsi/agents/client.py`): a `ClaudeCLILLMClient`
(Strategy pattern, same shape as the project's existing `Gemini`/`OpenAI`/`Agy`
clients) shells out to the `claude-gemma` alias via `zsh -ic`, passing the
prompt through an environment variable rather than string-interpolating it into
the shell command — prompts here are routinely LLM-generated code/tracebacks
containing backticks, `$()`, and quotes, so naive interpolation would be a real
shell-injection risk. Wrapped in a `RetryingLLMClient` decorator (GoF Decorator
pattern) that adds retry-with-backoff around transient failures, since Claude
Code's own retry logic only covers *validating the code a call returned*, not
failures in making the call itself.

## What it's done well

- **Tool orchestration.** File write→read round trips, grep/search, and
  write-then-execute code tasks all worked correctly, verified against disk
  state and independent re-execution rather than trusting its own report.
- **Genuine multi-step reasoning**, not just pattern-matching:
  - Correctly solved the classic bat-and-ball cognitive-reflection trap ($0.05,
    not the intuitive-but-wrong $0.10) with real algebra shown.
  - Correctly solved the three-box apples/oranges logic-deduction puzzle with a
    valid elimination chain.
  - Correctly traced a Python mutable-default-argument gotcha by hand (no code
    execution allowed), naming the exact mechanism and getting all three call
    outputs right — verified against actually running the code.
  - Solved the classic wolf/goat/cabbage river-crossing puzzle in the proven-
    minimal 7 steps.
- **Algorithm derivation under constraints.** Asked for an O(N) time / O(1)
  space stable-partition algorithm, it derived the correct general two-counter
  technique — and correctly disagreed with a wrong worked example embedded in
  the prompt (the prompt claimed one test case's answer was 0; brute-force
  confirmed the true answer was 1, and gemma's derivation got 1). Verified
  correct against 200 random brute-force trials, 100% match.
- **Real agentic strategy design**, not boilerplate. In an actual `finance_rsi`
  RSI-loop run, its technical-analyst + risk-manager output was specific and
  feedback-responsive: it named the prior strategy's exact weaknesses (signal
  starvation from over-constrained AND-conjunction entries, a "recovery trap"
  from overly punitive drawdown scaling) and proposed a structurally different
  three-phase entry pipeline with concrete indicator thresholds addressing each
  one, plus a consistent risk overlay referencing the same specific numbers.
- **Self-correcting compile loop works as intended.** When it produced invalid
  strategy code, the surrounding harness's error-capture-and-guide-update
  mechanism correctly caught real error classes (missing base-class
  inheritance, indentation errors, bad imports) and persisted rules to guide
  future attempts, exactly as designed.

## Limitations

- **Non-deterministic reasoning convergence — the single biggest risk.** The
  exact same hard multi-step state-tracking puzzle, run twice, produced two
  completely different outcomes: one clean, correct, fast answer, and one
  4-minute non-terminating ramble that blew through the output-token cap with
  *no answer delivered at all*. This is not a fixed capability ceiling — it's
  unpredictable, which is a harder failure mode to design around than
  consistent mediocrity. A model that's sometimes excellent and sometimes
  spirals with zero warning is genuinely worse for unattended use than one
  that's reliably mediocre.
- **Large single-turn generation + interrupted-resume is fragile.** On a large
  Flutter app-generation task, it repeatedly hit the output-token cap
  mid-generation, and on each "resume" attempt re-emitted a malformed `Write`
  tool call missing the required `file_path` parameter — a distinct,
  reproducible failure loop (generate too much → truncated → malformed resume
  → error → retry → same thing) separate from the non-convergence issue above.
- **Code-generation reliability degrades under real-world complexity.** In one
  real `finance_rsi` run, three consecutive Strategy Compiler attempts each
  failed for a *different* reason (a typo'd import module name, a different
  hallucinated import path, then an outright `SyntaxError`) — exhausting the
  loop's 3-attempt retry budget in a single iteration.
- **No prompt caching via Ollama's Anthropic-compat layer.** Every call
  re-processes the entire prompt from scratch, including large, growing,
  mostly-static context (accumulated lessons files, API-usage guides, prior
  strategy source) that a real cached Claude API call would only pay for once.
  This is a meaningful chunk of the latency gap, not just raw model speed.
- **Real per-call latency is high** — 30 seconds to several minutes per call,
  confirmed *not* a CPU-fallback issue (GPU residency verified directly via
  Ollama's `/api/ps`). This is architectural: a dense 26B model on one consumer
  GPU vs. Anthropic's datacenter-scale hosted inference is a genuinely
  different order of magnitude, independent of any config tuning.
- **Concurrent requests don't parallelize cleanly.** Parallelizing independent
  calls (e.g. the RSI loop's 3 analyst-lens calls) does correctly spawn
  concurrent OS processes, but they compete for the same loaded model/GPU
  rather than yielding a clean N× speedup — three trivial concurrent test
  calls took longer combined than expected from any one of them alone.
  Parallelizing still helps (it overlaps CLI-startup and queueing overhead
  instead of paying it N times serially) but doesn't scale raw inference
  throughput.
- **Context window is a hard ceiling on input + output combined, not output
  alone.** This was the actual root cause behind repeated output-token-cap
  errors — raising `CLAUDE_CODE_MAX_OUTPUT_TOKENS` alone was close to a no-op
  until `num_ctx` was also raised on the Ollama side.
- **CLI/shell startup noise leaks into raw output** (the recurring
  `⚠ claude.ai connectors are disabled...` warning, zsh session-restore
  messages) and had to be explicitly filtered in the automation client to
  avoid corrupting downstream code/text parsing.
- **Infrastructure fragility, unrelated to the model itself:** the Windows host
  went fully unreachable (not just Ollama down — no ping response at all) once
  mid-session, requiring a wait-and-retry rather than any code fix.

## Open questions / not yet tested

- Whether `qwen-coder` (qwen2.5-coder) or `deepseek-r1` handle the
  interrupted-large-generation resume failure any better or worse than gemma —
  untested, don't assume.
- Actual non-convergence *rate* on hard reasoning tasks — we've seen it happen
  once in a handful of runs, not measured systematically (would need several
  repeated runs of the same hard prompt to get a real rate rather than a single
  data point).
- Whether `repeat_penalty` tuning (an available Ollama sampling parameter)
  measurably reduces the non-convergent-ramble failure mode — proposed but not
  yet tested.
