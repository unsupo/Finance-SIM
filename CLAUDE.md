# CLAUDE.md

Operational notes for working on this repo — see [`README.md`](README.md) for
architecture and [`CHANGELOG.md`](CHANGELOG.md) for dated history. This file
covers things that aren't obvious from reading the code: how the local-LLM
client actually talks to its model, and how the RSI loop runs headless in
production.

## Current status: `rsi-loop` is stopped on the production LXC

As of 2026-08-20, `rsi-loop` on the `finance-rsi` LXC is **manually
stopped** (`docker compose stop`, not `down` — nothing deleted). It was
running genuinely unattended and produced zero new versions across ~10
hours and 15+ consecutive round failures with `claude-abliterated`
(`gemma-abliterated:32k`, actually a 25.8B parameter model — slow and
occasionally timing out on this hardware). See `CHANGELOG.md`'s 2026-08-20
entry for the full writeup. Every safety mechanism worked correctly
throughout (no crashes, clean round-skips, correct batch cycling) — this
was a model-capability problem, not a bug. Before resuming, consider
switching `CLAUDE_RSI_CLI_ALIAS` to `claude-coder` (not yet tried) rather
than just restarting as-is, since the failure pattern was deterministic
and unlikely to self-resolve. Resume: `ssh root@192.168.1.140 "cd
/opt/finance-rsi && docker compose up -d rsi-loop"`.

## `ClaudeCLILLMClient` — talking to local Ollama models via the Claude Code CLI

`src/finance_rsi/agents/client.py`'s `ClaudeCLILLMClient` runs strategy
generation/critique through the `claude` CLI pointed at locally-hosted Ollama
models (`gemma-abliterated:32k`, `qwen-coder:32k`, `deepseek-r1:32k`, etc. —
see `ALIAS_MODELS`) instead of a real Anthropic model. Two things about this
are load-bearing and non-obvious if you're touching that code:

1. **It invokes `claude` directly via argv — never through a shell.** This
   used to shell out to `zsh -ic <alias>` (to load the `claude-*` aliases
   defined in `~/.zshrc`). Interactive zsh startup tries to seize the
   controlling terminal for job control; when this ran as a background
   subprocess of an agent's own tool-runner (not the terminal's foreground
   process group), that seizure sent SIGTTIN to the *entire calling process
   group* — observed live as an `agy` (Antigravity CLI) session getting
   suspended mid-RSI-loop, then repeated suspend/resume fighting over the pty
   leaving it permanently broken (`EIO` on every read, killing `agy` itself).
   If you're ever tempted to route this through a shell alias again for
   convenience: don't — build the env vars and call the binary directly, like
   it does now.

2. **`--bare` + a non-empty `ANTHROPIC_API_KEY` are both required, even
   though the model is local.** `ANTHROPIC_BASE_URL`/`ANTHROPIC_AUTH_TOKEN`
   only redirect where completions go — Claude Code still separately gates on
   being logged into a real Anthropic account (OAuth/keychain), which is
   invisible on a dev machine with a cached login but a hard `Not logged in`
   failure in a fresh environment (container, CI) with neither. `--bare`
   (`CLAUDE_CODE_SIMPLE=1`) forces auth to come strictly from
   `ANTHROPIC_API_KEY`/`apiKeyHelper`, skipping OAuth/keychain entirely. The
   key's actual *value* is irrelevant — only `ANTHROPIC_AUTH_TOKEN` is
   checked by the Ollama-facing endpoint — it just has to be present.

Requires `LOCALAI_HOST` in the environment (the Ollama host's IP/hostname;
`11434` is hardcoded as the port). No `~/.zshrc` dependency anymore — this
works identically on a bare Linux container with none of your dotfiles.

## Running the RSI loop headless (Docker / Proxmox LXC)

The loop is designed to run unattended, which matters because the LLM calls
above and the loop itself can run for a long time — running it inside an
interactive agent session (`agy`, Claude Code, etc.) ties its lifetime to
that session. If the agent process dies, the loop dies with it. **Run it
detached from any interactive agent**, either directly in a plain terminal,
under `tmux`/`nohup`, or (the production setup) as its own container:

- `Dockerfile` builds the app image and also bundles the `claude` CLI itself
  (official install script, into `/home/appuser/.local/bin`) so
  `ClaudeCLILLMClient` works inside the container.
- `docker-compose.yml`'s `rsi-loop` service sets `LOCALAI_HOST` (defaults to
  the LAN Ollama host) and `CLAUDE_RSI_CLI_ALIAS` (defaults to
  `claude-abliterated`), both overridable via shell env.

### Production deployment: `finance-rsi` LXC on Proxmox

Provisioned via the homelab IaC in `~/dev/homelab`:

- **Terraform** (`infra/terraform/finance-rsi.tf`): a `proxmox_virtual_environment_container`
  resource, `vm_id = 410`, on node `slave-server`, `192.168.1.140/24`,
  4 cores / 8GB RAM / 40GB disk, `unprivileged = true`,
  `features { nesting = true }`. Modeled on the existing `nextcloud` LXC
  (`infra/terraform/nextcloud.tf`).
- **Ansible** (`infra/ansible/deploy_finance_rsi.yml` +
  `roles/finance_rsi_stack/`): installs Docker Engine + Compose plugin,
  `rsync`s this repo from the local dev machine (excludes `.venv`/`.git`) to
  `/opt/finance-rsi` on the LXC, then runs `docker compose up --build
  rsi-loop`. Inventory entry: `finance-rsi-box ansible_host=192.168.1.140
  ansible_user=root` in `infra/ansible/inventory.ini` — this host needs
  `ansible_user=root` (not the `jarndt` default from `[all:vars]`) because
  its `user_account` block has no explicit `username`, so Proxmox provisions
  the SSH key onto `root` rather than creating a separate user; the `Sync
  finance-rsi source tree` task also needs `become: no` since this minimal
  Debian image has no `sudo` binary for `ansible.posix.synchronize`'s
  sudo-wrapped remote rsync command to shell out to.

**Docker-in-LXC gotcha:** a fresh `unprivileged` LXC with only
`nesting=1` fails to start any container with `runc create failed:
... open sysctl net.ipv4.ip_unprivileged_port_start file: ... permission
denied` — newer Docker/runc tries to set a network sysctl inside the
container's namespace that's blocked by default LXC confinement. Fix
(applied by hand to `/etc/pve/nodes/slave-server/lxc/410.conf` on the
Proxmox host, matching what `nextcloud`'s `400.conf` already had):
```
features: keyctl=1,nesting=1
lxc.apparmor.profile: unconfined
```
then a full **stop + start** (not `status/reboot` — that's an in-container
reboot, like `systemctl reboot`, and does not reapply changed LXC-level
settings like the AppArmor profile or `features`; those only get picked up
when the hypervisor actually tears down and relaunches the container
process):
```
pvesh create /nodes/slave-server/lxc/410/status/stop
pvesh create /nodes/slave-server/lxc/410/status/start
```
This isn't reflected in `finance-rsi.tf` (nor is it in `nextcloud.tf` for the
existing container it was copied from) — if the LXC is ever destroyed and
recreated via Terraform, this fix needs to be reapplied manually before
Docker will work.

To redeploy after code changes: `cd ~/dev/homelab/infra/ansible &&
ansible-playbook -i inventory.ini deploy_finance_rsi.yml`.

## Unattended operation: don't let one bad round kill the whole run

`RsiLoopController.step()` (`src/finance_rsi/controller/loop.py`) retries a
failed strategy compile/smoke-test up to 8 times internally (see "Compiler
self-correction" below for why 8 and not the original 3), but *raises*
past the final failure rather than swallowing it. `scripts/run_rounds.py`
wraps each `controller.step()` call in `try`/`except` and skips a round that
fails this way (logs it, moves to the next iteration) rather than letting
the exception kill the process — this was found the hard way: the first live
unattended run on the LXC died after 12 minutes with zero completed rounds,
on a real bug in LLM-generated code. `docker-compose.yml`'s `rsi-loop` also
has `restart: unless-stopped` as a second line of defense, and so that the
loop keeps running continuously (including relaunching after a normal
5-round completion) rather than being a one-shot batch.

**Guide/lesson files are deduplicated at generation time, not after the
fact.** `_update_guide_with_failure` (writes `prompts/nautilus_trader_guide.md`)
and `_extract_and_persist_strategy_lesson` (writes `prompts/strategy_lessons.md`)
both pass the existing file's content to the same LLM call that drafts a new
entry, and ask it to recognize when the underlying mistake/tendency is
already covered — responding `DUPLICATE`/`NONE` instead of appending a
near-duplicate. This exists because a plain string/embedding similarity
check wouldn't have caught the duplicates actually observed: three separate
guide entries for "don't typo the `nautilus_trader` package name," each keyed
to a *different* misspelling the LLM happened to generate — lexically
unrelated even though semantically identical. Both files' *existing*
accumulated duplicates from before this fix were left as-is; this only stops
new ones. Both files (plus the newer `nautilus_trader_examples.md`, see
below) are also recency-capped after every append — oldest entries drop from
the live file (though not from git history, see "Durable run history" below)
once they exceed 40/25/4 entries respectively — so growth is bounded now,
not unchecked; if duplicates start reappearing despite the dedup check, the
next step is likely an occasional full consolidation pass rather than a
higher cap.

## Compiler self-correction: retry budget, best-of-N, and real API grounding

Beyond the dedup/cap work above, two research passes (see `CHANGELOG.md`'s
2026-08-19 entry for full citations) turned into concrete changes aimed at
the compiler's actual *compile success rate*, not just the guide files'
hygiene:

- **`max_compile_retries = 8`**, not 3 — tuned for the local/small model
  tier this pipeline actually runs, not a frontier-model default.
- **Best-of-N sampling, defaulting to N=1 (sequential)**: each attempt can
  fire `RSI_COMPILE_SAMPLES_PER_ATTEMPT` compiler candidates concurrently
  and take the first that passes, instead of one candidate per attempt.
  Shipped defaulting to 3, then reverted to 1 after live observation on the
  production LXC: this pipeline's Ollama backend is single-GPU and
  serializes model calls regardless, so N>1 doesn't parallelize
  generation, it just queues candidates behind each other — which was
  observed pushing a candidate's wait past `ClaudeCLILLMClient`'s 600s
  timeout, causing an outright failure a sequential call wouldn't have hit.
  Only raise this above 1 if the actual `LOCALAI_HOST` backend serves
  concurrent generations in parallel (multiple GPUs, `OLLAMA_NUM_PARALLEL>1`).
  **N=1 alone didn't stop the timeouts, though** — the real cause was
  prompt size, not concurrency: `_update_guide_with_failure`'s duplicate
  check sends the entire guide file + the full failed source + the error
  into one LLM call on every failed attempt, and at the guide's old 40-entry
  cap that alone was big enough to approach a local model's ceiling with
  zero concurrency involved. Fixed at the source: `_GUIDE_MAX_ENTRIES`
  40 → 20, and `ClaudeCLILLMClient`'s default timeout 600 → 900. If a
  "timed out after Ns" error shows up again, check what's actually in the
  failing prompt (`docker top` + look at the running `claude` process's
  args) before assuming it's concurrency — it usually isn't, this pipeline
  builds several large auxiliary prompts (guide dedup, lesson dedup, guide
  content itself) beyond just the main compiler call.
- **`prompts/nautilus_trader_examples.md`**: verified BAD->GOOD source
  pairs (only recorded when a retry *actually* succeeds after a prior
  failure in the same round — never a guessed fix), injected into the
  compiler prompt alongside the prose guide.
- **`agents/nautilus_api_reference.py`**: real indicator constructor/
  `update_raw()` signatures introspected live from the installed
  `nautilus_trader` package (Cython classes' `__init__` doesn't introspect
  usefully via `inspect.signature()`, but the docstring's first line does,
  by Cython convention) — grounds the compiler in the actual API instead of
  whatever it recalls/guesses. Computed fresh every call, never cached to a
  file, so it can't drift from the installed package version.

**Worth remembering when touching any of this**: there's real evidence
that for *small* models specifically, blind resampling (fresh attempt,
ignore the error) can beat informed self-repair. Everything above improves
this pipeline's self-repair mechanism, but whether self-repair is even the
right strategy for this model tier is still genuinely open — there's no
before/after success-rate measurement backing any of this beyond the
general literature it's drawn from.

## Durable run history: git commits + GitHub, not just local files

`VersionStore` (`src/finance_rsi/controller/memory.py`) commits+tags every
successful iteration to git (`_git_commit_version`) and, if a remote named
`origin` is configured, pushes it (`_git_push_if_remote_configured`,
best-effort — a push failure is logged and swallowed, never raised, since
local commit/tag is the actual durability guarantee and this loop doesn't
otherwise depend on network access). This was built long ago but silently
disabled (`use_git=False` in `run_rounds.py`) for a long stretch of history
— re-enabled as of this entry.

On the `finance-rsi` LXC, `/opt/finance-rsi` is its own git repo (`git init`
directly there, independent of this Mac's local `finance` repo) pushing to
a private GitHub remote, `github.com/unsupo/Finance-RSI`, authenticated via
a PAT in a `credential.helper store` file. If you ever need to recreate this
setup (LXC rebuilt, credentials rotated, etc.), all of the following are
required, not just `git init` + `git remote add`:

1. `git config --global user.name/user.email` (commits fail without an
   identity — this minimal Debian image has no default one).
2. `git config --global --add safe.directory <path>` for **both**
   `/opt/finance-rsi` (the host's-eye view, e.g. for manual `ssh` + `git`
   use) **and** `/app` (the container's-eye view of the exact same
   bind-mounted directory) — git's ownership check runs against whichever
   UID is asking, and the host (root over SSH) and the container
   (unprivileged UID `501`, from `docker-compose.yml`'s
   `user: "${UID:-501}:${GID:-20}"`) are different UIDs looking at the same
   inode through two different path names.
3. `.git` and `.git-credentials`, once created, need `chown 501:20` (or
   whatever UID the container runs as) — they get created as root over SSH,
   but the container writes to them unprivileged, matching how the rest of
   the rsync'd tree already got its ownership from the original transfer.
4. `docker-compose.yml` needs `~/.gitconfig:/home/appuser/.gitconfig:ro`
   **and** `~/.git-credentials:/home/appuser/.git-credentials:ro` mounted —
   `$HOME` differs between the host (`/root`) and the container
   (`/home/appuser`), so both files need their own explicit mount; only the
   gitconfig one existed before this (for an unrelated purpose — commit
   authorship on the version-store commits, before push was even a thing).

The ansible sync task (`infra/ansible/roles/finance_rsi_stack/tasks/main.yml`)
excludes `runs/` and the three runtime-mutated prompt `.md` files from its
`delete: yes` push — this is what stops routine code redeploys from wiping
out everything the container has generated on the LXC since the last
deploy. This is not optional hygiene; without it, a redeploy timed right
after a successful round would delete that round's `runs/vNNNN/` directory
and revert the guide/lesson/examples files to whatever this dev machine's
stale local copies say.
