"""Versioned run history: the "roll back and forth between iterations" layer.

Every RSI-loop iteration (strategy source + engine config + metrics + judge
feedback) is written to ``runs/vNNNN/`` as plain files, indexed in
``runs/index.json`` for fast programmatic lookup (e.g. "best net Sharpe so
far"), and -- when the working tree is a git repo -- committed and tagged
``vNNNN`` (along with the current state of the runtime-mutated guide/lesson
prompt files, see ``_RUNTIME_PROMPT_FILES``) so the full history is also
browsable/diffable with ordinary git tooling (``git log --oneline -- runs/``,
``git diff v0003 v0007``, ``git show v0004:runs/v0004/strategy.py``).

``rollback_to`` never rewrites history; it materializes a past version's
files into ``runs/current/`` as a working copy, so moving back and forth
between iterations is non-destructive.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from finance_rsi.engine.config import EngineConfig
from finance_rsi.utils.metrics import BacktestMetrics
from finance_rsi.utils.viz import plot_equity_comparison

_VERSION_DIR_RE_PREFIX = "v"
_INDEX_FILENAME = "index.json"


@dataclass(frozen=True)
class VersionRecord:
    version_id: str
    """e.g. "v0007"."""

    created_at: str
    label: str
    parent_version: str | None
    metrics: dict[str, Any]
    engine_config: dict[str, Any]
    judge_feedback: dict[str, Any] | None
    tags: list[str] = field(default_factory=list)


class VersionStore:
    """File-backed, git-tagged store of RSI loop iterations."""

    def __init__(self, root: Path | str = "runs", *, use_git: bool = True) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.use_git = use_git and self._is_git_repo()

    def _is_git_repo(self) -> bool:
        return (
            subprocess.run(
                ["git", "rev-parse", "--is-inside-work-tree"],
                cwd=self.root,
                capture_output=True,
                text=True,
                check=False,
            ).returncode
            == 0
        )

    def _index_path(self) -> Path:
        return self.root / _INDEX_FILENAME

    def _read_index(self) -> list[str]:
        path = self._index_path()
        if not path.exists():
            return []
        return json.loads(path.read_text())["versions"]

    def _write_index(self, versions: list[str]) -> None:
        self._index_path().write_text(json.dumps({"versions": versions}, indent=2))

    def _next_version_id(self) -> str:
        existing = self._read_index()
        next_n = len(existing)
        return f"{_VERSION_DIR_RE_PREFIX}{next_n:04d}"

    def save_version(
        self,
        *,
        strategy_source: str,
        engine_config: EngineConfig,
        metrics: BacktestMetrics,
        equity_curve: pd.Series | None = None,
        judge_feedback: dict[str, Any] | None = None,
        label: str = "",
        parent_version: str | None = None,
    ) -> VersionRecord:
        """Persist one RSI-loop iteration and return its record.

        Writes ``runs/vNNNN/{strategy.py, engine_config.json, metrics.json,
        judge_feedback.json, manifest.json, equity_curve.csv}``, updates the
        index, and (if this is a git repo) commits and tags the result as
        ``vNNNN``. Passing ``equity_curve`` (from
        ``BacktestRunResult.equity_curve``) is what lets a later
        :meth:`compare_versions` regenerate a chart for this version without
        re-running the backtest.
        """
        version_id = self._next_version_id()
        version_dir = self.root / version_id
        version_dir.mkdir(parents=True, exist_ok=False)

        (version_dir / "strategy.py").write_text(strategy_source)
        engine_config_dict = engine_config.model_dump(mode="json")
        (version_dir / "engine_config.json").write_text(json.dumps(engine_config_dict, indent=2))
        metrics_dict = dataclasses.asdict(metrics)
        (version_dir / "metrics.json").write_text(json.dumps(metrics_dict, indent=2))
        if judge_feedback is not None:
            (version_dir / "judge_feedback.json").write_text(json.dumps(judge_feedback, indent=2))
        if equity_curve is not None:
            equity_curve.rename("equity").to_csv(version_dir / "equity_curve.csv")

        record = VersionRecord(
            version_id=version_id,
            created_at=datetime.now(UTC).isoformat(),
            label=label,
            parent_version=parent_version,
            metrics=metrics_dict,
            engine_config=engine_config_dict,
            judge_feedback=judge_feedback,
            tags=[version_id],
        )
        (version_dir / "manifest.json").write_text(json.dumps(dataclasses.asdict(record), indent=2))

        versions = self._read_index()
        versions.append(version_id)
        self._write_index(versions)

        if self.use_git:
            self._git_commit_version(version_dir, record)

        return record

    # Runtime-mutated prompt files (guide/lessons the loop writes to on
    # failures and successes -- see controller/loop.py's
    # _update_guide_with_failure and _extract_and_persist_strategy_lesson)
    # live alongside runs/, not inside it. Committed with every version so
    # the guide/lesson history is as durable and diffable as the versions
    # themselves, instead of being plain uncommitted files.
    _RUNTIME_PROMPT_FILES = (
        "prompts/nautilus_trader_guide.md",
        "prompts/strategy_lessons.md",
        "prompts/capability_requests.md",
    )

    def _git_commit_version(self, version_dir: Path, record: VersionRecord) -> None:
        net = record.metrics.get("net_return_pct")
        summary = f"{record.label} (net return {net:+.2f}%)" if net is not None else record.label
        message = f"RSI loop: {record.version_id} - {summary}".strip()

        git_cwd = self.root.resolve()
        paths_to_add = [str(version_dir.resolve()), str(self._index_path().resolve())]
        for rel_path in self._RUNTIME_PROMPT_FILES:
            prompt_path = (self.root.resolve().parent / rel_path)
            if prompt_path.exists():
                paths_to_add.append(str(prompt_path))
        subprocess.run(
            # -f: this repo's job is to track exactly these paths,
            # regardless of any .gitignore present in the working tree.
            # The app-code repo's .gitignore (a different, separate git
            # repo that happens to share this same working tree on the
            # finance-rsi LXC) deliberately excludes runs/ and these prompt
            # files -- that .gitignore still gets synced here by the
            # ansible deploy (it's ordinary app config, correctly synced
            # like any other file), so a plain `git add` on this repo
            # started silently refusing to add anything the moment that
            # exclusion was introduced. Explicit paths + -f sidesteps
            # gitignore entirely rather than depending on two independent
            # repos' ignore rules staying compatible.
            ["git", "add", "-f", *paths_to_add],
            cwd=git_cwd,
            check=True,
            capture_output=True,
        )
        commit = subprocess.run(
            ["git", "commit", "-m", message],
            cwd=git_cwd,
            check=False,
            capture_output=True,
            text=True,
        )
        if commit.returncode != 0 and "nothing to commit" not in commit.stdout:
            raise RuntimeError(f"git commit failed: {commit.stderr}")
        subprocess.run(
            ["git", "tag", "-f", record.version_id],
            cwd=git_cwd,
            check=True,
            capture_output=True,
        )
        self._git_push_if_remote_configured(git_cwd)

    def _git_push_if_remote_configured(self, git_cwd: Path) -> None:
        """Best-effort push to 'origin', if one is configured -- e.g. a
        GitHub remote authenticated via a stored credential helper on the
        host running the loop. Local commit/tag above is the durability
        guarantee this class actually promises; push is opportunistic
        on top of that, so a transient network/auth failure here is logged
        and swallowed rather than raised -- it must never break the RSI
        loop itself, which doesn't otherwise depend on network access."""
        has_remote = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=git_cwd,
            capture_output=True,
            check=False,
        ).returncode == 0
        if not has_remote:
            return
        push = subprocess.run(
            ["git", "push", "-u", "origin", "HEAD", "--tags"],
            cwd=git_cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        if push.returncode != 0:
            print(f"Warning: git push to origin failed (local commit/tag still saved): {push.stderr}")

    def load_version(self, version_id: str) -> VersionRecord:
        manifest_path = self.root / version_id / "manifest.json"
        data = json.loads(manifest_path.read_text())
        return VersionRecord(**data)

    def load_strategy_source(self, version_id: str) -> str:
        return (self.root / version_id / "strategy.py").read_text()

    def load_equity_curve(self, version_id: str) -> pd.Series:
        path = self.root / version_id / "equity_curve.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"{version_id} has no equity_curve.csv (it wasn't passed to save_version)"
            )
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        return df["equity"]

    def list_versions(self) -> list[VersionRecord]:
        return [self.load_version(v) for v in self._read_index()]

    def best_version(
        self, metric: str = "net_return_pct", *, maximize: bool = True
    ) -> VersionRecord | None:
        """The best iteration so far by a given metrics field.

        Defaults to net (post-fee) return, per the project's hard
        constraint that strategies are selected on net-of-fee performance.
        """
        versions = self.list_versions()
        if not versions:
            return None
        key = (
            (lambda v: v.metrics.get(metric, float("-inf")))
            if maximize
            else (lambda v: -v.metrics.get(metric, float("inf")))
        )
        return max(versions, key=key)

    def rollback_to(self, version_id: str) -> Path:
        """Materialize a past version's files into ``runs/current/``.

        Non-destructive: does not touch git history or other versions.
        Returns the path to the materialized working copy.
        """
        source_dir = self.root / version_id
        if not source_dir.exists():
            raise FileNotFoundError(f"No such version: {version_id}")

        current_dir = self.root / "current"
        if current_dir.exists():
            shutil.rmtree(current_dir)
        shutil.copytree(source_dir, current_dir)
        return current_dir

    def diff_versions(self, version_a: str, version_b: str) -> dict[str, tuple[Any, Any]]:
        """Field-by-field metrics diff between two versions: {field: (a, b)}."""
        a = self.load_version(version_a).metrics
        b = self.load_version(version_b).metrics
        keys = set(a) | set(b)
        return {k: (a.get(k), b.get(k)) for k in sorted(keys) if a.get(k) != b.get(k)}

    def compare_versions(
        self,
        version_ids: list[str],
        *,
        labels: list[str] | None = None,
        title: str | None = None,
        output_path: str | Path | None = None,
    ) -> Path:
        """Render and save an equity-curve chart comparing two or more versions.

        Every versioned comparison should go through this method rather
        than a one-off plotting script, so comparisons are consistent and
        reproducible from stored version data alone.
        """
        if len(version_ids) < 2:
            raise ValueError("compare_versions needs at least two version_ids")
        labels = labels or version_ids
        if len(labels) != len(version_ids):
            raise ValueError("labels must match version_ids in length")

        curves = {label: self.load_equity_curve(vid) for vid, label in zip(version_ids, labels)}
        records = {vid: self.load_version(vid) for vid in version_ids}
        subtitle = " vs. ".join(
            f"{label}: net {records[vid].metrics.get('net_return_pct', 0):+.1f}%"
            for vid, label in zip(version_ids, labels)
        )

        output_path = output_path or (self.root / "comparisons" / f"{'_vs_'.join(version_ids)}.png")
        chart_path = plot_equity_comparison(
            curves,
            title=title or f"Version comparison: {' vs. '.join(labels)}",
            subtitle=subtitle,
            output_path=output_path,
        )

        if self.use_git:
            git_cwd = self.root.resolve()
            subprocess.run(
                ["git", "add", str(chart_path.resolve())],
                cwd=git_cwd,
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["git", "commit", "-m", f"RSI loop: comparison chart {' vs '.join(version_ids)}"],
                cwd=git_cwd,
                check=False,
                capture_output=True,
            )

        return chart_path
