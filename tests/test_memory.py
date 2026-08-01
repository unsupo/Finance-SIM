from __future__ import annotations

import subprocess

import pandas as pd
import pytest

from finance_rsi.controller.memory import VersionStore
from finance_rsi.engine.config import EngineConfig
from finance_rsi.utils.metrics import BacktestMetrics


def _metrics(net_return_pct: float, **overrides) -> BacktestMetrics:
    base = {
        "starting_balance": 100_000.0,
        "ending_balance": 100_000.0 * (1 + net_return_pct / 100),
        "gross_return_pct": net_return_pct,
        "net_return_pct": net_return_pct,
        "cagr_pct": 0.0,
        "sharpe_ratio": 0.0,
        "max_drawdown_pct": 0.0,
        "win_rate_pct": 0.0,
        "total_trades": 1,
        "avg_profit_per_trade": 0.0,
        "turnover_rate": 0.0,
        "total_commissions": 0.0,
        "total_fee_drag_pct": 0.0,
        "fee_drag_of_gross_pnl_pct": 0.0,
        "tax_liability": 0.0,
        "post_tax_return_pct": net_return_pct,
    }
    base.update(overrides)
    return BacktestMetrics(**base)


@pytest.fixture
def git_repo(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    (tmp_path / "README.md").write_text("placeholder")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True)
    return tmp_path


def test_save_and_list_versions(git_repo):
    store = VersionStore(root=git_repo / "runs")
    r1 = store.save_version(
        strategy_source="# v0",
        engine_config=EngineConfig(),
        metrics=_metrics(1.0),
        label="baseline",
    )
    r2 = store.save_version(
        strategy_source="# v1",
        engine_config=EngineConfig(),
        metrics=_metrics(-2.0),
        label="regressed",
        parent_version=r1.version_id,
    )
    assert r1.version_id == "v0000"
    assert r2.version_id == "v0001"
    assert [v.version_id for v in store.list_versions()] == ["v0000", "v0001"]


def test_best_version_selects_highest_net_return(git_repo):
    store = VersionStore(root=git_repo / "runs")
    store.save_version(
        strategy_source="# a", engine_config=EngineConfig(), metrics=_metrics(-1.0), label="a"
    )
    good = store.save_version(
        strategy_source="# b", engine_config=EngineConfig(), metrics=_metrics(5.0), label="b"
    )
    store.save_version(
        strategy_source="# c", engine_config=EngineConfig(), metrics=_metrics(2.0), label="c"
    )

    assert store.best_version("net_return_pct").version_id == good.version_id


def test_rollback_is_nondestructive(git_repo):
    store = VersionStore(root=git_repo / "runs")
    v0 = store.save_version(
        strategy_source="# v0 code", engine_config=EngineConfig(), metrics=_metrics(1.0)
    )
    store.save_version(
        strategy_source="# v1 code", engine_config=EngineConfig(), metrics=_metrics(2.0)
    )

    current = store.rollback_to(v0.version_id)
    assert (current / "strategy.py").read_text() == "# v0 code"
    # Original version directories are untouched.
    assert store.load_strategy_source("v0000") == "# v0 code"
    assert store.load_strategy_source("v0001") == "# v1 code"


def test_diff_versions_reports_only_changed_fields(git_repo):
    store = VersionStore(root=git_repo / "runs")
    v0 = store.save_version(
        strategy_source="# v0", engine_config=EngineConfig(), metrics=_metrics(1.0)
    )
    v1 = store.save_version(
        strategy_source="# v1", engine_config=EngineConfig(), metrics=_metrics(1.0)
    )

    diff = store.diff_versions(v0.version_id, v1.version_id)
    assert diff == {}


def test_versions_are_git_tagged(git_repo):
    store = VersionStore(root=git_repo / "runs")
    v0 = store.save_version(
        strategy_source="# v0", engine_config=EngineConfig(), metrics=_metrics(1.0)
    )

    tags = subprocess.run(
        ["git", "tag"], cwd=git_repo, capture_output=True, text=True, check=True
    ).stdout.split()
    assert v0.version_id in tags


def _curve(start=100.0, n=50, growth=1.001):
    index = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")
    values = [start * (growth**i) for i in range(n)]
    return pd.Series(values, index=index, name="equity")


def test_equity_curve_round_trips_through_save_and_load(git_repo):
    store = VersionStore(root=git_repo / "runs")
    curve = _curve(start=10_000.0, growth=1.002)
    v0 = store.save_version(
        strategy_source="# v0",
        engine_config=EngineConfig(),
        metrics=_metrics(1.0),
        equity_curve=curve,
    )
    loaded = store.load_equity_curve(v0.version_id)
    assert len(loaded) == len(curve)
    assert abs(loaded.iloc[-1] - curve.iloc[-1]) < 1e-6


def test_load_equity_curve_raises_when_not_saved(git_repo):
    store = VersionStore(root=git_repo / "runs")
    v0 = store.save_version(
        strategy_source="# v0", engine_config=EngineConfig(), metrics=_metrics(1.0)
    )
    with pytest.raises(FileNotFoundError):
        store.load_equity_curve(v0.version_id)


def test_compare_versions_produces_a_chart_file(git_repo):
    store = VersionStore(root=git_repo / "runs")
    v0 = store.save_version(
        strategy_source="# a",
        engine_config=EngineConfig(),
        metrics=_metrics(5.0),
        equity_curve=_curve(growth=1.002),
        label="a",
    )
    v1 = store.save_version(
        strategy_source="# b",
        engine_config=EngineConfig(),
        metrics=_metrics(-3.0),
        equity_curve=_curve(growth=0.999),
        label="b",
    )

    chart_path = store.compare_versions([v0.version_id, v1.version_id], labels=["A", "B"])
    assert chart_path.exists()
    assert chart_path.stat().st_size > 0


def test_compare_versions_requires_at_least_two(git_repo):
    store = VersionStore(root=git_repo / "runs")
    v0 = store.save_version(
        strategy_source="# a",
        engine_config=EngineConfig(),
        metrics=_metrics(1.0),
        equity_curve=_curve(),
    )
    with pytest.raises(ValueError):
        store.compare_versions([v0.version_id])
