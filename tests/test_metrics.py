from __future__ import annotations

from decimal import Decimal

import pytest

from finance_rsi.engine.example_strategy import SmaCrossConfig, SmaCrossStrategy
from finance_rsi.engine.runner import BacktestRunner
from finance_rsi.utils.metrics import BacktestMetrics, compute_metrics


def test_compute_metrics_on_real_run(instrument, bar_type, small_bars, engine_config):
    strategy = SmaCrossStrategy(
        config=SmaCrossConfig(
            instrument_id=instrument.id,
            bar_type=bar_type,
            trade_size=Decimal("0.1"),
            fast_period=5,
            slow_period=15,
        )
    )
    result = BacktestRunner(engine_config).run(
        instrument=instrument, bar_type=bar_type, bars=small_bars, strategy=strategy
    )
    metrics = compute_metrics(result)

    assert metrics.starting_balance == 100_000.0
    assert metrics.total_trades > 0
    assert metrics.total_commissions > 0
    assert 0.0 <= metrics.win_rate_pct <= 100.0
    assert metrics.turnover_rate > 0
    # Fees strictly reduce net vs. gross under any nonzero cost config.
    assert metrics.net_return_pct < metrics.gross_return_pct
    assert metrics.total_fee_drag_pct > 0


def _fake_metrics(**overrides) -> BacktestMetrics:
    base = {
        "starting_balance": 100_000.0,
        "ending_balance": 100_000.0,
        "gross_return_pct": 0.0,
        "net_return_pct": 0.0,
        "cagr_pct": 0.0,
        "sharpe_ratio": 0.0,
        "max_drawdown_pct": 0.0,
        "win_rate_pct": 0.0,
        "total_trades": 0,
        "avg_profit_per_trade": 0.0,
        "turnover_rate": 0.0,
        "total_commissions": 0.0,
        "total_fee_drag_pct": 0.0,
        "fee_drag_of_gross_pnl_pct": 0.0,
        "tax_liability": 0.0,
        "post_tax_return_pct": 0.0,
    }
    base.update(overrides)
    return BacktestMetrics(**base)


def test_is_overchurning_true_when_gross_positive_net_negative():
    # Gross PnL = net PnL + commissions = -500 + 1000 = 500 > 0, net <= 0.
    metrics = _fake_metrics(ending_balance=99_500.0, total_commissions=1_000.0, net_return_pct=-0.5)
    assert metrics.is_overchurning() is True


def test_is_overchurning_false_when_gross_also_negative():
    metrics = _fake_metrics(ending_balance=98_000.0, total_commissions=100.0, net_return_pct=-2.0)
    assert metrics.is_overchurning() is False


def test_is_overchurning_false_when_net_positive():
    metrics = _fake_metrics(ending_balance=101_000.0, total_commissions=100.0, net_return_pct=1.0)
    assert metrics.is_overchurning() is False


def test_resampling_equities_vs_crypto():
    import pandas as pd

    from finance_rsi.utils.metrics import _daily_returns

    # Friday 2026-07-31 to Monday 2026-08-03
    idx = pd.to_datetime(["2026-07-31 12:00", "2026-08-03 12:00"])
    equity = pd.Series([100.0, 101.0], index=idx)

    returns_365 = _daily_returns(equity, periods_per_year=365)
    returns_252 = _daily_returns(equity, periods_per_year=252)

    assert len(returns_365) == 3
    assert len(returns_252) == 1


def test_max_drawdown_duration_finds_longest_underwater_stretch():
    import pandas as pd

    from finance_rsi.utils.metrics import _max_drawdown_duration_days

    idx = pd.date_range("2020-01-01", periods=6, freq="D", tz="UTC")
    # peak(100) -> dip 5 days -> new peak(110) -> dip 1 day, still underwater at series end
    equity = pd.Series([100, 90, 90, 90, 90, 110], index=idx)
    assert _max_drawdown_duration_days(equity) == pytest.approx(4.0)

    idx2 = pd.date_range("2020-01-01", periods=3, freq="D", tz="UTC")
    always_up = pd.Series([100, 110, 120], index=idx2)
    assert _max_drawdown_duration_days(always_up) == 0.0


def test_sortino_ratio_is_zero_with_no_downside_returns():
    import pandas as pd

    from finance_rsi.utils.metrics import _sortino_ratio

    idx = pd.date_range("2020-01-01", periods=10, freq="B", tz="UTC")
    equity = pd.Series([100 * (1.01**i) for i in range(10)], index=idx)
    assert _sortino_ratio(equity, periods_per_year=252) == 0.0


def test_benchmark_relative_metrics_identical_curves_have_beta_one_zero_alpha():
    import pandas as pd

    from finance_rsi.utils.metrics import compute_benchmark_relative_metrics

    idx = pd.date_range("2020-01-01", periods=50, freq="B", tz="UTC")
    equity = pd.Series([100 * (1.001**i) for i in range(50)], index=idx)

    result = compute_benchmark_relative_metrics(equity, equity, periods_per_year=252)
    assert result.beta == pytest.approx(1.0, abs=1e-6)
    assert result.alpha_pct == pytest.approx(0.0, abs=1e-6)
    assert result.tracking_error_pct == pytest.approx(0.0, abs=1e-6)


def test_benchmark_relative_metrics_detects_leverage_as_higher_beta():
    import numpy as np
    import pandas as pd

    from finance_rsi.utils.metrics import compute_benchmark_relative_metrics

    idx = pd.date_range("2020-01-01", periods=200, freq="B", tz="UTC")
    rng = np.random.default_rng(1)
    benchmark_returns = rng.normal(0.0005, 0.01, 200)
    # Arithmetic (not log) compounding, so pct_change recovers the exact
    # per-day returns used to build each curve -- a 2x-levered clone of
    # the benchmark's returns should then measure as exactly beta=2, alpha=0.
    benchmark_equity = pd.Series(100 * np.cumprod(1 + benchmark_returns), index=idx)
    levered_equity = pd.Series(100 * np.cumprod(1 + 2 * benchmark_returns), index=idx)

    result = compute_benchmark_relative_metrics(levered_equity, benchmark_equity, periods_per_year=252)
    assert result.beta == pytest.approx(2.0, abs=0.01)
    assert result.alpha_pct == pytest.approx(0.0, abs=0.5)


def test_benchmark_relative_metrics_flags_a_real_alpha_as_significant():
    import numpy as np
    import pandas as pd

    from finance_rsi.utils.metrics import compute_benchmark_relative_metrics

    idx = pd.date_range("2020-01-01", periods=500, freq="B", tz="UTC")
    rng = np.random.default_rng(2)
    benchmark_returns = rng.normal(0.0003, 0.01, 500)
    idiosyncratic_noise = rng.normal(0.0, 0.005, 500)
    true_daily_alpha = 0.001  # ~25%/yr, deliberately large relative to noise

    benchmark_equity = pd.Series(100 * np.cumprod(1 + benchmark_returns), index=idx)
    strategy_returns = benchmark_returns + true_daily_alpha + idiosyncratic_noise
    strategy_equity = pd.Series(100 * np.cumprod(1 + strategy_returns), index=idx)

    result = compute_benchmark_relative_metrics(strategy_equity, benchmark_equity, periods_per_year=252)
    assert result.alpha_pct > 15.0  # roughly recovers the ~25%/yr true alpha
    assert abs(result.alpha_t_stat) > 2.0
    assert result.alpha_p_value < 0.05


def test_benchmark_relative_metrics_does_not_flag_pure_noise_as_significant():
    import numpy as np
    import pandas as pd

    from finance_rsi.utils.metrics import compute_benchmark_relative_metrics

    idx = pd.date_range("2020-01-01", periods=250, freq="B", tz="UTC")
    rng = np.random.default_rng(3)
    benchmark_returns = rng.normal(0.0003, 0.01, 250)
    # No true alpha at all -- strategy is just the benchmark plus
    # independent noise with zero mean.
    strategy_returns = benchmark_returns + rng.normal(0.0, 0.005, 250)

    benchmark_equity = pd.Series(100 * np.cumprod(1 + benchmark_returns), index=idx)
    strategy_equity = pd.Series(100 * np.cumprod(1 + strategy_returns), index=idx)

    result = compute_benchmark_relative_metrics(strategy_equity, benchmark_equity, periods_per_year=252)
    assert abs(result.alpha_t_stat) < 2.0
    assert result.alpha_p_value > 0.05
