from __future__ import annotations

from decimal import Decimal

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
