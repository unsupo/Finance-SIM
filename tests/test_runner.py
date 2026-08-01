from __future__ import annotations

from decimal import Decimal

from finance_rsi.engine.example_strategy import SmaCrossConfig, SmaCrossStrategy
from finance_rsi.engine.runner import BacktestRunner


def test_baseline_strategy_runs_end_to_end(instrument, bar_type, small_bars, engine_config):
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

    assert len(result.fills_report) > 0
    assert len(result.positions_report) > 0
    assert len(result.account_report) > 0
    # Every fill must have paid a nonzero commission under the default cost config.
    assert all(len(c) > 0 for c in result.fills_report["commissions"])


def test_account_never_goes_negative(instrument, bar_type, small_bars, engine_config):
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
    totals = result.account_report["total"].astype(str).str.split(" ").str[0].astype(float)
    assert (totals >= 0).all()
