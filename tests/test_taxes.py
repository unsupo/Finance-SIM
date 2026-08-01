from __future__ import annotations

from decimal import Decimal
import pandas as pd
import pytest

from finance_rsi.engine.config import TaxConfig
from finance_rsi.utils.taxes import calculate_tax_liability
from finance_rsi.utils.metrics import compute_metrics, BacktestMetrics
from finance_rsi.engine.runner import BacktestRunner


def test_calculate_tax_liability_empty():
    config = TaxConfig()
    df = pd.DataFrame(
        columns=["trader_id", "instrument_id", "ts_opened", "ts_closed", "realized_pnl"]
    )
    assert calculate_tax_liability(df, config) == 0.0


def test_short_term_vs_long_term_rates():
    # Ordinary/Short-term rate: 30%, Preferential/Long-term rate: 10%
    config = TaxConfig(
        short_term_rate=Decimal("0.30"),
        long_term_rate=Decimal("0.10"),
        wash_sale_enabled=False,
    )

    # 1. Short-term gain: held for 10 days (<= 365 days)
    # 2. Long-term gain: held for 366 days (> 365 days)
    df = pd.DataFrame(
        [
            {
                "instrument_id": "BTCUSDT",
                "ts_opened": "2024-01-01 00:00:00+00:00",
                "ts_closed": "2024-01-11 00:00:00+00:00",
                "realized_pnl": "1000.00 USD",
            },
            {
                "instrument_id": "BTCUSDT",
                "ts_opened": "2024-01-01 00:00:00+00:00",
                "ts_closed": "2025-01-02 00:00:00+00:00",
                "realized_pnl": "1000.00 USD",
            },
        ]
    )

    # Total tax should be:
    # Year 2024: ST Gain 1000 * 0.3 = 300
    # Year 2025: LT Gain 1000 * 0.1 = 100
    # Total = 400
    assert calculate_tax_liability(df, config) == 400.0


def test_wash_sale_disallowance():
    config = TaxConfig(
        short_term_rate=Decimal("0.30"),
        long_term_rate=Decimal("0.10"),
        wash_sale_enabled=True,
        wash_sale_window_days=30,
    )

    # Position 1: Loss closed on Jan 15 (BTCUSDT)
    # Position 2: Repurchased (opened) on Feb 10 (BTCUSDT) -> 26 days after (within 30 days)
    # Position 3: Gain closed on Feb 28 (BTCUSDT)
    df = pd.DataFrame(
        [
            {
                "instrument_id": "BTCUSDT",
                "ts_opened": "2024-01-01 00:00:00+00:00",
                "ts_closed": "2024-01-15 00:00:00+00:00",
                "realized_pnl": "-1000.00 USD",  # Loss
            },
            {
                "instrument_id": "BTCUSDT",
                "ts_opened": "2024-02-10 00:00:00+00:00",
                "ts_closed": "2024-02-28 00:00:00+00:00",
                "realized_pnl": "2000.00 USD",  # Gain
            },
        ]
    )

    # The -1000 loss is disallowed due to wash sale (repurchased on Feb 10).
    # Taxable gain is just the 2000.00 USD gain.
    # Tax = 2000 * 0.3 = 600.
    assert calculate_tax_liability(df, config) == 600.0

    # Wash sale disabled:
    # The loss is allowed, so net gain is 2000 - 1000 = 1000.
    # Tax = 1000 * 0.3 = 300.
    config_disabled = TaxConfig(
        short_term_rate=Decimal("0.30"),
        long_term_rate=Decimal("0.10"),
        wash_sale_enabled=False,
    )
    assert calculate_tax_liability(df, config_disabled) == 300.0


def test_loss_offset_and_carryforward():
    # Year 1 (2024): 10000 ST loss
    # Year 2 (2025): 5000 ST gain
    df = pd.DataFrame(
        [
            {
                "instrument_id": "BTCUSDT",
                "ts_opened": "2024-01-01 00:00:00+00:00",
                "ts_closed": "2024-02-01 00:00:00+00:00",
                "realized_pnl": "-10000.00 USD",
            },
            {
                "instrument_id": "BTCUSDT",
                "ts_opened": "2025-01-01 00:00:00+00:00",
                "ts_closed": "2025-02-01 00:00:00+00:00",
                "realized_pnl": "5000.00 USD",
            },
        ]
    )

    # TaxConfig with offset limit of 3000
    config = TaxConfig(
        short_term_rate=Decimal("0.30"),
        long_term_rate=Decimal("0.10"),
        annual_ordinary_income_offset_limit=Decimal("3000"),
        wash_sale_enabled=False,
    )

    # Calculation:
    # 2024: Net ST = -10000. Tax = 0.
    #       Offset ordinary income by 3000.
    #       Carryforward = 10000 - 3000 = 7000.
    # 2025: Net ST = 5000 (gain) - 7000 (carryforward) = -2000. Tax = 0.
    #       Offset ordinary income by 2000.
    #       Carryforward = 0.
    # Total tax = 0.
    assert calculate_tax_liability(df, config) == 0.0

    # Let's verify if the gain was larger, say 10000:
    # 2025: Net ST = 10000 (gain) - 7000 (carryforward) = 3000.
    #       Tax = 3000 * 0.30 = 900.
    df_large_gain = pd.DataFrame(
        [
            {
                "instrument_id": "BTCUSDT",
                "ts_opened": "2024-01-01 00:00:00+00:00",
                "ts_closed": "2024-02-01 00:00:00+00:00",
                "realized_pnl": "-10000.00 USD",
            },
            {
                "instrument_id": "BTCUSDT",
                "ts_opened": "2025-01-01 00:00:00+00:00",
                "ts_closed": "2025-02-01 00:00:00+00:00",
                "realized_pnl": "10000.00 USD",
            },
        ]
    )
    assert calculate_tax_liability(df_large_gain, config) == 900.0


def test_compute_metrics_with_taxes(instrument, bar_type, small_bars, engine_config):
    from finance_rsi.engine.example_strategy import SmaCrossConfig, SmaCrossStrategy

    strategy = SmaCrossStrategy(
        config=SmaCrossConfig(
            instrument_id=instrument.id,
            bar_type=bar_type,
            trade_size=Decimal("1"),
            fast_period=5,
            slow_period=15,
        )
    )
    result = BacktestRunner(engine_config).run(
        instrument=instrument, bar_type=bar_type, bars=small_bars, strategy=strategy
    )
    tax_config = TaxConfig(
        short_term_rate=Decimal("0.35"),
        long_term_rate=Decimal("0.15"),
        wash_sale_enabled=True,
    )
    metrics_no_tax = compute_metrics(result, taxes=None)
    metrics_with_tax = compute_metrics(result, taxes=tax_config)

    assert metrics_no_tax.tax_liability == 0.0
    assert metrics_no_tax.post_tax_return_pct == metrics_no_tax.net_return_pct

    assert metrics_with_tax.tax_liability >= 0.0
    if metrics_with_tax.tax_liability > 0.0:
        assert metrics_with_tax.post_tax_return_pct < metrics_with_tax.net_return_pct
    else:
        assert metrics_with_tax.post_tax_return_pct == metrics_with_tax.net_return_pct
