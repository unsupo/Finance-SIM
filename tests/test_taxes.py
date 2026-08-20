from __future__ import annotations

from decimal import Decimal
import pandas as pd
import pytest

from finance_rsi.engine.config import TaxConfig
from finance_rsi.utils.taxes import after_tax_equity_curve, calculate_tax_liability
from finance_rsi.utils.metrics import compute_metrics, BacktestMetrics
from finance_rsi.engine.runner import BacktestRunner


def test_calculate_tax_liability_empty():
    config = TaxConfig()
    df = pd.DataFrame(
        columns=["trader_id", "instrument_id", "ts_opened", "ts_closed", "realized_pnl"]
    )
    assert calculate_tax_liability(df, config) == 0.0


def test_after_tax_equity_curve_handles_positions_report_with_no_columns_at_all():
    # A strategy that never opens a position (e.g. a dud agent proposal, or
    # any strategy that simply never triggered in a short window) produces
    # a truly-empty positions_report -- zero rows *and no ts_closed column
    # at all* -- not just zero rows of an otherwise-normal frame. This used
    # to raise KeyError before returning the untouched pretax curve.
    positions = pd.DataFrame()
    equity = pd.Series([100.0, 101.0, 102.0], index=pd.date_range("2020-01-01", periods=3, tz="UTC"))
    config = TaxConfig(account_type="TAXABLE")

    result = after_tax_equity_curve(positions, equity, config)
    pd.testing.assert_series_equal(result, equity)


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

    # Case 1: Replacement position is closed. Loss is deferred to replacement,
    # and then realized when replacement is closed.
    # Net gain = 2000 - 1000 = 1000. Tax = 1000 * 0.3 = 300.
    df_closed_replacement = pd.DataFrame(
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
    assert calculate_tax_liability(df_closed_replacement, config) == 300.0

    # Case 2: Replacement position is NOT closed (open at end of period).
    # The loss is deferred into the open position and NOT realized during this tax year.
    # The only closed position is the loss (taxable PnL = 0.0), so tax = 0.
    df_open_replacement = pd.DataFrame(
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
                "ts_closed": None,  # Not closed
                "realized_pnl": "0.00 USD",
            },
        ]
    )
    assert calculate_tax_liability(df_open_replacement, config) == 0.0

    # Case 3: Wash sale disabled. Loss is allowed immediately.
    # Net gain = 2000 - 1000 = 1000. Tax = 1000 * 0.3 = 300.
    config_disabled = TaxConfig(
        short_term_rate=Decimal("0.30"),
        long_term_rate=Decimal("0.10"),
        wash_sale_enabled=False,
    )
    assert calculate_tax_liability(df_closed_replacement, config_disabled) == 300.0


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


def test_proportional_wash_sale():
    config = TaxConfig(
        short_term_rate=Decimal("0.30"),
        long_term_rate=Decimal("0.10"),
        wash_sale_enabled=True,
        wash_sale_window_days=30,
    )

    # Loss sale: 10 shares, -$1000 PnL
    # Replacement purchase: 5 shares. Only 50% of the loss should be disallowed.
    # 50% of -$1000 is -$500 taxable.
    # The replacement position is not closed, so the disallowed $500 is deferred.
    # Taxable PnL = -$500. This year offset is -$500, so tax liability = 0.
    # Let's net it against another short-term gain of $1000 to show the exact tax impact.
    # Net taxable income = $1000 (gain) - $500 (allowed loss) = $500.
    # Tax = 500 * 0.3 = 150.
    df = pd.DataFrame(
        [
            {
                "instrument_id": "BTCUSDT",
                "ts_opened": "2024-01-01 00:00:00+00:00",
                "ts_closed": "2024-01-15 00:00:00+00:00",
                "realized_pnl": "-1000.00 USD",  # Loss
                "quantity": "10.0",
            },
            {
                "instrument_id": "BTCUSDT",
                "ts_opened": "2024-02-10 00:00:00+00:00",
                "ts_closed": None,  # Not closed replacement
                "realized_pnl": "0.00 USD",
                "quantity": "5.0",  # Sized 5.0 (half of loss size)
            },
            {
                "instrument_id": "BTCUSDT",
                "ts_opened": "2024-03-01 00:00:00+00:00",
                "ts_closed": "2024-03-05 00:00:00+00:00",
                "realized_pnl": "1000.00 USD",  # Short-term gain
                "quantity": "1.0",
            },
        ]
    )

    # Net short-term taxable gains: 1000 (gain) + (-500 taxable loss) = 500.
    # Tax = 500 * 0.30 = 150.0.
    assert calculate_tax_liability(df, config) == 150.0


def test_roth_and_traditional_ira_owe_no_tax():
    df = pd.DataFrame(
        [
            {
                "instrument_id": "BTCUSDT",
                "ts_opened": "2024-01-01 00:00:00+00:00",
                "ts_closed": "2024-01-11 00:00:00+00:00",
                "realized_pnl": "50000.00 USD",  # large short-term gain
            },
        ]
    )
    taxable = TaxConfig(account_type="TAXABLE", short_term_rate=Decimal("0.37"), wash_sale_enabled=False)
    roth = TaxConfig(account_type="ROTH_IRA", short_term_rate=Decimal("0.37"), wash_sale_enabled=False)
    traditional = TaxConfig(
        account_type="TRADITIONAL_IRA", short_term_rate=Decimal("0.37"), wash_sale_enabled=False
    )

    assert calculate_tax_liability(df, taxable) == pytest.approx(18500.0)
    assert calculate_tax_liability(df, roth) == 0.0
    assert calculate_tax_liability(df, traditional) == 0.0


def test_wash_sale_holding_period_adjustment():
    config = TaxConfig(
        short_term_rate=Decimal("0.30"),
        long_term_rate=Decimal("0.10"),
        wash_sale_enabled=True,
        wash_sale_window_days=30,
    )

    # 1. Loss position: held for 10 days (Jan 1 to Jan 11)
    # 2. Replacement position: opened Jan 20, 2024, closed Jan 15, 2025 (holding period = 360 days)
    # Without holding period adjustment: 360 days <= 365 days -> short term (30% rate).
    # With holding period adjustment: 360 + 10 = 370 days > 365 days -> long term (10% rate).
    df = pd.DataFrame(
        [
            {
                "instrument_id": "BTCUSDT",
                "ts_opened": "2024-01-01 00:00:00+00:00",
                "ts_closed": "2024-01-11 00:00:00+00:00",
                "realized_pnl": "-1000.00 USD",
                "quantity": "1.0",
            },
            {
                "instrument_id": "BTCUSDT",
                "ts_opened": "2024-01-20 00:00:00+00:00",
                "ts_closed": "2025-01-15 00:00:00+00:00",
                "realized_pnl": "2000.00 USD",
                "quantity": "1.0",
            },
        ]
    )

    # Net taxable gain on replacement = 2000 (gain) - 1000 (deferred loss) = 1000.
    # Since holding period is adjusted to 370 days, it should be taxed at the long-term rate of 10%.
    # Expected tax = 1000 * 0.10 = 100.0
    assert calculate_tax_liability(df, config) == 100.0


def test_after_tax_equity_curve_final_value_matches_one_shot_calculation():
    """Regression test for a real bug: an earlier hand-rolled version of
    this function looped over tax years and did `curve -= cum_tax` per
    year, which stacks every prior year's *cumulative* tax on top of the
    others instead of the latest one superseding them. With >= 3 tax
    years, that understates after-tax equity by roughly 2x. The fix
    (assign the running deduction rather than accumulate it) must make the
    curve's final value match calling calculate_tax_liability once on the
    full position set.
    """
    config = TaxConfig(short_term_rate=Decimal("0.30"), long_term_rate=Decimal("0.10"), wash_sale_enabled=False)

    positions = pd.DataFrame(
        [
            {"instrument_id": "AAA", "ts_opened": "2020-01-01 00:00:00+00:00",
             "ts_closed": "2020-06-01 00:00:00+00:00", "realized_pnl": "1000.00 USD"},
            {"instrument_id": "BBB", "ts_opened": "2021-01-01 00:00:00+00:00",
             "ts_closed": "2021-06-01 00:00:00+00:00", "realized_pnl": "2000.00 USD"},
            {"instrument_id": "CCC", "ts_opened": "2022-01-01 00:00:00+00:00",
             "ts_closed": "2022-06-01 00:00:00+00:00", "realized_pnl": "3000.00 USD"},
            {"instrument_id": "DDD", "ts_opened": "2023-01-01 00:00:00+00:00",
             "ts_closed": "2023-06-01 00:00:00+00:00", "realized_pnl": "4000.00 USD"},
        ]
    )
    equity_curve = pd.Series(
        [100_000.0] * 5,
        index=pd.to_datetime(
            ["2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01"], utc=True
        ),
    )

    curve = after_tax_equity_curve(positions, equity_curve, config)

    expected_total_tax = calculate_tax_liability(positions, config)
    assert expected_total_tax == pytest.approx((1000.0 + 2000.0 + 3000.0 + 4000.0) * 0.30)
    assert curve.iloc[-1] == pytest.approx(100_000.0 - expected_total_tax)

    # The bug specifically produced a final value far below the correct
    # one -- pin the regression explicitly, not just via approx equality.
    buggy_value = 100_000.0 - sum(
        calculate_tax_liability(positions[positions["ts_closed"] <= f"{y}-12-31"], config)
        for y in (2020, 2021, 2022, 2023)
    )
    assert curve.iloc[-1] > buggy_value
