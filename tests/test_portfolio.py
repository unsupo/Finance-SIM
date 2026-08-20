from __future__ import annotations

from decimal import Decimal

import pytest

from finance_rsi.engine.buy_and_hold_strategy import BuyAndHoldConfig, BuyAndHoldStrategy
from finance_rsi.engine.config import CommissionMode, EngineConfig, FeeConfig, SlippageConfig, VenueConfig
from finance_rsi.engine.data import bar_type_1day, generate_synthetic_ohlcv, make_equity_instrument, ohlcv_to_bars
from finance_rsi.engine.portfolio import combine_sleeves
from finance_rsi.engine.runner import BacktestRunner
from finance_rsi.utils.metrics import compute_metrics


def _run_sleeve(ticker: str, seed: int, starting_balance: Decimal):
    instrument = make_equity_instrument(ticker, "SIM")
    bar_type = bar_type_1day(instrument.id)
    df = generate_synthetic_ohlcv(
        n_bars=300, freq="1D", start="2020-01-01T00:00:00Z", start_price=100.0,
        drift=0.0005, volatility=0.01, seed=seed,
    )
    bars = ohlcv_to_bars(df, bar_type, price_precision=instrument.price_precision, size_precision=instrument.size_precision)
    cfg = EngineConfig(
        fees=FeeConfig(maker_fee_bps=Decimal("0"), taker_fee_bps=Decimal("0"),
                        commission_mode=CommissionMode.FIXED, fixed_commission_per_fill=Decimal("0"),
                        spread_bps=Decimal("2")),
        slippage=SlippageConfig(prob_slippage=Decimal("0.05"), random_seed=seed),
        venue=VenueConfig(account_type="CASH", starting_balance=starting_balance, currency="USD"),
    )
    strategy = BuyAndHoldStrategy(config=BuyAndHoldConfig(instrument_id=instrument.id, bar_type=bar_type))
    return BacktestRunner(cfg).run(instrument=instrument, bar_type=bar_type, bars=bars, strategy=strategy)


def test_combine_sleeves_sums_equity_and_preserves_total_capital():
    total = Decimal("10000")
    per_sleeve = total / 2
    sleeves = [_run_sleeve("AAA", 1, per_sleeve), _run_sleeve("BBB", 2, per_sleeve)]

    combined = combine_sleeves(sleeves, total)

    # Day one, before any commission/drift: combined equity should equal
    # the sum of each sleeve's own day-one equity (i.e. summing the curves
    # actually happened, rather than e.g. only keeping one sleeve's curve).
    expected_first_value = sum(s.equity_curve.iloc[0] for s in sleeves)
    assert combined.equity_curve.iloc[0] == pytest.approx(expected_first_value)
    assert combined.equity_curve.index.is_monotonic_increasing
    assert not combined.equity_curve.index.duplicated().any()


def test_combine_sleeves_position_ids_do_not_collide_across_sleeves():
    total = Decimal("10000")
    per_sleeve = total / 2
    # Same ticker in both sleeves -> both strategies independently number
    # their first position "-000", which must not collide after combining.
    sleeves = [_run_sleeve("AAA", 1, per_sleeve), _run_sleeve("AAA", 2, per_sleeve)]

    combined = combine_sleeves(sleeves, total)

    assert combined.positions_report.index.is_unique
    assert combined.fills_report.index.is_unique
    assert len(combined.positions_report) == sum(len(s.positions_report) for s in sleeves)


def test_combine_sleeves_result_works_unchanged_with_compute_metrics():
    total = Decimal("10000")
    per_sleeve = total / 3
    sleeves = [_run_sleeve(t, i, per_sleeve) for i, t in enumerate(["AAA", "BBB", "CCC"], start=1)]

    combined = combine_sleeves(sleeves, total)
    metrics = compute_metrics(combined, periods_per_year=252)

    assert metrics.starting_balance == 10000.0
    assert metrics.ending_balance > 0
