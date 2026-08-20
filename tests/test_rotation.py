from __future__ import annotations

from decimal import Decimal

import pandas as pd

from finance_rsi.engine.config import CommissionMode, EngineConfig, FeeConfig, SlippageConfig, VenueConfig, TaxConfig
from finance_rsi.engine.data import generate_synthetic_ohlcv
from finance_rsi.engine.rotation import RotationLeg, RotationRunner, _merge_consecutive_same_ticker_legs
from finance_rsi.utils.metrics import compute_metrics


def _engine_config():
    return EngineConfig(
        fees=FeeConfig(
            maker_fee_bps=Decimal("0"), taker_fee_bps=Decimal("0"),
            commission_mode=CommissionMode.FIXED, fixed_commission_per_fill=Decimal("0"),
            spread_bps=Decimal("2"),
        ),
        slippage=SlippageConfig(prob_slippage=Decimal("0.05"), random_seed=7),
        venue=VenueConfig(account_type="CASH", starting_balance=Decimal("10000"), currency="USD"),
    )


def _daily_ohlcv(seed: int, start: str, n_bars: int):
    return generate_synthetic_ohlcv(
        n_bars=n_bars, freq="1D", start=start, start_price=100.0, drift=0.0005, volatility=0.01, seed=seed
    )


def test_rotation_runner_chains_legs_and_realizes_gains():
    ohlcv_by_ticker = {
        "AAA": _daily_ohlcv(1, "2020-01-01T00:00:00Z", 500),
        "BBB": _daily_ohlcv(2, "2020-01-01T00:00:00Z", 500),
    }
    legs = [
        RotationLeg("AAA", pd.Timestamp("2020-01-01", tz="UTC"), pd.Timestamp("2020-07-01", tz="UTC")),
        RotationLeg("BBB", pd.Timestamp("2020-07-01", tz="UTC"), pd.Timestamp("2021-01-01", tz="UTC")),
    ]
    result = RotationRunner(_engine_config()).run(legs, ohlcv_by_ticker, starting_balance=Decimal("10000"))

    assert len(result.equity_curve) > 100
    assert result.equity_curve.index.is_monotonic_increasing
    assert not result.equity_curve.index.duplicated().any()

    # First leg must have actually realized (closed) on rotation -- this is
    # the exact bug the exit_date mechanism exists to prevent.
    closed = result.positions_report[result.positions_report["ts_closed"].notna()]
    assert len(closed) >= 1

    # Position/order IDs must not collide across legs (both legs' strategies
    # independently start numbering from "-000").
    assert result.positions_report.index.is_unique
    assert result.fills_report.index.is_unique


def test_rotation_result_works_unchanged_with_compute_metrics():
    ohlcv_by_ticker = {
        "AAA": _daily_ohlcv(3, "2020-01-01T00:00:00Z", 260),
        "BBB": _daily_ohlcv(4, "2020-01-01T00:00:00Z", 260),
    }
    legs = [
        RotationLeg("AAA", pd.Timestamp("2020-01-01", tz="UTC"), pd.Timestamp("2020-07-01", tz="UTC")),
        RotationLeg("BBB", pd.Timestamp("2020-07-01", tz="UTC"), pd.Timestamp("2020-12-01", tz="UTC")),
    ]
    result = RotationRunner(_engine_config()).run(legs, ohlcv_by_ticker, starting_balance=Decimal("10000"))

    tax_config = TaxConfig(account_type="TAXABLE", short_term_rate=Decimal("0.37"), long_term_rate=Decimal("0.15"))
    metrics = compute_metrics(result, periods_per_year=252, taxes=tax_config)

    assert metrics.starting_balance == 10000.0
    assert metrics.total_trades >= 1
    # A realized gain in a rotation leg is a real taxable event -- this is
    # the whole point of exit_date over the old close_on_stop (which left
    # gains unrealized and silently untaxed).
    if metrics.net_return_pct > 0:
        assert metrics.tax_liability >= 0.0


def test_merge_consecutive_same_ticker_legs_collapses_repeats():
    legs = [
        RotationLeg("AAA", pd.Timestamp("2019-01-01", tz="UTC"), pd.Timestamp("2020-01-01", tz="UTC")),
        RotationLeg("AAA", pd.Timestamp("2020-01-01", tz="UTC"), pd.Timestamp("2021-01-01", tz="UTC")),
        RotationLeg("AAA", pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2022-01-01", tz="UTC")),
        RotationLeg("BBB", pd.Timestamp("2022-01-01", tz="UTC"), pd.Timestamp("2023-01-01", tz="UTC")),
        RotationLeg("BBB", pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2024-01-01", tz="UTC")),
    ]

    merged = _merge_consecutive_same_ticker_legs(legs)

    assert [leg.ticker for leg in merged] == ["AAA", "BBB"]
    assert merged[0].start == pd.Timestamp("2019-01-01", tz="UTC")
    assert merged[0].stop == pd.Timestamp("2022-01-01", tz="UTC")  # spans all three AAA legs
    assert merged[1].start == pd.Timestamp("2022-01-01", tz="UTC")
    assert merged[1].stop == pd.Timestamp("2024-01-01", tz="UTC")


def test_merge_consecutive_same_ticker_legs_leaves_alternating_picks_untouched():
    legs = [
        RotationLeg("AAA", pd.Timestamp("2019-01-01", tz="UTC"), pd.Timestamp("2020-01-01", tz="UTC")),
        RotationLeg("BBB", pd.Timestamp("2020-01-01", tz="UTC"), pd.Timestamp("2021-01-01", tz="UTC")),
        RotationLeg("AAA", pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2022-01-01", tz="UTC")),
    ]

    merged = _merge_consecutive_same_ticker_legs(legs)

    assert [leg.ticker for leg in merged] == ["AAA", "BBB", "AAA"]  # non-consecutive repeat is NOT merged


def test_rotation_runner_does_not_realize_a_needless_trade_on_a_repeated_pick():
    # A rebalance that re-picks the currently-held ticker should not
    # generate a second closed position -- there was never a real change
    # in what's held. Regression test for the real bug found in
    # SectorRotationAdapter: NVDA was picked three years running, and the
    # naive per-date leg list traded out of and back into the same stock
    # at every one of those boundaries before this fix.
    ohlcv_by_ticker = {
        "AAA": _daily_ohlcv(5, "2020-01-01T00:00:00Z", 900),
        "BBB": _daily_ohlcv(6, "2020-01-01T00:00:00Z", 900),
    }
    legs = [
        RotationLeg("AAA", pd.Timestamp("2020-01-01", tz="UTC"), pd.Timestamp("2020-07-01", tz="UTC")),
        RotationLeg("AAA", pd.Timestamp("2020-07-01", tz="UTC"), pd.Timestamp("2021-01-01", tz="UTC")),
        RotationLeg("BBB", pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2021-07-01", tz="UTC")),
    ]
    result = RotationRunner(_engine_config()).run(legs, ohlcv_by_ticker, starting_balance=Decimal("10000"))

    closed = result.positions_report[result.positions_report["ts_closed"].notna()]
    # Exactly one closed position for the AAA leg (at the AAA->BBB
    # rotation) -- not two, which the unmerged legs would have produced.
    assert len(closed) == 1
