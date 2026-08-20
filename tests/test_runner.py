from __future__ import annotations

from decimal import Decimal

from finance_rsi.engine.buy_and_hold_strategy import BuyAndHoldConfig, BuyAndHoldStrategy
from finance_rsi.engine.config import (
    CommissionMode,
    EngineConfig,
    FeeConfig,
    SlippageConfig,
    VenueConfig,
)
from finance_rsi.engine.data import make_equity_instrument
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


def test_equity_curve_tracks_price_after_cash_account_buy_and_hold():
    """Regression test: account_report["total"] on a CASH account only
    updates on cash-balance changes (i.e. fills), so after a single
    buy-and-hold trade it goes flat for the rest of the backtest even
    though the position's market value keeps moving. equity_curve (from
    EquityCurveRecorder) must reflect the price trend instead.
    """
    from finance_rsi.engine.data import bar_type_1day, generate_synthetic_ohlcv, ohlcv_to_bars

    instrument = make_equity_instrument("VTI", "SIM")
    bar_type = bar_type_1day(instrument.id)
    # Strong upward drift so mark-to-market growth is unambiguous.
    df = generate_synthetic_ohlcv(
        n_bars=200, freq="1D", drift=0.003, volatility=0.01, start_price=100.0, seed=5
    )
    bars = ohlcv_to_bars(
        df,
        bar_type,
        price_precision=instrument.price_precision,
        size_precision=instrument.size_precision,
    )

    cfg = EngineConfig(
        fees=FeeConfig(
            maker_fee_bps=Decimal(0),
            taker_fee_bps=Decimal(0),
            commission_mode=CommissionMode.FIXED,
            fixed_commission_per_fill=Decimal(0),
            spread_bps=Decimal(0),
        ),
        slippage=SlippageConfig(prob_slippage=Decimal(0), random_seed=1),
        venue=VenueConfig(account_type="CASH", starting_balance=Decimal(10000), currency="USD"),
    )
    strategy = BuyAndHoldStrategy(
        config=BuyAndHoldConfig(instrument_id=instrument.id, bar_type=bar_type)
    )
    result = BacktestRunner(cfg).run(
        instrument=instrument, bar_type=bar_type, bars=bars, strategy=strategy
    )

    # The bug this guards against: account_report["total"] only changes on
    # cash-balance events (the buy fill(s), possibly split into partials),
    # then goes flat for the rest of the 200-bar run even as price moves.
    account_totals = result.account_report["total"].astype(str).str.split(" ").str[0].astype(float)
    assert account_totals.nunique() <= 5

    # equity_curve must instead grow with the strong upward price drift.
    equity = result.equity_curve
    assert len(equity) > 100
    assert equity.iloc[-1] > equity.iloc[10] * 1.5


def test_runner_borrow_fees_dynamic():
    """Verify that daily borrow fees on short positions are dynamically deducted

    from the account balance during the simulation itself, reducing ending equity.
    """
    from nautilus_trader.model.enums import OrderSide
    from nautilus_trader.trading.strategy import Strategy
    from finance_rsi.engine.data import bar_type_1day, generate_synthetic_ohlcv, ohlcv_to_bars

    class SellAndHoldStrategy(Strategy):
        def __init__(self, config: BuyAndHoldConfig) -> None:
            super().__init__(config)
            self.instrument = None
            self._sold = False

        def on_start(self) -> None:
            self.instrument = self.cache.instrument(self.config.instrument_id)
            self.subscribe_bars(self.config.bar_type)

        def on_bar(self, bar: Bar) -> None:
            if self._sold:
                return
            account = self.portfolio.account(self.instrument.id.venue)
            cash = account.balance_free(self.instrument.quote_currency)
            budget = Decimal(str(cash.as_double())) * self.config.cash_fraction
            shares = int(budget / Decimal(str(bar.close)))
            if shares <= 0:
                return
            qty = self.instrument.make_qty(shares)
            self.submit_order(self.order_factory.market(self.config.instrument_id, OrderSide.SELL, qty))
            self._sold = True

    instrument = make_equity_instrument("BTC", "SIM")
    bar_type = bar_type_1day(instrument.id)
    # Generate flat ohlcv to isolate borrow fee impact (no price movement)
    df = generate_synthetic_ohlcv(
        n_bars=30, freq="1D", drift=0.0, volatility=0.0, start_price=100.0, seed=5
    )
    bars = ohlcv_to_bars(
        df,
        bar_type,
        price_precision=instrument.price_precision,
        size_precision=instrument.size_precision,
    )

    # 1. Run without borrow fee
    cfg_no_fee = EngineConfig(
        fees=FeeConfig(
            maker_fee_bps=Decimal(0),
            taker_fee_bps=Decimal(0),
            commission_mode=CommissionMode.FIXED,
            fixed_commission_per_fill=Decimal(0),
            spread_bps=Decimal(0),
        ),
        slippage=SlippageConfig(prob_slippage=Decimal(0), random_seed=1),
        venue=VenueConfig(
            account_type="MARGIN",
            starting_balance=Decimal(10000),
            currency="USD",
            daily_borrow_rate_bps=Decimal(0),
        ),
    )
    strategy1 = SellAndHoldStrategy(
        config=BuyAndHoldConfig(instrument_id=instrument.id, bar_type=bar_type, cash_fraction=Decimal("0.5"))
    )
    result_no_fee = BacktestRunner(cfg_no_fee).run(
        instrument=instrument, bar_type=bar_type, bars=bars, strategy=strategy1
    )

    # 2. Run with borrow fee of 100 bps (1% daily)
    cfg_with_fee = EngineConfig(
        fees=FeeConfig(
            maker_fee_bps=Decimal(0),
            taker_fee_bps=Decimal(0),
            commission_mode=CommissionMode.FIXED,
            fixed_commission_per_fill=Decimal(0),
            spread_bps=Decimal(0),
        ),
        slippage=SlippageConfig(prob_slippage=Decimal(0), random_seed=1),
        venue=VenueConfig(
            account_type="MARGIN",
            starting_balance=Decimal(10000),
            currency="USD",
            daily_borrow_rate_bps=Decimal(100),  # 100 bps = 1% per day
        ),
    )
    strategy2 = SellAndHoldStrategy(
        config=BuyAndHoldConfig(instrument_id=instrument.id, bar_type=bar_type, cash_fraction=Decimal("0.5"))
    )
    result_with_fee = BacktestRunner(cfg_with_fee).run(
        instrument=instrument, bar_type=bar_type, bars=bars, strategy=strategy2
    )

    # With borrow fee enabled, the ending balance/equity must be significantly lower
    assert result_with_fee.equity_curve.iloc[-1] < result_no_fee.equity_curve.iloc[-1]
    
    # Calculate metrics to ensure total_borrow_fees is non-zero
    from finance_rsi.utils.metrics import compute_metrics
    metrics = compute_metrics(result_with_fee)
    assert metrics.total_borrow_fees > 0
    assert metrics.ending_balance == float(result_with_fee.equity_curve.iloc[-1])

