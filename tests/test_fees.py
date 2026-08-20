"""CompositeFeeModel is exercised through a real backtest rather than by
hand-constructing NautilusTrader Order objects: Order/MarketOrder are Cython
extension types whose fields (like liquidity_side) are only writable by the
matching engine at fill time, so faking one is both fragile and not
representative of how the fee model is actually invoked in production.
"""

from __future__ import annotations

from decimal import Decimal

from finance_rsi.engine.config import (
    CommissionMode,
    EngineConfig,
    FeeConfig,
    SlippageConfig,
    VenueConfig,
)
from finance_rsi.engine.example_strategy import SmaCrossConfig, SmaCrossStrategy
from finance_rsi.engine.runner import BacktestRunner
from finance_rsi.utils.metrics import compute_metrics


def _run(instrument, bar_type, bars, engine_config):
    strategy = SmaCrossStrategy(
        config=SmaCrossConfig(
            instrument_id=instrument.id,
            bar_type=bar_type,
            trade_size=Decimal("0.1"),
            fast_period=5,
            slow_period=15,
        )
    )
    return BacktestRunner(engine_config).run(
        instrument=instrument, bar_type=bar_type, bars=bars, strategy=strategy
    )


def test_wider_spread_increases_total_commissions(instrument, bar_type, small_bars, engine_config):
    tight = engine_config.model_copy(
        update={"fees": engine_config.fees.model_copy(update={"spread_bps": Decimal(1)})}
    )
    wide = engine_config.model_copy(
        update={"fees": engine_config.fees.model_copy(update={"spread_bps": Decimal(20)})}
    )

    tight_metrics = compute_metrics(_run(instrument, bar_type, small_bars, tight))
    wide_metrics = compute_metrics(_run(instrument, bar_type, small_bars, wide))

    assert wide_metrics.total_commissions > tight_metrics.total_commissions


def test_zero_cost_config_has_zero_commissions(instrument, bar_type, small_bars):
    zero_cost = EngineConfig(
        fees=FeeConfig(
            maker_fee_bps=Decimal(0),
            taker_fee_bps=Decimal(0),
            commission_mode=CommissionMode.VARIABLE,
            variable_commission_bps=Decimal(0),
            spread_bps=Decimal(0),
        ),
        slippage=SlippageConfig(prob_slippage=Decimal(0), random_seed=1),
        venue=VenueConfig(account_type="MARGIN", max_leverage=Decimal(3)),
    )
    metrics = compute_metrics(_run(instrument, bar_type, small_bars, zero_cost))
    assert metrics.total_commissions == 0.0
    assert metrics.gross_return_pct == metrics.net_return_pct


def test_fixed_commission_mode_scales_with_trade_count_not_notional(
    instrument, bar_type, small_bars, engine_config
):
    fixed_cfg = engine_config.model_copy(
        update={
            "fees": FeeConfig(
                maker_fee_bps=Decimal(0),
                taker_fee_bps=Decimal(0),
                commission_mode=CommissionMode.FIXED,
                fixed_commission_per_fill=Decimal("2.00"),
                spread_bps=Decimal(0),
            )
        }
    )
    result = _run(instrument, bar_type, small_bars, fixed_cfg)
    metrics = compute_metrics(result)
    num_fills = len(result.fills_report)

    assert num_fills > 0
    assert abs(metrics.total_commissions - 2.00 * num_fills) < 1e-6


def test_maker_vs_taker_spread_cost(instrument):
    from unittest.mock import MagicMock

    from nautilus_trader.model.enums import LiquiditySide
    from nautilus_trader.model.objects import Price, Quantity

    from finance_rsi.engine.fees import CompositeFeeModel

    cfg = FeeConfig(
        maker_fee_bps=Decimal(0),
        taker_fee_bps=Decimal(0),
        commission_mode=CommissionMode.VARIABLE,
        variable_commission_bps=Decimal(0),
        spread_bps=Decimal(10),
    )
    model = CompositeFeeModel(cfg)

    maker_order = MagicMock()
    maker_order.liquidity_side = LiquiditySide.MAKER

    taker_order = MagicMock()
    taker_order.liquidity_side = LiquiditySide.TAKER

    fill_qty = Quantity.from_str("10")
    fill_px = Price.from_str("100")

    taker_fee = model.get_commission(taker_order, fill_qty, fill_px, instrument)
    maker_fee = model.get_commission(maker_order, fill_qty, fill_px, instrument)

    assert float(maker_fee.as_decimal()) == 0.5
    assert float(taker_fee.as_decimal()) == 0.5


def test_market_impact_increases_fees_with_size(instrument):
    from unittest.mock import MagicMock
    from nautilus_trader.model.enums import LiquiditySide
    from nautilus_trader.model.objects import Price, Quantity
    from finance_rsi.engine.fees import CompositeFeeModel

    cfg_no_impact = FeeConfig(
        maker_fee_bps=Decimal(0),
        taker_fee_bps=Decimal(0),
        commission_mode=CommissionMode.VARIABLE,
        variable_commission_bps=Decimal(0),
        spread_bps=Decimal(10),
        market_impact_coef=Decimal("0.0"),
    )
    cfg_impact = FeeConfig(
        maker_fee_bps=Decimal(0),
        taker_fee_bps=Decimal(0),
        commission_mode=CommissionMode.VARIABLE,
        variable_commission_bps=Decimal(0),
        spread_bps=Decimal(10),
        market_impact_coef=Decimal("5.0"),  # 5 bps per unit quantity
    )

    model_no_impact = CompositeFeeModel(cfg_no_impact)
    model_impact = CompositeFeeModel(cfg_impact)

    order = MagicMock()
    order.liquidity_side = LiquiditySide.MAKER

    fill_qty = Quantity.from_str("10")
    fill_px = Price.from_str("100")

    fee_no_impact = model_no_impact.get_commission(order, fill_qty, fill_px, instrument)
    fee_impact = model_impact.get_commission(order, fill_qty, fill_px, instrument)

    # Base cost = 1000 notional * 5 bps spread = 0.5
    # Impact cost = 1000 notional * (5 bps * 10 qty) / 10000 = 1000 * 50 / 10000 = 5.0
    # Total impact fee = 5.5
    assert float(fee_no_impact.as_decimal()) == 0.5
    assert float(fee_impact.as_decimal()) == 5.5


def test_dynamic_spread_volatility_multiplier(instrument):
    from unittest.mock import MagicMock
    from nautilus_trader.model.enums import LiquiditySide
    from nautilus_trader.model.objects import Price, Quantity
    from finance_rsi.engine.fees import CompositeFeeModel

    cfg = FeeConfig(
        maker_fee_bps=Decimal(0),
        taker_fee_bps=Decimal(0),
        commission_mode=CommissionMode.VARIABLE,
        variable_commission_bps=Decimal(0),
        spread_bps=Decimal(10),
        spread_volatility_multiplier=Decimal("2.0"),
    )
    model = CompositeFeeModel(cfg)

    order = MagicMock()
    order.liquidity_side = MagicMock()

    qty = Quantity.from_str("1")

    # Feed 10 prices to model to establish a history and trigger std dev
    # First 5 prices are flat (low vol): 100, 100, 100, 100, 100
    for _ in range(5):
        fee_low = model.get_commission(order, qty, Price.from_str("100"), instrument)

    # Base cost = 100 notional * 5 bps = 0.05
    assert abs(float(fee_low.as_decimal()) - 0.05) < 1e-6

    # Feed volatile prices: 100, 150, 80, 120, 90
    for px in ["150", "80", "120", "90"]:
        model.get_commission(order, qty, Price.from_str(px), instrument)
    fee_high = model.get_commission(order, qty, Price.from_str("140"), instrument)

    # Highly volatile, spread fee should be scaled up due to vol multiplier
    assert float(fee_high.as_decimal()) > 0.07  # Volatility multiplier should scale spread > base 0.05
