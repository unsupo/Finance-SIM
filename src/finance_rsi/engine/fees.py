"""Builds NautilusTrader cost models from :class:`EngineConfig`.

Transaction costs are split into three additive components, all charged as
basis points of fill notional (except fixed commission):

1. Exchange maker/taker fee, computed from ``FeeConfig.maker_fee_bps`` /
   ``taker_fee_bps`` and the fill's own ``liquidity_side``. Computed
   directly here (rather than delegating to NautilusTrader's
   ``MakerTakerFeeModel``, which instead reads rates off the *instrument*
   object) so ``FeeConfig`` -- not however the instrument happened to be
   constructed -- is the single source of truth for exchange fees.
2. Broker commission: either a fixed amount per fill, or a variable % of
   notional.
3. Half-spread cost: half of the configured bid/ask spread, charged on
   every fill as an approximation of crossing the spread.
"""

from __future__ import annotations

from decimal import Decimal

from nautilus_trader.backtest.models import FeeModel, FillModel, LatencyModel
from nautilus_trader.model.enums import LiquiditySide
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Money, Price, Quantity
from nautilus_trader.model.orders import Order

from finance_rsi.engine.config import CommissionMode, FeeConfig, SlippageConfig

_BPS = Decimal(10000)


class CompositeFeeModel(FeeModel):
    """Exchange fee + broker commission + half-spread, summed per fill."""

    def __init__(self, fee_config: FeeConfig) -> None:
        super().__init__()
        self._cfg = fee_config

    def get_commission(
        self,
        order: Order,
        fill_qty: Quantity,
        fill_px: Price,
        instrument: Instrument,
    ) -> Money:
        notional = Decimal(str(fill_qty)) * Decimal(str(fill_px))
        currency = instrument.quote_currency

        exchange_fee_bps = (
            self._cfg.maker_fee_bps
            if order.liquidity_side == LiquiditySide.MAKER
            else self._cfg.taker_fee_bps
        )
        exchange_fee = notional * exchange_fee_bps / _BPS

        if self._cfg.commission_mode is CommissionMode.FIXED:
            broker_commission = self._cfg.fixed_commission_per_fill
        else:
            broker_commission = notional * self._cfg.variable_commission_bps / _BPS

        if order.liquidity_side == LiquiditySide.TAKER:
            half_spread_cost = notional * (self._cfg.spread_bps / 2) / _BPS
        else:
            half_spread_cost = Decimal(0)

        total = exchange_fee + broker_commission + half_spread_cost
        return Money(total, currency)


def build_fee_model(fee_config: FeeConfig) -> FeeModel:
    return CompositeFeeModel(fee_config)


def build_fill_model(slippage_config: SlippageConfig) -> FillModel:
    kwargs: dict = {"prob_slippage": float(slippage_config.prob_slippage)}
    if slippage_config.random_seed is not None:
        kwargs["random_seed"] = slippage_config.random_seed
    return FillModel(**kwargs)


def build_latency_model(slippage_config: SlippageConfig) -> LatencyModel:
    ms_to_ns = 1_000_000
    return LatencyModel(
        base_latency_nanos=slippage_config.base_latency_ms * ms_to_ns,
        insert_latency_nanos=slippage_config.insert_latency_ms * ms_to_ns,
        update_latency_nanos=slippage_config.update_latency_ms * ms_to_ns,
        cancel_latency_nanos=slippage_config.cancel_latency_ms * ms_to_ns,
    )
