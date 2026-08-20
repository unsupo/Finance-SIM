"""Builds NautilusTrader cost models from :class:`EngineConfig`.

Transaction costs are split into five additive components, all charged as
basis points of fill notional (except fixed commission):

1. Exchange maker/taker fee, computed from ``FeeConfig.maker_fee_bps`` /
   ``taker_fee_bps`` and the fill's own ``liquidity_side``. Computed
   directly here so ``FeeConfig`` is the single source of truth.
2. Broker commission: either a fixed amount per fill, or a variable % of
   notional.
3. Half-spread cost: half of the configured bid/ask spread, charged on
   every fill as an approximation of crossing the spread.
4. Volatility-scaled spread cost: dynamically scales the spread cost based
   on the rolling standard deviation of recent fill prices.
5. Market impact cost: size-based cost scaling with fill quantity to simulate
   walking the order book.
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
        self._recent_prices: dict[str, list[float]] = {}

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

        # Volatility-based dynamic spread scaling
        px_val = float(str(fill_px))
        symbol = str(instrument.id)
        if symbol not in self._recent_prices:
            self._recent_prices[symbol] = []
        self._recent_prices[symbol].append(px_val)
        if len(self._recent_prices[symbol]) > 20:
            self._recent_prices[symbol].pop(0)

        vol_mult = Decimal("1.0")
        if len(self._recent_prices[symbol]) >= 5 and self._cfg.spread_volatility_multiplier > Decimal("0.0"):
            prices = self._recent_prices[symbol]
            mean_px = sum(prices) / len(prices)
            variance = sum((p - mean_px) ** 2 for p in prices) / (len(prices) - 1)
            std_dev = variance ** 0.5
            volatility_pct = std_dev / mean_px if mean_px > 0 else 0.0
            vol_mult = Decimal("1.0") + self._cfg.spread_volatility_multiplier * Decimal(str(volatility_pct)) * Decimal("100.0")

        half_spread_cost = notional * ((self._cfg.spread_bps * vol_mult) / 2) / _BPS

        # Size-based market impact cost
        qty_val = Decimal(str(fill_qty))
        market_impact_bps = self._cfg.market_impact_coef * qty_val
        market_impact_cost = notional * market_impact_bps / _BPS

        total = exchange_fee + broker_commission + half_spread_cost + market_impact_cost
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
