"""Minimal baseline strategy, used to exercise BacktestRunner end-to-end.

Not meant to be profitable -- it exists so Phase 1 can prove the engine,
cost models, and metrics pipeline work together before any agent-generated
strategy exists. Later phases' Strategy Compiler Agent emits strategies
shaped like this one: a StrategyConfig carrying instrument/sizing, and an
on_bar handler that explicitly flattens before reversing (never scales into
an existing position), which is what keeps position size bounded.
"""

from __future__ import annotations

from decimal import Decimal

from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy, StrategyConfig


class SmaCrossConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trade_size: Decimal
    fast_period: int = 10
    slow_period: int = 30


class SmaCrossStrategy(Strategy):
    """Holds at most one position, flipping direction on an SMA cross."""

    def __init__(self, config: SmaCrossConfig) -> None:
        super().__init__(config)
        self.fast_sma = SimpleMovingAverage(config.fast_period)
        self.slow_sma = SimpleMovingAverage(config.slow_period)
        self.instrument = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument {self.config.instrument_id} not found")
            self.stop()
            return
        self.register_indicator_for_bars(self.config.bar_type, self.fast_sma)
        self.register_indicator_for_bars(self.config.bar_type, self.slow_sma)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if not (self.fast_sma.initialized and self.slow_sma.initialized):
            return
        if bar.is_single_price():
            return

        qty = self.instrument.make_qty(self.config.trade_size)
        instrument_id = self.config.instrument_id

        if self.fast_sma.value > self.slow_sma.value:
            if self.portfolio.is_net_short(instrument_id):
                self.close_all_positions(instrument_id)
            if self.portfolio.is_flat(instrument_id):
                self.submit_order(self.order_factory.market(instrument_id, OrderSide.BUY, qty))
        elif self.fast_sma.value < self.slow_sma.value:
            if self.portfolio.is_net_long(instrument_id):
                self.close_all_positions(instrument_id)
            if self.portfolio.is_flat(instrument_id):
                self.submit_order(self.order_factory.market(instrument_id, OrderSide.SELL, qty))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id)
