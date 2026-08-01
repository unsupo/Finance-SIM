"""Naive "buy low, sell high" strategy: the textbook retail-investor mental
model, implemented literally via RSI thresholds.

Buys when RSI signals oversold ("it's low"), sells the entire position when
RSI signals overbought ("it's high"). Long-only, no shorting, no position
sizing sophistication, no trend filter -- deliberately naive, as a foil to
buy-and-hold. The obvious failure mode this is expected to demonstrate: in
a security with positive long-run drift, "sell high" repeatedly exits
winners early and "buy low" repeatedly re-enters after paying the round
trip in fees/spread/tax, so the strategy can easily underperform simply
holding through the same drift.
"""

from __future__ import annotations

from decimal import Decimal

from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy, StrategyConfig


class NaiveBuyLowSellHighConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trade_size: Decimal
    rsi_period: int = 14
    oversold: float = 30.0
    """Buy when RSI drops below this ("low")."""

    overbought: float = 70.0
    """Sell the whole position when RSI rises above this ("high")."""


class NaiveBuyLowSellHighStrategy(Strategy):
    def __init__(self, config: NaiveBuyLowSellHighConfig) -> None:
        super().__init__(config)
        self.rsi = RelativeStrengthIndex(config.rsi_period)
        self.instrument = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument {self.config.instrument_id} not found")
            self.stop()
            return
        self.register_indicator_for_bars(self.config.bar_type, self.rsi)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if not self.rsi.initialized:
            return

        instrument_id = self.config.instrument_id
        is_flat = self.portfolio.is_flat(instrument_id)
        is_long = self.portfolio.is_net_long(instrument_id)

        # NautilusTrader's RelativeStrengthIndex.value is scaled 0.0-1.0,
        # not the conventional 0-100 -- rescale so oversold/overbought stay
        # in familiar RSI terms (30/70) rather than forcing callers to pass
        # 0.3/0.7.
        rsi_value = self.rsi.value * 100.0

        if is_flat and rsi_value < self.config.oversold:
            qty = self.instrument.make_qty(self.config.trade_size)
            self.submit_order(self.order_factory.market(instrument_id, OrderSide.BUY, qty))
        elif is_long and rsi_value > self.config.overbought:
            self.close_all_positions(instrument_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id)
