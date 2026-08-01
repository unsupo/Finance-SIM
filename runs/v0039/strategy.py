"""Naive "buy low, sell high" strategy: the textbook retail-investor mental
model, implemented literally via RSI thresholds -- plus three optional,
independently-toggleable refinements aimed at its main failure mode
(selling into a security's own long-run uptrend).

Buys when RSI signals oversold ("it's low"), sells when RSI signals
overbought ("it's high"). Long-only, no shorting. Refinements:

- ``trend_filter_period``: only buy dips while price is above its own
  long-run moving average -- i.e. buy dips *within* an uptrend, don't
  catch falling knives in a downtrend.
- ``trim_fraction``: sell only this fraction of the position on an
  overbought signal (< 1.0) instead of exiting entirely, so a genuine
  rally isn't fully capped.
- ``require_long_term_hold``: on an overbought signal, wait until the
  position has been held > 365 days before selling (if RSI drops back
  below the threshold first, nothing is sold) -- trades a possibly-worse
  exit price for long-term capital gains tax treatment.
"""

from __future__ import annotations

from decimal import Decimal

from nautilus_trader.indicators import RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy, StrategyConfig

_NANOS_PER_DAY = 1_000_000_000 * 86400
_LONG_TERM_THRESHOLD_DAYS = 365


class NaiveBuyLowSellHighConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trade_size: Decimal
    rsi_period: int = 14
    oversold: float = 30.0
    """Buy when RSI drops below this ("low")."""

    overbought: float = 70.0
    """Sell (subject to trim_fraction/require_long_term_hold) when RSI rises above this ("high")."""

    trend_filter_period: int | None = None
    """If set, only buy while close > SMA(this period)."""

    trim_fraction: Decimal = Decimal("1.0")
    """Fraction of the position sold on an overbought signal. 1.0 = full exit."""

    require_long_term_hold: bool = False
    """If True, delay the overbought exit until the position clears 365 days."""


class NaiveBuyLowSellHighStrategy(Strategy):
    def __init__(self, config: NaiveBuyLowSellHighConfig) -> None:
        super().__init__(config)
        self.rsi = RelativeStrengthIndex(config.rsi_period)
        self.trend_sma = (
            SimpleMovingAverage(config.trend_filter_period) if config.trend_filter_period else None
        )
        self.instrument = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument {self.config.instrument_id} not found")
            self.stop()
            return
        self.register_indicator_for_bars(self.config.bar_type, self.rsi)
        if self.trend_sma is not None:
            self.register_indicator_for_bars(self.config.bar_type, self.trend_sma)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if not self.rsi.initialized:
            return
        if self.trend_sma is not None and not self.trend_sma.initialized:
            return

        instrument_id = self.config.instrument_id
        is_flat = self.portfolio.is_flat(instrument_id)
        is_long = self.portfolio.is_net_long(instrument_id)

        # NautilusTrader's RelativeStrengthIndex.value is scaled 0.0-1.0,
        # not the conventional 0-100 -- rescale so oversold/overbought stay
        # in familiar RSI terms (30/70).
        rsi_value = self.rsi.value * 100.0

        if is_flat and rsi_value < self.config.oversold:
            if self.trend_sma is not None and float(bar.close) <= self.trend_sma.value:
                return  # dip is in a downtrend, not a pullback within an uptrend -- skip
            qty = self.instrument.make_qty(self.config.trade_size)
            self.submit_order(self.order_factory.market(instrument_id, OrderSide.BUY, qty))
            return

        if is_long and rsi_value > self.config.overbought:
            positions = self.cache.positions_open(instrument_id=instrument_id)
            if not positions:
                return
            position = positions[0]

            if self.config.require_long_term_hold:
                holding_days = (bar.ts_event - position.ts_opened) / _NANOS_PER_DAY
                if holding_days <= _LONG_TERM_THRESHOLD_DAYS:
                    return  # wait for long-term status; re-checked every bar

            if self.config.trim_fraction >= Decimal("1.0"):
                self.close_all_positions(instrument_id)
            else:
                raw_trim_qty = Decimal(str(position.quantity)) * self.config.trim_fraction
                # Round toward the instrument's size increment (e.g. whole
                # shares); a fractional trim that rounds to zero would
                # otherwise raise inside make_qty rather than silently no-op.
                increment = Decimal(str(self.instrument.size_increment))
                rounded_trim_qty = (raw_trim_qty // increment) * increment
                if rounded_trim_qty > 0:
                    trim_qty = self.instrument.make_qty(rounded_trim_qty)
                    self.submit_order(
                        self.order_factory.market(
                            instrument_id, OrderSide.SELL, trim_qty, reduce_only=True
                        )
                    )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id)
