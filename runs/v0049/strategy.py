"""Momentum / trend-following timing strategy: hold the asset only while
its price is above its own N-period moving average, otherwise sit in cash.

Unlike the naive RSI mean-reversion strategy (engine/naive_buy_low_sell_high_strategy.py),
this is a specific, published, widely-studied strategy -- Meb Faber's
10-month simple moving average timing rule ("A Quantitative Approach to
Tactical Asset Allocation", 2007), also the timing component of the "Ivy
Portfolio".

Faber's rule is decided once a month on monthly closes. Running it on
*actual* monthly bars was tried first and rejected: NautilusTrader's
bar-execution fill lag (designed for daily/minute bars, where a fill
landing "next bar" is a trivial delay) becomes a full month's delay at
monthly bar granularity, so the strategy could submit a second order
before the first one's fill was even reflected in portfolio state,
overspending cash. Instead this runs on daily bars (realistic fills) and
only evaluates the trend signal on the first trading day it sees in each
new calendar month, with the SMA computed over ``sma_period`` trading days
(default 210 ~= 10 months x 21 sessions) -- same decision cadence as the
published rule, without the execution-lag bug.

No leverage, no shorting: fully invested while the trend signal is
positive, fully in (uninvested, non-interest-bearing) cash otherwise. Real
implementations of this rule usually credit T-bill yield on the cash sleeve
-- this simulation does not, which understates the strategy's real-world
return relative to buy-and-hold.
"""

from __future__ import annotations

from decimal import Decimal

import pandas as pd
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy, StrategyConfig


class MomentumTimingConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_period: int = 210
    """~10 months of trading days (21/month) on daily bars -- Faber's
    published parameter is 10 months of monthly closes; see module
    docstring for why this runs on daily bars at monthly decision cadence
    instead."""

    cash_fraction: Decimal = Decimal("0.95")
    """Fraction of available cash deployed on each re-entry. See
    BuyAndHoldConfig.cash_fraction docstring -- same latency/price-gap
    overdraw risk applies here on every re-entry, not just the first."""


class MomentumTimingStrategy(Strategy):
    def __init__(self, config: MomentumTimingConfig) -> None:
        super().__init__(config)
        self.sma = SimpleMovingAverage(config.sma_period)
        self.instrument = None
        self._last_month: tuple[int, int] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument {self.config.instrument_id} not found")
            self.stop()
            return
        self.register_indicator_for_bars(self.config.bar_type, self.sma)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if not self.sma.initialized:
            return

        current_month = (
            pd.Timestamp(bar.ts_event, unit="ns").year,
            pd.Timestamp(bar.ts_event, unit="ns").month,
        )
        is_new_month = current_month != self._last_month
        self._last_month = current_month
        if not is_new_month:
            return  # only rebalance on the first trading day seen in a new month

        instrument_id = self.config.instrument_id
        if self.cache.orders_open(instrument_id=instrument_id) or self.cache.orders_inflight(
            instrument_id=instrument_id
        ):
            # A submitted order hasn't filled yet -- is_flat/is_net_long
            # below don't reflect it until the fill event processes, so
            # evaluating the signal again here could submit a second order
            # against stale portfolio state (double-buys, overspending
            # cash). orders_open alone isn't enough: a just-submitted order
            # is "inflight" (SUBMITTED) before it reaches the "open"
            # (ACCEPTED/WORKING) state, and that gap is exactly the window
            # this raced through. This matters more here than on the
            # RSI/buy-and-hold strategies because SMA(210) warming up can
            # coincide with a calendar month boundary just one trading day
            # later.
            return

        is_flat = self.portfolio.is_flat(instrument_id)
        is_long = self.portfolio.is_net_long(instrument_id)
        price_above_trend = float(bar.close) > self.sma.value

        if is_flat and price_above_trend:
            account = self.portfolio.account(instrument_id.venue)
            cash = account.balance_free(self.instrument.quote_currency)
            if cash is None or cash.as_double() <= 0:
                return
            budget = Decimal(str(cash.as_double())) * self.config.cash_fraction
            shares = int(budget / Decimal(str(bar.close)))
            if shares <= 0:
                return
            qty = self.instrument.make_qty(shares)
            self.submit_order(self.order_factory.market(instrument_id, OrderSide.BUY, qty))
        elif is_long and not price_above_trend:
            self.close_all_positions(instrument_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id)
