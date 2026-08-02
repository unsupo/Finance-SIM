"""Buy-and-hold baseline: buys once near the start, then never trades again.

Used to validate the engine/cost-model pipeline against a trivial,
analytically-checkable benchmark (e.g. comparing VTI vs. a single stock)
before trusting it with agent-generated strategies.
"""

from __future__ import annotations

from decimal import Decimal

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy, StrategyConfig


class BuyAndHoldConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    cash_fraction: Decimal = Decimal("0.95")
    """Fraction of starting cash to deploy, leaving headroom for fees *and*
    for price moving between signal and fill (latency means the fill can
    land a bar or more later than the bar the share count was sized off
    of). 0.98 was the original default and is usually fine, but a large
    overnight gap on volatile/older data can still overdraw the account
    and crash the whole backtest -- seen on 1996-08-01/02 SPY data, where
    a ~2% gap plus spread pushed the actual fill cost past a 2% buffer."""


class BuyAndHoldStrategy(Strategy):
    def __init__(self, config: BuyAndHoldConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._bought = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument {self.config.instrument_id} not found")
            self.stop()
            return
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if self._bought:
            return

        account = self.portfolio.account(self.instrument.id.venue)
        cash = account.balance_free(self.instrument.quote_currency)
        if cash is None or cash.as_double() <= 0:
            return

        budget = Decimal(str(cash.as_double())) * self.config.cash_fraction
        shares = int(budget / Decimal(str(bar.close)))
        if shares <= 0:
            return

        qty = self.instrument.make_qty(shares)
        self.submit_order(self.order_factory.market(self.config.instrument_id, OrderSide.BUY, qty))
        self._bought = True
