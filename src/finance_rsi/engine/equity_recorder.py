"""Per-bar mark-to-market equity curve, independent of account type.

NautilusTrader only emits an ``AccountState`` event (what
``generate_account_report`` is built from) when the cash balance actually
changes -- i.e. on a fill. For a CASH account that only trades once (buy
and hold) this means the account report goes flat for the rest of the
backtest even though the position's market value keeps moving with price.
MARGIN accounts happen to mark-to-market every bar (needed for margin
maintenance), which is why this gap doesn't show up there -- but relying on
that as an implicit assumption would silently misprice any CASH-account
strategy with an open position at the end.

This actor samples cash + position market value (``Portfolio.net_exposure``)
every bar directly from the portfolio. Note this is *not* the same as cash +
``unrealized_pnl``: unrealized_pnl is only the gain/loss since entry, so for
a CASH account -- where buying a position debits cash by the full notional
-- adding back just the PnL delta leaves equity understated by roughly the
entire cost basis. net_exposure is the position's current market value,
which is what actually needs to be added back to cash.
"""

from __future__ import annotations

from nautilus_trader.common.actor import Actor
from nautilus_trader.common.config import ActorConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId, Venue
from nautilus_trader.model.objects import Currency


class EquityCurveConfig(ActorConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    venue: Venue
    currency: Currency


class EquityCurveRecorder(Actor):
    def __init__(self, config: EquityCurveConfig) -> None:
        super().__init__(config)
        self.records: list[tuple[int, float]] = []

    def on_start(self) -> None:
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        account = self.portfolio.account(self.config.venue)
        if account is None:
            return

        cash_total = account.balance_total(self.config.currency)
        cash_value = cash_total.as_double() if cash_total is not None else 0.0

        exposure = self.portfolio.net_exposure(self.config.instrument_id, price=bar.close)
        exposure_value = exposure.as_double() if exposure is not None else 0.0

        self.records.append((bar.ts_event, cash_value + exposure_value))
