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

from decimal import Decimal
from nautilus_trader.common.actor import Actor
from nautilus_trader.common.config import ActorConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId, Venue
from nautilus_trader.model.objects import Currency, Money, AccountBalance


class EquityCurveConfig(ActorConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    venue: Venue
    currency: Currency
    daily_borrow_rate: Decimal = Decimal("0.0")


class EquityCurveRecorder(Actor):
    def __init__(self, config: EquityCurveConfig) -> None:
        super().__init__(config)
        self.records: list[tuple[int, float]] = []
        self._last_ts: int | None = None

    def on_start(self) -> None:
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        # Deduct borrow fees dynamically from the account cash balance if daily_borrow_rate > 0
        if self.config.daily_borrow_rate > Decimal("0.0") and self._last_ts is not None:
            elapsed_days = (bar.ts_event - self._last_ts) / (1_000_000_000 * 86400.0)
            if elapsed_days > 0:
                open_positions = self.cache.positions_open()
                total_fee = Decimal("0")
                for pos in open_positions:
                    if pos.is_short:
                        qty = Decimal(str(pos.quantity))
                        px = Decimal(str(pos.avg_px_open))
                        position_value = qty * px
                        fee_rate = self.config.daily_borrow_rate / Decimal("10000")
                        total_fee += position_value * fee_rate * Decimal(str(elapsed_days))

                if total_fee > Decimal("0"):
                    acct = self.portfolio.account(self.config.venue)
                    currency = self.config.currency
                    fee_money = Money(total_fee, currency)
                    new_total = acct.balance_total(currency) - fee_money
                    new_free = acct.balance_free(currency) - fee_money
                    new_locked = acct.balance_locked(currency)
                    ab = AccountBalance(new_total, new_locked, new_free)
                    acct.update_balances([ab])

        self._last_ts = bar.ts_event

        equity_dict = self.portfolio.equity(venue=self.config.venue)
        eq_money = equity_dict.get(self.config.currency)
        equity_value = eq_money.as_double() if eq_money is not None else 0.0

        self.records.append((bar.ts_event, equity_value))

