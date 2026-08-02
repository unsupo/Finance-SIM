"""Runs a strategy that rotates its entire capital pool sequentially across
a series of instruments -- e.g. "hold whichever stock currently ranks #1
on some signal, rotate to the new #1 when it changes."

``BacktestRunner`` runs one strategy against one instrument for a whole
backtest, which is the right primitive for most strategies (including
independent multi-asset sleeves, e.g. the GTAA strategies elsewhere in this
project -- see the framework memory for why those don't need this).
Sequential rotation is different: it's *one* capital pool moving through
*different* instruments over time, which NautilusTrader has no native
single-simulation primitive for (each instrument needs its own venue/engine
setup). ``RotationRunner`` is the reusable, tested version of what would
otherwise be hand-chained analysis-script glue every time -- callers
specify *what* to hold and *when*, not how fills, position-ID collisions,
tax netting, or equity-curve stitching work.

The output is a normal ``BacktestRunResult``, so ``compute_metrics(...,
taxes=...)`` and everything downstream (VersionStore, chart comparisons)
work completely unchanged -- a rotation is invisible past this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

import pandas as pd

from finance_rsi.engine.buy_and_hold_strategy import BuyAndHoldConfig, BuyAndHoldStrategy
from finance_rsi.engine.config import EngineConfig
from finance_rsi.engine.data import bar_type_1day, make_equity_instrument, ohlcv_to_bars
from finance_rsi.engine.runner import BacktestRunner, BacktestRunResult

_EXIT_FILL_BUFFER_DAYS = 10
"""Extra calendar days of data fed past each leg's intended end date, so
the exit order (submitted once price data reaches that date) has at least
one more bar to actually fill on. Without this, the exit is submitted but
the backtest ends before it can be processed -- confirmed by tracing a run
where the SELL order was INITIALIZED but the engine tore down before it
reached the matching engine, leaving the position open with $0 realized
gain despite `close_on_stop`-style intent. See BuyAndHoldConfig.exit_date."""


@dataclass(frozen=True)
class RotationLeg:
    ticker: str
    start: pd.Timestamp
    stop: pd.Timestamp
    """Intended end of this holding period (start of the next leg, or the
    overall backtest end for the last leg)."""


class RotationRunner:
    """Chains BuyAndHoldStrategy runs across a sequence of instruments,
    carrying capital from one leg's exit into the next leg's entry, and
    returns one combined BacktestRunResult.
    """

    def __init__(self, engine_config: EngineConfig) -> None:
        self.engine_config = engine_config

    def run(
        self,
        legs: list[RotationLeg],
        ohlcv_by_ticker: dict[str, pd.DataFrame],
        *,
        starting_balance: Decimal,
    ) -> BacktestRunResult:
        if not legs:
            raise ValueError("RotationRunner.run() needs at least one leg")

        capital = starting_balance
        equity_segments: list[pd.Series] = []
        position_frames: list[pd.DataFrame] = []
        fill_frames: list[pd.DataFrame] = []
        first_leg_result: BacktestRunResult | None = None

        for i, leg in enumerate(legs):
            df = ohlcv_by_ticker[leg.ticker]
            is_last_leg = i == len(legs) - 1
            data_end = leg.stop if is_last_leg else leg.stop + pd.Timedelta(days=_EXIT_FILL_BUFFER_DAYS)
            window = df[(df["timestamp"] >= leg.start) & (df["timestamp"] <= data_end)].reset_index(drop=True)
            if len(window) < 2:
                raise ValueError(f"Not enough bars for {leg.ticker} {leg.start.date()}-{leg.stop.date()}")

            instrument = make_equity_instrument(leg.ticker, "SIM")
            bar_type = bar_type_1day(instrument.id)
            bars = ohlcv_to_bars(
                window, bar_type,
                price_precision=instrument.price_precision,
                size_precision=instrument.size_precision,
            )
            leg_config = self.engine_config.model_copy(
                update={"venue": self.engine_config.venue.model_copy(update={"starting_balance": capital})}
            )
            strategy = BuyAndHoldStrategy(
                config=BuyAndHoldConfig(
                    instrument_id=instrument.id,
                    bar_type=bar_type,
                    exit_date=None if is_last_leg else str(leg.stop.date()),
                )
            )
            result = BacktestRunner(leg_config).run(
                instrument=instrument, bar_type=bar_type, bars=bars, strategy=strategy
            )
            if first_leg_result is None:
                first_leg_result = result

            equity = result.equity_curve[result.equity_curve.index <= leg.stop]
            equity_segments.append(equity)
            capital = Decimal(str(float(equity.iloc[-1])))

            # Position/order IDs restart from "-000" in every fresh
            # BacktestEngine, so the same ticker appearing in two different
            # legs collides on the exact same label after a naive concat --
            # this is what broke calculate_tax_liability's row lookups the
            # first time this was hand-rolled in an analysis script. Prefix
            # with the leg index to guarantee uniqueness.
            positions = result.positions_report.copy()
            positions.index = [f"leg{i}-{idx}" for idx in positions.index]
            position_frames.append(positions)

            fills = result.fills_report.copy()
            fills.index = [f"leg{i}-{idx}" for idx in fills.index]
            fill_frames.append(fills)

        combined_equity = pd.concat(equity_segments).sort_index()
        combined_equity = combined_equity[~combined_equity.index.duplicated(keep="last")]

        combined_cfg = self.engine_config.model_copy(
            update={"venue": self.engine_config.venue.model_copy(update={"starting_balance": starting_balance})}
        )

        return BacktestRunResult(
            engine_config=combined_cfg,
            instrument=first_leg_result.instrument,
            result=first_leg_result.result,
            fills_report=pd.concat(fill_frames),
            positions_report=pd.concat(position_frames),
            account_report=first_leg_result.account_report,
            equity_curve=combined_equity,
        )


"""Buy-and-hold baseline: buys once near the start, then never trades again
(unless ``exit_date`` is set -- see below).

Used to validate the engine/cost-model pipeline against a trivial,
analytically-checkable benchmark (e.g. comparing VTI vs. a single stock)
before trusting it with agent-generated strategies.
"""

from __future__ import annotations

from decimal import Decimal

import pandas as pd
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

    exit_date: str | None = None
    """If set (YYYY-MM-DD), sell the whole position on the first bar at or
    after this date, as a normal mid-simulation on_bar action -- paying
    exit commission/spread and realizing the gain/loss for tax purposes.

    Deliberately NOT implemented via the on_stop lifecycle hook: on_stop
    fires as part of final engine shutdown, and an order submitted there
    never gets a chance to actually fill no matter how much data follows
    it -- confirmed by tracing a real run where the exit order was
    initialized but the engine tore down before it could reach the
    matching engine. Feed bars a bit past exit_date so the fill has a bar
    to land on."""


class BuyAndHoldStrategy(Strategy):
    def __init__(self, config: BuyAndHoldConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._bought = False
        self._sold = False
        self._exit_ts = pd.Timestamp(config.exit_date, tz="UTC") if config.exit_date else None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument {self.config.instrument_id} not found")
            self.stop()
            return
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if self._bought and not self._sold and self._exit_ts is not None:
            if pd.Timestamp(bar.ts_event, unit="ns", tz="UTC") >= self._exit_ts:
                if self.portfolio.is_net_long(self.config.instrument_id):
                    self.close_all_positions(self.config.instrument_id)
                self._sold = True
            return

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
