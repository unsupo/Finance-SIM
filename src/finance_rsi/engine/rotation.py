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

import dataclasses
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


def _merge_consecutive_same_ticker_legs(legs: list[RotationLeg]) -> list[RotationLeg]:
    """Collapse consecutive legs holding the same ticker into one longer
    leg. Selling and immediately rebuying the same position when a
    rebalance re-picks the current holding is pure churn: it realizes a
    taxable gain/loss and pays commission/spread for literally no change
    in what's actually held. Confirmed happening in practice, not just
    hypothetical -- SectorRotationAdapter's real picks had NVDA ranked #1
    three years running (2019-2021), and every one of those "leg
    boundaries" was previously trading out of and back into the exact same
    stock. Done here, not in each caller that builds a legs list, so every
    current and future RotationRunner user gets this for free rather than
    needing to remember to pre-merge."""
    merged: list[RotationLeg] = []
    for leg in legs:
        if merged and merged[-1].ticker == leg.ticker:
            merged[-1] = dataclasses.replace(merged[-1], stop=leg.stop)
        else:
            merged.append(leg)
    return merged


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

        legs = _merge_consecutive_same_ticker_legs(legs)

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
