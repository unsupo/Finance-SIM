"""Baseline strategy runner: wires an EngineConfig + Strategy + OHLCV data
into a NautilusTrader BacktestEngine run and returns structured results.

This is the single choke point through which every strategy (hand-written
or agent-generated) is executed, so fee/slippage/latency modeling stays
consistent across the whole RSI loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.backtest.results import BacktestResult
from nautilus_trader.config import LoggingConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import AccountType, OmsType
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Money
from nautilus_trader.trading.strategy import Strategy

from finance_rsi.engine.config import EngineConfig
from finance_rsi.engine.equity_recorder import EquityCurveConfig, EquityCurveRecorder
from finance_rsi.engine.fees import build_fee_model, build_fill_model, build_latency_model


@dataclass(frozen=True)
class BacktestRunResult:
    """Structured output of a single backtest run.

    Report DataFrames follow NautilusTrader's own report schema so
    downstream metrics code isn't coupled to engine internals beyond this
    one dataclass. ``equity_curve`` is the authoritative per-bar
    mark-to-market series for metrics (see equity_recorder.py for why
    ``account_report["total"]`` alone isn't reliable for CASH accounts).
    """

    engine_config: EngineConfig
    instrument: Instrument
    result: BacktestResult
    fills_report: pd.DataFrame
    positions_report: pd.DataFrame
    account_report: pd.DataFrame
    equity_curve: pd.Series


class BacktestRunner:
    """Runs a single strategy against OHLCV bars under a given EngineConfig."""

    def __init__(self, engine_config: EngineConfig) -> None:
        self.engine_config = engine_config

    def run(
        self,
        *,
        instrument: Instrument,
        bar_type: BarType,
        bars: list[Bar],
        strategy: Strategy,
    ) -> BacktestRunResult:
        cfg = self.engine_config
        venue = instrument.id.venue

        # bypass_logging=True is load-bearing, not cosmetic: NautilusTrader's
        # Rust-side logger is a process-global singleton that panics
        # (`Fatal Python error: Aborted`) if a second BacktestEngine tries to
        # initialize it. The RSI loop runs many backtests per process (e.g.
        # every iteration, every fee-sweep variant), so every engine must
        # bypass logger init to coexist. Use the returned DataFrames/result
        # object for diagnostics instead of engine log output.
        engine = BacktestEngine(
            config=BacktestEngineConfig(
                logging=LoggingConfig(log_level=cfg.log_level, bypass_logging=True)
            )
        )

        currency = instrument.quote_currency
        is_margin = cfg.venue.account_type == "MARGIN"
        engine.add_venue(
            venue=venue,
            oms_type=OmsType.NETTING,
            account_type=AccountType.MARGIN if is_margin else AccountType.CASH,
            starting_balances=[Money(cfg.venue.starting_balance, currency)],
            default_leverage=cfg.venue.max_leverage if is_margin else None,
            fee_model=build_fee_model(cfg.fees),
            fill_model=build_fill_model(cfg.slippage),
            latency_model=build_latency_model(cfg.slippage),
        )
        engine.add_instrument(instrument)
        engine.add_data(bars)
        engine.add_strategy(strategy)

        recorder = EquityCurveRecorder(
            config=EquityCurveConfig(
                instrument_id=instrument.id,
                bar_type=bar_type,
                venue=venue,
                currency=currency,
                daily_borrow_rate=cfg.venue.daily_borrow_rate_bps,
            )
        )
        engine.add_actor(recorder)

        try:
            engine.run()
            result = engine.get_result()
            fills_report = engine.trader.generate_order_fills_report()
            positions_report = engine.trader.generate_positions_report()
            account_report = engine.trader.generate_account_report(venue)
            equity_curve = pd.Series(
                data=[value for _, value in recorder.records],
                index=pd.to_datetime([ts for ts, _ in recorder.records], unit="ns", utc=True),
                name="equity",
            )
        finally:
            engine.reset()
            engine.dispose()

        return BacktestRunResult(
            engine_config=cfg,
            instrument=instrument,
            result=result,
            fills_report=fills_report,
            positions_report=positions_report,
            account_report=account_report,
            equity_curve=equity_curve,
        )
