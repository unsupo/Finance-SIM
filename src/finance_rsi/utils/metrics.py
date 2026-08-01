"""Backtest diagnostics computed from a :class:`BacktestRunResult`.

NautilusTrader's own report DataFrames represent money as ``"123.45 USDT"``
strings (Money reprs), not floats, so the first job here is parsing those
into plain numbers before any arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from finance_rsi.engine.config import TaxConfig
from finance_rsi.engine.runner import BacktestRunResult
from finance_rsi.utils.taxes import calculate_tax_liability


def _parse_money(value: str | float) -> float:
    """Parse a NautilusTrader Money repr (e.g. ``"123.45 USDT"``) to float."""
    if isinstance(value, (int, float)):
        return float(value)
    return float(str(value).split(" ")[0])


def _sum_commissions(commission_lists: pd.Series) -> float:
    total = 0.0
    for entry in commission_lists.dropna():
        for money_str in entry:
            total += _parse_money(money_str)
    return total


@dataclass(frozen=True)
class BacktestMetrics:
    """Net-of-fee-first diagnostics. See module docstring for definitions."""

    starting_balance: float
    ending_balance: float

    gross_return_pct: float
    """Return if transaction costs (commissions) were zero."""

    net_return_pct: float
    """Actual return after all fees, commissions, and spread cost."""

    cagr_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float

    win_rate_pct: float
    total_trades: int
    avg_profit_per_trade: float

    turnover_rate: float
    """Gross notional traded, as a multiple of starting capital."""

    total_commissions: float
    total_fee_drag_pct: float
    """total_commissions as a percentage of starting balance."""

    fee_drag_of_gross_pnl_pct: float
    """total_commissions as a percentage of |gross PnL|.

    >100% means fees alone would flip a profitable gross strategy into a
    net loser -- the signal the Judge Agent uses to flag over-churning.
    """

    tax_liability: float
    """Total capital gains tax liability across all tax years."""

    post_tax_return_pct: float
    """Return after subtracting tax liability from net PnL."""

    def is_overchurning(self) -> bool:
        """True when gross PnL was positive but net PnL was not.

        This is the hard-constraint check: strategies must be judged on
        net-of-fee returns, and this flags exactly the case where fee drag
        alone erased an otherwise-real edge.
        """
        gross_pnl = self.ending_balance - self.starting_balance + self.total_commissions
        net_pnl = self.ending_balance - self.starting_balance
        return gross_pnl > 0 and net_pnl <= 0


def compute_metrics(
    run: BacktestRunResult,
    *,
    periods_per_year: int = 365,
    taxes: TaxConfig | None = None,
) -> BacktestMetrics:
    """Compute the full diagnostics suite for a single backtest run.

    Parameters
    ----------
    run : BacktestRunResult
        Output of :meth:`BacktestRunner.run`.
    periods_per_year : int
        Trading periods per year used to annualize the Sharpe ratio, via a
        daily-resampled equity curve. Defaults to 365 (crypto trades
        continuously); use 252 for equities.
    taxes : TaxConfig | None
        Optional tax configuration for US capital gains tax calculation.
    """
    starting_balance = float(run.engine_config.venue.starting_balance)

    equity = run.equity_curve
    equity = equity[~equity.index.duplicated(keep="last")].sort_index()
    ending_balance = float(equity.iloc[-1]) if len(equity) else starting_balance

    positions = run.positions_report
    closed_positions = positions[positions["ts_closed"].notna()] if len(positions) else positions

    total_commissions = _sum_commissions(positions["commissions"]) if len(positions) else 0.0

    gross_pnl = (ending_balance - starting_balance) + total_commissions
    net_pnl = ending_balance - starting_balance
    gross_return_pct = 100.0 * gross_pnl / starting_balance
    net_return_pct = 100.0 * net_pnl / starting_balance

    cagr_pct = _cagr_pct(equity, starting_balance, ending_balance)
    sharpe = _sharpe_ratio(equity, periods_per_year=periods_per_year)
    max_dd_pct = _max_drawdown_pct(equity)

    realized = (
        closed_positions["realized_pnl"].map(_parse_money)
        if len(closed_positions)
        else pd.Series(dtype=float)
    )
    total_trades = len(realized)
    win_rate_pct = 100.0 * float((realized > 0).mean()) if total_trades else 0.0
    avg_profit_per_trade = float(realized.mean()) if total_trades else 0.0

    total_notional_traded = (
        (
            run.fills_report["filled_qty"].astype(float) * run.fills_report["avg_px"].astype(float)
        ).sum()
        if len(run.fills_report)
        else 0.0
    )
    turnover_rate = total_notional_traded / starting_balance if starting_balance else 0.0

    total_fee_drag_pct = 100.0 * total_commissions / starting_balance if starting_balance else 0.0
    fee_drag_of_gross_pnl_pct = (
        100.0 * total_commissions / abs(gross_pnl) if gross_pnl != 0 else float("inf")
    )

    if taxes is not None:
        tax_liability = calculate_tax_liability(positions, taxes)
        post_tax_return_pct = (
            100.0 * (ending_balance - starting_balance - tax_liability) / starting_balance
            if starting_balance
            else 0.0
        )
    else:
        tax_liability = 0.0
        post_tax_return_pct = net_return_pct

    return BacktestMetrics(
        starting_balance=starting_balance,
        ending_balance=ending_balance,
        gross_return_pct=gross_return_pct,
        net_return_pct=net_return_pct,
        cagr_pct=cagr_pct,
        sharpe_ratio=sharpe,
        max_drawdown_pct=max_dd_pct,
        win_rate_pct=win_rate_pct,
        total_trades=total_trades,
        avg_profit_per_trade=avg_profit_per_trade,
        turnover_rate=turnover_rate,
        total_commissions=total_commissions,
        total_fee_drag_pct=total_fee_drag_pct,
        fee_drag_of_gross_pnl_pct=fee_drag_of_gross_pnl_pct,
        tax_liability=tax_liability,
        post_tax_return_pct=post_tax_return_pct,
    )


def _daily_returns(equity: pd.Series, periods_per_year: int = 365) -> pd.Series:
    if len(equity) < 2:
        return pd.Series(dtype=float)
    if periods_per_year == 252:
        daily = equity.resample("B").last().ffill()
    else:
        daily = equity.resample("1D").last().ffill()
    return daily.pct_change().dropna()


def _sharpe_ratio(equity: pd.Series, *, periods_per_year: int) -> float:
    returns = _daily_returns(equity, periods_per_year=periods_per_year)
    if len(returns) < 2 or returns.std(ddof=1) == 0:
        return 0.0
    return float(np.sqrt(periods_per_year) * returns.mean() / returns.std(ddof=1))


def _max_drawdown_pct(equity: pd.Series) -> float:
    if len(equity) < 2:
        return 0.0
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    return float(-100.0 * drawdown.min())


def _cagr_pct(equity: pd.Series, starting_balance: float, ending_balance: float) -> float:
    if len(equity) < 2 or starting_balance <= 0:
        return 0.0
    elapsed_days = (equity.index[-1] - equity.index[0]).total_seconds() / 86400.0
    if elapsed_days <= 0:
        return 0.0
    years = elapsed_days / 365.0
    return float(100.0 * ((ending_balance / starting_balance) ** (1.0 / years) - 1.0))
