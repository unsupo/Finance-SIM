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
from finance_rsi.utils.statistics import two_tailed_normal_p_value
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

    total_borrow_fees: float = 0.0
    """Total borrow fees paid on short/margin positions."""

    sortino_ratio: float = 0.0
    """Like Sharpe, but the denominator is downside deviation only (returns
    below the risk-free rate) -- upside volatility isn't a risk investors
    care about, so a strategy with lumpy-but-rare gains and steady losses
    can have a materially worse Sortino than Sharpe would suggest."""

    max_drawdown_duration_days: float = 0.0
    """Longest stretch of calendar days the equity curve spent below a
    prior peak -- covers both "how long would I be underwater" and "how
    long to a new high" in one well-defined number, rather than two
    metrics that mean nearly the same thing in a single backtest (a
    partial recovery followed by a new low resets "recovery time" in a way
    that's ambiguous to define cleanly; time-underwater isn't)."""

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

    positions = run.positions_report
    total_borrow_fees = 0.0
    borrow_rate = float(run.engine_config.venue.daily_borrow_rate_bps) / 10000.0

    # Calculate borrow fee total for reporting (but don't deduct from equity curve since it was already deducted dynamically)
    if borrow_rate > 0 and len(positions) > 0 and len(equity) > 0:
        for row in positions.itertuples():
            is_short = getattr(row, "side", "") == "SHORT" or getattr(row, "entry", "") == "SELL"
            if is_short:
                opened = pd.to_datetime(row.ts_opened)
                closed = pd.to_datetime(row.ts_closed) if pd.notna(row.ts_closed) else pd.Timestamp(equity.index[-1])
                duration_days = (closed - opened).total_seconds() / 86400.0
                if duration_days > 0:
                    qty = float(row.quantity)
                    px = float(row.avg_px_open)
                    position_value = qty * px
                    total_borrow_fees += position_value * borrow_rate * duration_days

    ending_balance = float(equity.iloc[-1]) if len(equity) else starting_balance

    closed_positions = positions[positions["ts_closed"].notna()] if len(positions) else positions

    total_commissions = _sum_commissions(positions["commissions"]) if len(positions) else 0.0

    gross_pnl = (ending_balance - starting_balance) + total_commissions + total_borrow_fees
    net_pnl = ending_balance - starting_balance
    gross_return_pct = 100.0 * gross_pnl / starting_balance
    net_return_pct = 100.0 * net_pnl / starting_balance

    cagr_pct = _cagr_pct(equity, starting_balance, ending_balance)
    rf_rate = float(run.engine_config.venue.risk_free_rate)
    sharpe = _sharpe_ratio(equity, periods_per_year=periods_per_year, risk_free_rate=rf_rate)
    sortino = _sortino_ratio(equity, periods_per_year=periods_per_year, risk_free_rate=rf_rate)
    max_dd_pct = _max_drawdown_pct(equity)
    max_dd_duration_days = _max_drawdown_duration_days(equity)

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

    total_fee_drag_pct = 100.0 * (total_commissions + total_borrow_fees) / starting_balance if starting_balance else 0.0
    fee_drag_of_gross_pnl_pct = (
        100.0 * (total_commissions + total_borrow_fees) / abs(gross_pnl) if gross_pnl != 0 else float("inf")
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
        total_borrow_fees=total_borrow_fees,
        sortino_ratio=sortino,
        max_drawdown_duration_days=max_dd_duration_days,
    )


def _daily_returns(equity: pd.Series, periods_per_year: int = 365) -> pd.Series:
    if len(equity) < 2:
        return pd.Series(dtype=float)
    if periods_per_year == 252:
        daily = equity.resample("B").last().ffill()
    else:
        daily = equity.resample("1D").last().ffill()
    return daily.pct_change().dropna()


def _sharpe_ratio(equity: pd.Series, *, periods_per_year: int, risk_free_rate: float = 0.0) -> float:
    returns = _daily_returns(equity, periods_per_year=periods_per_year)
    if len(returns) < 2:
        return 0.0
    daily_rf = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    excess_returns = returns - daily_rf
    std = returns.std(ddof=1)
    if std == 0:
        return 0.0
    return float(np.sqrt(periods_per_year) * excess_returns.mean() / std)


def _sortino_ratio(equity: pd.Series, *, periods_per_year: int, risk_free_rate: float = 0.0) -> float:
    """Like Sharpe, but the denominator is downside deviation only -- upside
    volatility isn't a risk, so a strategy with a few large gains and many
    small losses can look far worse here than its Sharpe suggests."""
    returns = _daily_returns(equity, periods_per_year=periods_per_year)
    if len(returns) < 2:
        return 0.0
    daily_rf = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    excess_returns = returns - daily_rf
    downside = excess_returns[excess_returns < 0]
    if len(downside) < 2:
        return 0.0
    downside_std = downside.std(ddof=1)
    if downside_std == 0:
        return 0.0
    return float(np.sqrt(periods_per_year) * excess_returns.mean() / downside_std)


def _max_drawdown_pct(equity: pd.Series) -> float:
    if len(equity) < 2:
        return 0.0
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    return float(-100.0 * drawdown.min())


def _max_drawdown_duration_days(equity: pd.Series) -> float:
    """Longest consecutive stretch (calendar days) the curve spent below a
    prior peak -- 0.0 if it never dropped below its running max."""
    if len(equity) < 2:
        return 0.0
    running_max = equity.cummax()
    underwater = equity < running_max

    max_days = 0.0
    stretch_start = None
    for ts, is_under in underwater.items():
        if is_under and stretch_start is None:
            stretch_start = ts
        elif not is_under and stretch_start is not None:
            max_days = max(max_days, (ts - stretch_start).total_seconds() / 86400.0)
            stretch_start = None
    if stretch_start is not None:  # still underwater at the end of the series
        max_days = max(max_days, (equity.index[-1] - stretch_start).total_seconds() / 86400.0)
    return float(max_days)


def _cagr_pct(equity: pd.Series, starting_balance: float, ending_balance: float) -> float:
    if len(equity) < 2 or starting_balance <= 0:
        return 0.0
    elapsed_days = (equity.index[-1] - equity.index[0]).total_seconds() / 86400.0
    if elapsed_days <= 0:
        return 0.0
    years = elapsed_days / 365.0
    return float(100.0 * ((ending_balance / starting_balance) ** (1.0 / years) - 1.0))


@dataclass(frozen=True)
class BenchmarkRelativeMetrics:
    """A strategy's performance *relative to a designated benchmark* over
    the same window -- distinct from BacktestMetrics, which describes a
    run in isolation. Requires two equity curves (only their day-to-day
    returns are compared, not absolute starting balances), which is why
    this isn't just another BacktestMetrics field: computing it needs a
    second run's result, not just this one's."""

    beta: float
    """Sensitivity to the benchmark's daily moves: 1.0 tracks it exactly,
    >1.0 amplifies it, <1.0 (including negative) dampens/inverts it."""

    alpha_pct: float
    """Annualized return earned *beyond* what beta-exposure to the
    benchmark alone would predict, in percentage points. Positive alpha is
    the actual definition of "skill" (or luck) beyond just being levered
    to the same market the benchmark is."""

    tracking_error_pct: float
    """Annualized standard deviation of (strategy return - benchmark
    return) -- how far the strategy wanders from the benchmark day to day,
    independent of whether that wandering was profitable."""

    alpha_t_stat: float
    """The standard OLS-intercept t-statistic for alpha: alpha_daily /
    SE(alpha_daily). This is the actual, standard way finance research
    distinguishes "real" alpha from a point estimate that's well within
    noise -- a large alpha_pct with a small |t| is not evidence of skill,
    it's a wide-error-bar guess. Rule of thumb: |t| > ~2 is the classic
    "statistically significant at ~95%" bar (see alpha_p_value)."""

    alpha_p_value: float
    """Two-tailed p-value for alpha_t_stat under the null hypothesis that
    true alpha is zero (i.e. "this strategy's excess return over its
    beta-implied benchmark exposure is indistinguishable from a coin
    flip"). Computed via a normal approximation to the t-distribution --
    exact enough once there are more than ~30 return observations, which
    every window in this project's testbed has (200+ daily bars), and
    avoids adding scipy as a dependency for one calculation."""


def compute_benchmark_relative_metrics(
    equity: pd.Series, benchmark_equity: pd.Series, *, periods_per_year: int = 252
) -> BenchmarkRelativeMetrics:
    """Beta/alpha/tracking-error of ``equity`` against ``benchmark_equity``,
    plus alpha's significance (t-stat/p-value) -- see BenchmarkRelativeMetrics
    field docstrings for why the significance test matters as much as the
    point estimate. Both curves are resampled to daily returns and aligned
    by date independently, so mismatched date ranges (e.g. a strategy that
    starts trading a few days after the benchmark's first bar) don't crash
    -- only the overlapping period contributes."""
    r = _daily_returns(equity, periods_per_year=periods_per_year)
    rb = _daily_returns(benchmark_equity, periods_per_year=periods_per_year)
    aligned = pd.concat([r.rename("r"), rb.rename("rb")], axis=1).dropna()
    if len(aligned) < 3:
        return BenchmarkRelativeMetrics(
            beta=0.0, alpha_pct=0.0, tracking_error_pct=0.0, alpha_t_stat=0.0, alpha_p_value=1.0
        )

    benchmark_variance = aligned["rb"].var(ddof=1)
    beta = float(aligned["r"].cov(aligned["rb"]) / benchmark_variance) if benchmark_variance > 0 else 0.0
    alpha_daily = aligned["r"].mean() - beta * aligned["rb"].mean()
    alpha_pct = float(alpha_daily * periods_per_year * 100.0)
    tracking_error_pct = float((aligned["r"] - aligned["rb"]).std(ddof=1) * np.sqrt(periods_per_year) * 100.0)

    n = len(aligned)
    dof = n - 2
    rb_mean = aligned["rb"].mean()
    rb_sum_sq = float(((aligned["rb"] - rb_mean) ** 2).sum())
    if dof > 0 and rb_sum_sq > 0:
        residuals = aligned["r"] - (alpha_daily + beta * aligned["rb"])
        residual_variance = float((residuals**2).sum() / dof)
        se_alpha_daily = np.sqrt(residual_variance * (1.0 / n + (rb_mean**2) / rb_sum_sq))
        alpha_t_stat = float(alpha_daily / se_alpha_daily) if se_alpha_daily > 0 else 0.0
        alpha_p_value = two_tailed_normal_p_value(alpha_t_stat)
    else:
        alpha_t_stat = 0.0
        alpha_p_value = 1.0

    return BenchmarkRelativeMetrics(
        beta=beta,
        alpha_pct=alpha_pct,
        tracking_error_pct=tracking_error_pct,
        alpha_t_stat=alpha_t_stat,
        alpha_p_value=alpha_p_value,
    )
