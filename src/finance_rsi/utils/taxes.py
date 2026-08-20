"""US-style federal capital gains tax calculations."""

from __future__ import annotations

from decimal import Decimal
import pandas as pd
import numpy as np

from finance_rsi.engine.config import TaxConfig


def _parse_money(value: str | float | int) -> float:
    """Parse a NautilusTrader Money repr (e.g. ``"123.45 USDT"``) to float."""
    if isinstance(value, (int, float)):
        return float(value)
    return float(str(value).split(" ")[0])


def calculate_tax_liability(
    positions: pd.DataFrame,
    config: TaxConfig,
) -> float:
    """Calculate total tax liability for a backtest run.

    Includes proportional wash-sale loss disallowance if enabled.

    Parameters
    ----------
    positions : pd.DataFrame
        The closed positions report (positions_report).
    config : TaxConfig
        The tax configuration parameters.

    Returns
    -------
    float
        The total tax liability over all years.
    """
    if len(positions) == 0:
        return 0.0

    if config.account_type != "TAXABLE":
        # No tax event on buys/sells inside either wrapper -- see
        # TaxConfig.account_type docstring for what this does and doesn't
        # capture (e.g. TRADITIONAL_IRA's eventual withdrawal tax is out
        # of scope).
        return 0.0

    df = positions.copy()
    df["ts_opened"] = pd.to_datetime(df["ts_opened"])
    df["ts_closed"] = pd.to_datetime(df["ts_closed"])
    df["pnl"] = df["realized_pnl"].apply(_parse_money)
    df["basis_adjustment"] = 0.0
    if "quantity" in df.columns:
        df["quantity_parsed"] = df["quantity"].astype(float)
    else:
        df["quantity_parsed"] = 1.0

    # We only compute tax on positions that are closed.
    closed = df[df["ts_closed"].notna()].sort_values("ts_closed").copy()
    if len(closed) == 0:
        return 0.0

    # 1. Wash Sale Loss Disallowance and Basis Adjustment
    closed["pnl_taxable"] = closed["pnl"]
    if config.wash_sale_enabled:
        window = pd.Timedelta(days=config.wash_sale_window_days)
        available_shares = df["quantity_parsed"].copy()

        for i in range(len(closed)):
            orig_idx_i = closed.index[i]
            pnl_i = closed.loc[orig_idx_i, "pnl"] - df.loc[orig_idx_i, "basis_adjustment"]

            if pnl_i >= 0:
                closed.loc[orig_idx_i, "pnl_taxable"] = pnl_i
                continue

            inst_id = closed.loc[orig_idx_i, "instrument_id"]
            ts_closed_i = closed.loc[orig_idx_i, "ts_closed"]
            qty_i = float(closed.loc[orig_idx_i, "quantity_parsed"])
            if qty_i <= 0:
                closed.loc[orig_idx_i, "pnl_taxable"] = pnl_i
                continue

            # Find matching replacement positions in window
            remaining_loss_qty = qty_i
            disallowed_loss_pnl = 0.0

            for idx in df.index:
                if idx == orig_idx_i:
                    continue
                if df.loc[idx, "instrument_id"] != inst_id:
                    continue

                opened_utc = df.loc[idx, "ts_opened"].tz_convert("UTC") if df.loc[idx, "ts_opened"].tz is not None else df.loc[idx, "ts_opened"]
                closed_utc = ts_closed_i.tz_convert("UTC") if ts_closed_i.tz is not None else ts_closed_i
                opened_date = opened_utc.normalize()
                closed_date = closed_utc.normalize()
                days_diff = abs((opened_date - closed_date).days)
                if days_diff > config.wash_sale_window_days:
                    continue

                avail = available_shares.loc[idx]
                if avail <= 0:
                    continue

                matched_qty = min(remaining_loss_qty, avail)
                available_shares.loc[idx] -= matched_qty
                remaining_loss_qty -= matched_qty

                # Proportional PnL adjustment
                disallowed_chunk = abs(pnl_i) * (matched_qty / qty_i)
                disallowed_loss_pnl += disallowed_chunk
                df.loc[idx, "basis_adjustment"] += disallowed_chunk

                # Adjust holding period of the replacement position by subtracting loss duration
                loss_duration = ts_closed_i - df.loc[orig_idx_i, "ts_opened"]
                df.loc[idx, "ts_opened"] -= loss_duration
                if idx in closed.index:
                    closed.loc[idx, "ts_opened"] -= loss_duration

                if remaining_loss_qty <= 0:
                    break

            # The taxable PnL is the original PnL (negative) plus the disallowed loss (positive)
            closed.loc[orig_idx_i, "pnl_taxable"] = pnl_i + disallowed_loss_pnl
    else:
        closed["pnl_taxable"] = closed["pnl"]

    # 2. Hold Time Categorization (Short Term vs. Long Term)
    # <= 365 days is short term, > 365 days is long term
    hold_duration = closed["ts_closed"] - closed["ts_opened"]
    closed["is_long_term"] = hold_duration > pd.Timedelta(days=365)

    # Group by tax year
    closed["tax_year"] = closed["ts_closed"].dt.year
    years = sorted(closed["tax_year"].unique())

    total_tax = 0.0
    st_carryforward = 0.0
    lt_carryforward = 0.0

    st_rate = float(config.short_term_rate)
    lt_rate = float(config.long_term_rate)
    offset_limit = float(config.annual_ordinary_income_offset_limit)

    for year in years:
        year_data = closed[closed["tax_year"] == year]

        st_gains = year_data[(~year_data["is_long_term"]) & (year_data["pnl_taxable"] > 0)][
            "pnl_taxable"
        ].sum()
        st_losses = year_data[(~year_data["is_long_term"]) & (year_data["pnl_taxable"] < 0)][
            "pnl_taxable"
        ].sum()

        lt_gains = year_data[(year_data["is_long_term"]) & (year_data["pnl_taxable"] > 0)][
            "pnl_taxable"
        ].sum()
        lt_losses = year_data[(year_data["is_long_term"]) & (year_data["pnl_taxable"] < 0)][
            "pnl_taxable"
        ].sum()

        # Net gains/losses per category
        st_net = st_gains + st_losses - st_carryforward
        lt_net = lt_gains + lt_losses - lt_carryforward

        # Reset carryforwards for the current year
        st_carryforward = 0.0
        lt_carryforward = 0.0

        st_taxable = 0.0
        lt_taxable = 0.0

        # Netting / Offset rules
        if st_net >= 0 and lt_net >= 0:
            # Both are gains, tax them at their respective rates
            st_taxable = st_net
            lt_taxable = lt_net
        elif st_net < 0 and lt_net < 0:
            # Both are losses, combine them and apply offset limit
            total_loss = abs(st_net) + abs(lt_net)
            # Offset ordinary income up to the limit
            allowed_offset = min(total_loss, offset_limit)
            # Offset is taken first from short-term loss
            if abs(st_net) >= allowed_offset:
                st_carryforward = abs(st_net) - allowed_offset
                lt_carryforward = abs(lt_net)
            else:
                remaining_offset = allowed_offset - abs(st_net)
                st_carryforward = 0.0
                lt_carryforward = abs(lt_net) - remaining_offset
        elif st_net >= 0 and lt_net < 0:
            # Net short-term gain, net long-term loss
            net = st_net + lt_net
            if net >= 0:
                st_taxable = net
            else:
                # Net loss is long-term
                allowed_offset = min(abs(net), offset_limit)
                lt_carryforward = abs(net) - allowed_offset
        else:  # st_net < 0 and lt_net >= 0
            # Net short-term loss, net long-term gain
            net = st_net + lt_net
            if net >= 0:
                lt_taxable = net
            else:
                # Net loss is short-term
                allowed_offset = min(abs(net), offset_limit)
                st_carryforward = abs(net) - allowed_offset

        # Calculate tax for the year
        year_tax = (st_taxable * st_rate) + (lt_taxable * lt_rate)
        total_tax += year_tax

    return total_tax


def after_tax_equity_curve(
    positions: pd.DataFrame,
    equity_curve: pd.Series,
    config: TaxConfig,
) -> pd.Series:
    """Step the pretax equity curve down at each tax-year boundary by the
    *cumulative* tax owed through that year, for charting.

    This looks trivial and was hand-rewritten (wrong, three separate times)
    as an inline script snippet before being promoted here: the natural
    first attempt loops over tax years and does ``curve -= cum_tax`` for
    each one, which is a bug -- cum_tax from ``calculate_tax_liability`` is
    already the *cumulative* total through that year, so subtracting it
    once per loop iteration stacks every prior year's cumulative total on
    top of the others instead of the latest one simply superseding them.
    On a 9-tax-year backtest this understated after-tax equity by ~2x
    versus the correct figure (confirmed against `calculate_tax_liability`
    called once on the full position set). The fix is to *assign* the
    running deduction rather than subtract into an accumulator.
    """
    # A strategy that never opens a position (a dud agent proposal, or a
    # baseline that simply never triggered in a short window) produces a
    # positions_report with zero rows *and no columns at all* -- indexing
    # "ts_closed" on that raises KeyError before the len(closed) == 0 guard
    # below is ever reached. Check for the column's existence first.
    if len(positions) == 0 or "ts_closed" not in positions.columns:
        return equity_curve.copy()

    closed = positions[positions["ts_closed"].notna()].copy()
    if len(closed) == 0:
        return equity_curve.copy()

    closed["ts_closed"] = pd.to_datetime(closed["ts_closed"])
    years = sorted(closed["ts_closed"].dt.year.unique())

    deduction = pd.Series(0.0, index=equity_curve.index)
    for year in years:
        subset = closed[closed["ts_closed"].dt.year <= year]
        cumulative_tax = calculate_tax_liability(subset, config)
        deduction.loc[deduction.index.year >= (year + 1)] = cumulative_tax

    return equity_curve - deduction
