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

    # Ensure we only process closed positions
    closed = positions[positions["ts_closed"].notna()].copy()
    if len(closed) == 0:
        return 0.0

    # Parse timestamps
    closed["ts_opened"] = pd.to_datetime(closed["ts_opened"])
    closed["ts_closed"] = pd.to_datetime(closed["ts_closed"])

    # Parse PnL to float
    closed["pnl"] = closed["realized_pnl"].apply(_parse_money)

    # Chronological sort
    closed = closed.sort_values("ts_closed").reset_index(drop=True)

    # 1. Wash Sale Loss Disallowance
    if config.wash_sale_enabled:
        disallowed = np.zeros(len(closed), dtype=bool)
        window = pd.Timedelta(days=config.wash_sale_window_days)
        for i in range(len(closed)):
            if closed.loc[i, "pnl"] >= 0:
                continue

            # Look for other positions of the same instrument opened within the window
            inst_id = closed.loc[i, "instrument_id"]
            ts_closed_i = closed.loc[i, "ts_closed"]

            # Check other positions
            for j in range(len(closed)):
                if i == j:
                    continue
                if closed.loc[j, "instrument_id"] != inst_id:
                    continue

                ts_opened_j = closed.loc[j, "ts_opened"]
                if abs(ts_opened_j - ts_closed_i) <= window:
                    disallowed[i] = True
                    break

        closed["pnl_taxable"] = np.where(disallowed, 0.0, closed["pnl"])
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
