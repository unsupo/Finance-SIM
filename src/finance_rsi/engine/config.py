"""Typed configuration for the simulation & execution engine.

All transaction-cost knobs live here so the RSI loop's Risk Management Agent
can propose changes to a single, serializable object rather than reaching
into engine internals.
"""

from __future__ import annotations

from decimal import Decimal
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class CommissionMode(str, Enum):
    """How the venue's broker-side commission is charged."""

    FIXED = "fixed"
    """A flat currency amount per fill (e.g. $1.00/trade)."""

    VARIABLE = "variable"
    """A percentage of trade notional, in basis points."""


class FeeConfig(BaseModel):
    """Composable transaction-cost model.

    Total cost per fill = exchange maker/taker fee + broker commission +
    half-spread cost. Each component is independently configurable so a
    strategy can be evaluated under, e.g., an exchange-fee-free venue with
    only spread cost, or a flat-commission broker with no exchange fee.
    """

    maker_fee_bps: Decimal = Field(default=Decimal("2.0"), ge=0)
    """Exchange maker (liquidity-providing) fee, in basis points of notional."""

    taker_fee_bps: Decimal = Field(default=Decimal("5.0"), ge=0)
    """Exchange taker (liquidity-removing) fee, in basis points of notional."""

    commission_mode: CommissionMode = CommissionMode.VARIABLE
    """Whether the broker commission is a fixed amount or a % of notional."""

    fixed_commission_per_fill: Decimal = Field(default=Decimal("0.00"), ge=0)
    """Used when commission_mode == FIXED. Currency units of the account."""

    variable_commission_bps: Decimal = Field(default=Decimal("0.0"), ge=0)
    """Used when commission_mode == VARIABLE. Basis points of notional."""

    spread_bps: Decimal = Field(default=Decimal("2.0"), ge=0)
    """Assumed full bid/ask spread, in basis points of mid price.

    Every fill pays half this spread (crossing from mid to the touch),
    charged as a basis-points-of-notional cost alongside fees/commission.
    This is a standard practical approximation to full L1 order-book
    simulation, applied uniformly to both resting and aggressive fills.
    """

    spread_volatility_multiplier: Decimal = Field(default=Decimal("0.0"), ge=0)
    """Coefficient to scale the spread based on rolling price volatility.
    If 0, spread is constant. If > 0, spread scales dynamically."""

    market_impact_coef: Decimal = Field(default=Decimal("0.0"), ge=0)
    """Coefficient for size-based market impact cost (bps per unit of fill quantity)."""


class SlippageConfig(BaseModel):
    """Probabilistic fill-price slippage and message latency."""

    prob_slippage: Decimal = Field(default=Decimal("0.10"), ge=0, le=1)
    """Probability a fill slips by one price increment against the order."""

    base_latency_ms: int = Field(default=50, ge=0)
    """Base simulated exchange round-trip latency, in milliseconds."""

    insert_latency_ms: int = Field(default=10, ge=0)
    update_latency_ms: int = Field(default=10, ge=0)
    cancel_latency_ms: int = Field(default=5, ge=0)

    random_seed: int | None = Field(default=None)
    """Seed for slippage draws. Set for reproducible backtests."""


class VenueConfig(BaseModel):
    """Account/venue setup for the simulated exchange."""

    venue_name: str = "SIM"
    starting_balance: Decimal = Field(default=Decimal(100000))
    currency: str = "USDT"

    account_type: Literal["CASH", "MARGIN"] = "MARGIN"
    """CASH accounts (real spot behavior) cannot hold net-short positions.
    MARGIN allows both directions, gated by max_leverage -- the Risk
    Management Agent's leverage constraint is enforced here."""

    max_leverage: Decimal = Field(default=Decimal("2.0"), gt=0)

    daily_borrow_rate_bps: Decimal = Field(default=Decimal("0.0"), ge=0)
    """Daily interest rate/borrow fee charged on short positions, in basis points of position value."""

    risk_free_rate: Decimal = Field(default=Decimal("0.0"), ge=0)
    """Annualized risk-free rate used for Sharpe ratio calculation (e.g. 0.04 for 4%)."""


class EngineConfig(BaseModel):
    """Top-level engine configuration passed to :class:`BacktestRunner`."""

    fees: FeeConfig = Field(default_factory=FeeConfig)
    slippage: SlippageConfig = Field(default_factory=SlippageConfig)
    venue: VenueConfig = Field(default_factory=VenueConfig)
    log_level: str = "ERROR"


class TaxConfig(BaseModel):
    """US-style federal capital gains tax assumptions.

    Deliberately separate from :class:`EngineConfig` -- tax liability isn't
    a per-fill execution cost, it's a portfolio-level, jurisdiction-specific
    calculation applied after the fact (see ``utils/taxes.py``). Passed
    explicitly to ``compute_metrics(..., taxes=...)`` rather than being a
    field on every EngineConfig, so backtests that don't care about tax
    treatment don't have to think about it.

    Scope: federal short-term (ordinary-income-rate) vs. long-term
    (preferential-rate) capital gains, wash-sale loss disallowance, and
    Schedule-D-style loss netting/carryforward. Out of scope: state tax,
    NIIT, AMT, qualified-dividend treatment, Section 1256 60/40 contracts.
    """

    account_type: Literal["TAXABLE", "ROTH_IRA", "TRADITIONAL_IRA"] = "TAXABLE"
    """Buying/selling inside ROTH_IRA or TRADITIONAL_IRA triggers no tax
    event at all -- no short/long-term distinction, no wash-sale rule, no
    turnover penalty -- so a high-turnover strategy's tax drag (see the
    naive-RSI and SMA-cross experiments) simply doesn't exist inside either
    wrapper. The difference between the two account types is outside a
    backtest's scope: ROTH_IRA is genuinely tax-free on qualified
    withdrawal (contributions were already after-tax); TRADITIONAL_IRA
    only *defers* tax to an eventual ordinary-income-rate withdrawal this
    model doesn't simulate (unknown future bracket, unknown withdrawal
    date). Both return $0 tax_liability from `calculate_tax_liability`,
    which is exact for ROTH_IRA and an intentional simplification (ignores
    the deferred bill) for TRADITIONAL_IRA.
    """

    short_term_rate: Decimal = Field(default=Decimal("0.37"), ge=0, le=1)
    """Applied to gains on positions held <= 365 days (ordinary-income proxy).
    Ignored when account_type != "TAXABLE"."""

    long_term_rate: Decimal = Field(default=Decimal("0.15"), ge=0, le=1)
    """Applied to gains on positions held > 365 days.
    Ignored when account_type != "TAXABLE"."""

    wash_sale_enabled: bool = True
    wash_sale_window_days: int = Field(default=30, ge=0)
    """Days before/after a loss sale in which a repurchase disallows the loss."""

    annual_ordinary_income_offset_limit: Decimal = Field(default=Decimal("3000"), ge=0)
    """Max net capital loss deductible against ordinary income per tax year;
    the rest carries forward (IRC Section 1211/1212)."""
