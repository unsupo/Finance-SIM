
- Avoid combining multiple strict, absolute-threshold filters (such as rigid trend, pullback, and momentum triggers) in a pure conjunction logic, as this creates a highly fragile state space that systematically leads to trade starvation (zero execution); instead, design entry rules using adaptive or relative criteria (like volatility-based scaling) that dynamically adjust to varying market regimes.

- Combining multiple rigid structural filters with precise, single-bar boundary crossovers creates an over-constrained entry state that easily leads to trade starvation; design entries using broader state-based ranges or multi-bar trigger windows to ensure execution viability.

- **Avoid Over-Constrained Entry Gates:** Combining multiple independent, narrow, and synchronous filtering thresholds (such as strict price-to-indicator boundaries and single-bar direction checks) severely restricts trade frequency; design entry conditions with wider, adaptive ranges or smoothed trend metrics to prevent complete market underparticipation.

- Avoid using rigid, multi-indicator conjunctions (logical "AND" chains of static thresholds) for entry conditions, as they exponentially reduce execution frequency and risk rendering the strategy completely inactive during common regime shifts or variations in instrument scale.

- Avoid chaining multiple static, non-adaptive entry filters (such as rigid trend, momentum, and volatility thresholds) without fallback or dynamic scaling mechanisms, as this creates a fragile entry funnel that can completely lock the strategy out of trading during minor regime shifts.

- **Avoid Over-Constrained Multi-Filter Entry Logic**: Layering multiple independent filters (e.g., trend direction, pullback history, and narrow oscillator entry windows) often leads to severe under-trading, which can artificially inflate risk-adjusted performance metrics (like Sharpe or Sortino ratios) in backtests due to low market exposure while failing to deploy risk and generate meaningful absolute returns.

- **Avoid multi-state entry signals with infinite lifetimes and exact single-bar crossover dependencies:** Sequential multi-bar setup-and-trigger logic must incorporate explicit expiration windows (Time-To-Live) and flexible execution ranges to prevent permanent state-lock and signal starvation under shifting market regimes.

- Incorporating permanent, terminal risk halts (such as a hard shutdown boolean on equity drawdown) without time-based cool-offs or adaptive reset mechanisms risks transforming a single adverse market cycle into permanent strategy paralysis across long-term backtests or live operations.

- Combining restrictive trend-following entry filters with static counter-trend exit rules (such as fixed oscillator thresholds) systematically limits capital velocity and cuts winning trends short, leading to prolonged drawdown durations and underperformance during strong market regimes.

- Over-constraining entry conditions and implementing step-function risk throttles to minimize absolute drawdown depth often backfires by trapping the strategy in cash during market recoveries, creating prolonged drawdown durations and high opportunity costs.

- Stacked, conjunctive entry rules (combining macro regime filters, multi-bar pullback setups, and immediate momentum triggers) often create a logical paradox that results in signal starvation, meaning strategies should instead use sequential state-machine triggers or time-window buffers to allow entry conditions to align dynamically rather than requiring simultaneous occurrence.

- Avoid stacking multiple transient, single-bar crossover triggers and narrow time-to-live conditions in series, as this hyper-conjunction of restrictive entry windows systematically causes signal paralysis and severe under-trading.

- **Avoid combining multi-stage, time-constrained entry triggers with binary risk-halting mechanisms, as this over-constrains execution frequency and causes prolonged periods of capital stagnation (flatlining) during market regime shifts.**

- When designing regime-based strategies, define directional state boundaries (e.g., bullish vs. bearish) as strictly mutually exclusive to prevent overlapping conditions that neutralize active trading logic and degenerate the model into an unintended passive hold.

- Implementing irreversible, hard circuit breakers on drawdown limits converts temporary paper drawdowns into permanent capital losses; risk-management frameworks should instead utilize dynamic deleveraging or temporary cooldown periods to maintain the strategy's capacity to recover when market conditions normalize.

- Overly aggressive risk-reduction scaling during drawdowns combined with rigid entry constraints can create a compounding "recovery trap," where a strategy trading with reduced size and low frequency cannot generate the returns necessary to overcome cash drag and recover from past drawdowns within a reasonable time horizon.
