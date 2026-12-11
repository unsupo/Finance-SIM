# NautilusTrader Python Strategy Development Guide

This guide describes the API conventions, rules, and restrictions for compiling valid NautilusTrader strategies in this sandbox environment.

---

## 1. Imports Allowlist
All imports must be on the allowlist. Only standard libraries and the `nautilus_trader` package are allowed.
- **Allowed Packages**: `math`, `statistics`, `decimal`, `numpy`, `pandas`, `collections`, `enum`, `datetime`, `typing`, `dataclasses`, `nautilus_trader.*`
- **Indicator Imports**: All indicators (such as `SimpleMovingAverage`, `RelativeStrengthIndex`, `AverageTrueRange`, `MovingAverageConvergenceDivergence`) MUST be imported directly from the `nautilus_trader.indicators` module. Do NOT import from submodules (e.g. do NOT import from `nautilus_trader.indicators.average_true_range`).
  ```python
  # CORRECT
  from nautilus_trader.indicators import SimpleMovingAverage, RelativeStrengthIndex
  
  # INCORRECT
  from nautilus_trader.indicators.rsi import RelativeStrengthIndex
- **Identifier Imports**: You MUST import all required identifier classes (like `InstrumentId`, `Venue`, `ClientOrderId`, `AccountId`) from `nautilus_trader.model.identifiers`.
  ```python
  from nautilus_trader.model.identifiers import InstrumentId, Venue, ClientOrderId
  ```

---

## 2. Strategy and Config Structure
- **Strategy Class**: Must inherit from `nautilus_trader.trading.strategy.Strategy`.
- **Config Class**: Must inherit from `nautilus_trader.trading.strategy.StrategyConfig` and should be decorated with `frozen=True`.
- **CRITICAL - No Config Assignments**: In the constructor of your strategy class, DO NOT write `self.config = config`. The base class handles config assignment automatically when you call `super().__init__(config)`. The `self.config` attribute is a read-only property and writing to it raises an AttributeError.
- **No Account/Venue ID**: DO NOT include parameters like `account_id` or `venue_id` in your custom `StrategyConfig` class.

---

## 3. Registering Indicators
- Use `self.register_indicator_for_bars(bar_type, indicator)` in `on_start()` to register indicators.
- DO NOT use `self.register_indicator(indicator)`. There is no such method.
- **Indicator Initialization**: To check if an indicator has accumulated enough bars to produce values, use `.initialized` (e.g. `self.ema.initialized`). DO NOT check `.is_initialized` (which does not exist).
- **Indicator Values**: The `.value` attribute of an indicator (e.g., `self.sma.value`) returns a standard Python float. DO NOT call `.as_double()` or `.as_decimal()` on it (e.g. `self.sma.value.as_double()` is invalid).

---

## 4. Portfolio & Position Inspection
- **No Positions Iteration**: DO NOT access `self.portfolio.positions` (it does not exist in the public wrapper).
- To inspect current positions, use the following methods:
  ```python
  self.portfolio.is_flat(instrument_id)
  self.portfolio.is_net_long(instrument_id)
  self.portfolio.is_net_short(instrument_id)
  ```
- To close all positions for a specific asset, use:
  ```python
  self.close_all_positions(instrument_id)
  ```
- **Position Status/State**: DO NOT import or use `PositionState` from `nautilus_trader.model.enums` (it does not exist). To check if a position is open, use the boolean property `position.is_open` or check the portfolio status using `self.portfolio.is_flat(instrument_id)`.
- **Account Balance / Equity**: `balance(currency)` and `balance_total(currency)` are **methods** (not properties) and require a `Currency` object argument. Always pass the instrument's quote currency `self.instrument.quote_currency`:
  ```python
  account = self.portfolio.account(venue_id)
  total_balance = account.balance_total(self.instrument.quote_currency).as_decimal()
  ```
  DO NOT use `account.base_currency` (which can be `None`). DO NOT call them without passing a `Currency` object argument. Also, DO NOT access `self.portfolio.account(venue_id).equity` (it does not exist).
  - To convert the balance (`Money` object) to `Decimal`, call `.as_decimal()`. DO NOT call `Decimal(str(balance))` because the string representation contains the currency symbol (e.g. `100000 USD`) which is invalid for Decimal.
- **Price and Size Objects**: Attributes like `bar.close` or `bar.high` return specialized `Price` objects.
  - To convert a `Price` object to `Decimal`, call `bar.close.as_decimal()`. DO NOT write `Decimal(bar.close)`.
  - To convert a `Price` object to `float`, call `bar.close.as_double()` or `float(bar.close)`.
- **Bar Timestamps**: A `Bar` object does not have a `.ts` attribute. To get its timestamp (in nanoseconds), use `bar.ts_event`. DO NOT write `bar.ts`.

---

## 5. Submitting Orders
- Use `self.submit_order(order)` to place orders.
- Generate orders using `self.order_factory.market(instrument_id, order_side, quantity)`. The side argument is named `order_side` and the quantity argument is named `quantity` (NOT `qty`). DO NOT use keyword arguments `side=` or `qty=` (always use `order_side=` and `quantity=`, or pass them positionally).
- DO NOT import `OrderId` from `nautilus_trader.model.identifiers` (it does not exist). Use `ClientOrderId` or `VenueOrderId` instead.
- **Instrument Identifiers**: The `InstrumentId` class has a `.venue` attribute (returns the `Venue` identifier). DO NOT access `instrument_id.venue_id` (it does not exist).

- In NautilusTrader, the `Instrument` class (and its subclasses like `Equity`) uses the `min_quantity` attribute to represent the minimum order size, rather than `min_size`. Ensure strategy logic references `instrument.min_quantity` when checking minimum quantity requirements.

- Always convert NautilusTrader decimal-backed types (such as `Price`, `Quantity`, and `Money`) to Python `Decimal` using their `.as_decimal()` method instead of wrapping their string representation with `Decimal(str(...))`, which can raise a `decimal.ConversionSyntax` error due to non-numeric string formatting.

- When retrieving account balances via `account.balance_total(currency)` or similar query methods, always check if the returned object is `None` before calling `.as_decimal()` since a balance may not yet exist for that currency. Safely assign the result to a variable and apply a fallback default, for example: `total_balance_money = account.balance_total(currency); total_balance = total_balance_money.as_decimal() if total_balance_money is not None else Decimal("0.0")`.

- Always use `self.instrument.make_qty(value)` or `self.instrument.round_size(value)` to convert a Decimal or numeric value to a `Quantity` object for order sizes, rather than importing or constructing `Quantity` directly (which requires a second positional unit argument like `Quantity(value, Lot)`).

- Always reference the exact field names defined in the custom `StrategyConfig` class (e.g., using `self.config.venue_id` instead of `self.config.venue`), or extract the venue directly from the instrument identifier using `self.config.instrument_id.venue` when retrieving an account from the portfolio.

- Do not import standard library modules like `time` or `datetime` in strategy code; instead, utilize the strategy's built-in `self.clock` or utility functions from `nautilus_trader.core.datetime` (such as `unix_nanos_to_dt`) to perform timestamp conversions and retrieve calendar or clock information.

- Use the strategy logger instance `self.log` to write log messages (e.g., `self.log.critical()` and `self.log.warning()`) instead of trying to call logging methods directly on the `Strategy` object itself.

- When retrieving the balance of a specific currency using `Account.balance_total(currency)`, the return value is not a Money object (which has `as_decimal()`), but a `Quantity` object; you must call `account.balance_total(currency).as_decimal()` directly as the method always returns a `Quantity`, or handle it correctly if checking for `None`.

- Always check if instrument properties (such as `min_quantity` or `min_price`) are `None` before comparing them, and ensure all comparisons are done between compatible types by converting `Quantity` or `Price` objects to `Decimal` using `.as_decimal()`.

- Do not write drawdown checks or circuit breakers that suspend or halt trading when the account balance evaluates to `None` or `0.0` (which is a common initialization state on early bars), as this will cause the strategy to permanently lock itself out on the first bar. If you implement a drawdown check, always guard it with a check that current equity is strictly positive (e.g. `if current_equity > 0.0:`).

- Do not call `.strftime()` on pandas `Timestamp` or `datetime` objects inside strategy code, as it internally triggers a restricted import of the `time` module which is blocked by the security sandbox. Instead, format or compare dates using `str(dt.date())`, `dt.date().isoformat()`, or direct integer properties (e.g., `dt.year`, `dt.month`, `dt.day`).



- Do not call `.value()` on NautilusTrader indicators (e.g., `self.rsi.value()`), as `.value` is a Cython property returning a `float` and is not callable. Access it directly as a property, such as `self.rsi.value`.

- Always use standard Python logging levels as methods on the `Strategy.log` object (e.g., `self.log.info`, `self.log.warn`, `self.log.error`) or pass log level constants, as `nautilus_trader.common.component.Logger` does not support a `critical` method.

- Always use `self.log.warning` instead of `self.log.warn` when logging warning-level messages in NautilusTrader strategies, as the `nautilus_trader.common.component.Logger` class does not implement the deprecated `warn` alias.

- Avoid adding permanent trade-halting daily drawdown circuit breakers, exposure watchdogs, or overly tight volatility cooldowns (such as multi-bar stop locks or rigid suspension limits) unless explicitly requested, as these overlays systematically choke entry signals and cause trade starvation in multi-decade horizons. Focus on dynamic position sizing and standard trailing stops instead.


- Do not call `round_size()` on `Instrument` objects to format or round order quantities; instead, use `instrument.make_qty(quantity)` to correctly round and align sizes to the instrument's lot size or size increment constraints.

- Ensure all indicator attributes referenced in the `on_bar` or other event handlers (such as `self.sma_20`) have been correctly initialized in the `__init__` method and registered in `on_start`, avoiding typographical mismatches between defined attributes (e.g., `self.sma_200`) and accessed attributes (e.g., `self.sma_20`).

- In NautilusTrader, update indicators with raw values using the `.update(value)` method rather than calling `.handle_value()`, which is not supported on indicator objects like `SimpleMovingAverage`.

- When manually updating a built-in NautilusTrader indicator (such as `SimpleMovingAverage`) with a raw scalar value (like a `float` or `double`), call the `update_raw(value)` method instead of `update(value)`.

- In NautilusTrader, do not attempt to retrieve `Position` objects directly from the `Portfolio` object (e.g., `self.portfolio.position()`). Instead, retrieve them from the strategy cache using `self.cache.positions(instrument_id=...)`, which returns a list of active positions for the specified instrument.

- Always check that strategy state variables representing prices (such as `entry_price`) are not `None` before performing arithmetic operations, as positions can exist at strategy startup without these variables being initialized.

- NautilusTrader indicator classes (such as `ExponentialMovingAverage` or `RelativeStrengthIndex`) do not expose a list of historical values via a `.values` attribute; you must manually track historical indicator values in a list or collection within the strategy if past values are required.

- When retrieving historical bars from the cache using `self.cache.bars()`, do not pass a `limit` keyword argument as it is not supported by the API; retrieve the list of bars using the `bar_type_id` parameter and slice the returned list (e.g., `self.cache.bars(bar_type_id=self.config.bar_type)[-3:]`) to obtain the desired number of recent bars.

- In NautilusTrader strategies, access the entry price of a `Position` object using the `avg_px_open` property (which represents the average entry price of the open position) instead of referencing a non-existent `entry_price` attribute.

- Avoid using the Python built-in `next()` function or generator expressions within compiled strategies; instead, use a standard `for` loop to iterate and find the desired element (such as an open position) to prevent compilation or runtime lookup errors.

- In NautilusTrader, bar price fields (such as `bar.open`, `bar.high`, `bar.low`, and `bar.close`) are native Python `float` objects and do not have an `as_decimal()` method; convert them to `Decimal` by wrapping them directly, e.g., `Decimal(str(bar.close))`.

- **Prevent comparison errors with uninitialized state variables**: Always check if tracking variables (such as `_highest_close_since_entry` or `_lowest_close_since_entry`) are `None` before passing them to comparison functions like `max()` or `min()`, or initialize them with the entry price immediately upon position entry.

- Ensure all strategy implementation classes explicitly inherit from `nautilus_trader.strategy.Strategy` to allow the compiler to correctly identify and register the subclass during module inspection.

- Ensure all statements following a conditional or loop block are strictly aligned with either the block's parent level or an existing outer scope, preventing `SyntaxError` exceptions caused by unindenting to arbitrary or non-matching whitespace levels.

- Always use the correct `nautilus_trader` namespace for all imports; typographical errors such as `nautulum_trader` will trigger sanitization failures because the package name is unrecognized and not on the allowed import list.

- Avoid importing from unverified or third-party modules like `nautilus_trade_indicators`; ensure all technical indicators are sourced from the official `nautilus_trader.indicators` namespace to prevent strategy sanitization failures.

- Ensure that all elements within a `from ... import (...)` block are valid Python identifiers and never include stray numeric literals or constructor arguments.

- Ensure that all object initializations and argument lists are syntactically complete with closed parentheses before introducing any block-level `if` statements, avoiding partial expressions such as `ADX(1 if...`.

- Ensure all imports and object references use the correct `nautilus_trader` package name, specifically avoiding typos like `naututils_trader`.

- There is no `ADX` or `DirectionalMovementIndex` in `nautilus_trader.indicators` -- the ADX/directional-movement indicator is named `DirectionalMovement` (`from nautilus_trader.indicators import DirectionalMovement`). More generally, verify an indicator's exact class name is actually present in `nautilus_trader.indicators` before importing it -- don't guess a "full descriptive name."

- Verify that all NautilusTrader module names and class attributes are spelled correctly (e.g., `nautilus_trader` instead of `nautlstr_trget`, and `short_hard_stop_pct` or `_aggressive_trailing_short` instead of `short_hard_stop_stop` or `_aggressive_t_short`) to avoid `ImportError` and `AttributeError`.

- Ensure proper whitespace between control-flow keywords (e.g., `elif`) and their conditional expressions, and always use valid attribute access (`self.portfolio.<method>`) when calling NautilusTrader API methods.

- Avoid using assignment expressions (`:=`) within logical conditional checks (e.g., `if` or `elif` clauses) and function argument lists; instead, perform any necessary assignments as separate statements prior to use so that the compiler only encounters pure, non-assigning expressions in those contexts.
