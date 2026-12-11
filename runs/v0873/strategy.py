from decimal import Decimal
from collections import deque
from typing import Deque, Optional
from nautilus_trader.indicators import SimpleMovingAverage, ExponentialMovingAverage, RelativeStrengthIndex, AverageTrueRange
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity, Price
from nautilus_trader.trading.strategy import Strategy, StrategyConfig

class TacticalPullbackConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    
    # Technical Parameters
    sma_period: int = 100
    ema_period: int = 20
    rsi_period: int = 14
    atr_period: int = 14
    
    # RSI thresholds
    rsi_threshold_strong: float = 50.0
    rsi_threshold_weak: float = 38.0
    rsi_trigger_level: float = 40.0
    rsi_exit_level: float = 70.0
    
    # Risk Parameters
    risk_factor: Decimal = Decimal("0.015")  # 1.5% risk per trade
    max_position_leverage: Decimal = Decimal("2.0")  # 2.0x leverage
    max_margin_utilization: Decimal = Decimal("0.85")  # 85% limit
    drawdown_limit: Decimal = Decimal("0.10")  # 10% drawdown from peak

class TacticalPullbackStrategy(Strategy):
    def __init__(self, config: TacticalPullbackConfig) -> None:
        super().__init__(config)
        self.config: TacticalPullbackConfig
        
        self.sma_100 = SimpleMovingAverage(self.config.sma_period)
        self.ema_20 = ExponentialMovingAverage(self.config.ema_period)
        self.rsi_14 = RelativeStrengthIndex(self.config.rsi_period)
        self.atr_14 = AverageTrueRange(self.config.atr_period)
        
        # State tracking
        self.highest_close_since_entry: Optional[Decimal] = None
        self.entry_price: Optional[Decimal] = None
        self.entry_atr: Optional[Decimal] = None
        
        # Drawdown circuit breaker tracking
        self.peak_equity: Decimal = Decimal("0.0")
        self.strategy_halted: bool = False
        
        # Pullback setup history
        self.pullback_history: list[bool] = []
        self.pullback_setup_primed: bool = False
        
        # Previous bar states for trigger checks
        self.prev_rsi: Optional[float] = None
        
    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument {self.config.instrument_id} not found in cache.")
            return
        self.subscribe_bars(self.config.bar_type)
        self.register_indicator_for_bars(self.config.bar_type, self.sma_100)
        self.register_indicator_for_bars(self.config.bar_type, self.ema_20)
        self.register_indicator_for_bars(self.config.bar_type, self.rsi_14)
        self.register_indicator_for_bars(self.config.bar_type, self.atr_14)
        
    def on_bar(self, bar: Bar) -> None:
        if self.strategy_halted:
            return
            
        if not (self.sma_100.initialized and self.ema_20.initialized and self.rsi_14.initialized and self.atr_14.initialized):
            return
            
        close_dec = bar.close.as_decimal()
        sma_val = Decimal(str(self.sma_100.value))
        ema_val = Decimal(str(self.ema_20.value))
        rsi_val = self.rsi_14.value
        atr_val = Decimal(str(self.atr_14.value))
        
        # Circuit Breaker check
        venue = self.config.instrument_id.venue
        account = self.portfolio.account(venue)
        if account is None:
            self.log.warning(f"Account not found for venue: {venue}. Skipping execution.")
            return
            
        total_balance_qty = account.balance_total(self.instrument.quote_currency)
        total_balance = total_balance_qty.as_decimal() if total_balance_qty is not None else Decimal("0.0")
        
        if total_balance > self.peak_equity:
            self.peak_equity = total_balance
            
        if total_balance > Decimal("0.0") and total_balance < (self.peak_equity * (Decimal("1.0") - self.config.drawdown_limit)):
            self.strategy_halted = True
            self.log.error(f"Strategy halted due to balance drop ({total_balance}) below drawdown threshold.")
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id)
            return
            
        # Determine adaptive RSI threshold and update pullback setup history
        active_threshold = self.config.rsi_threshold_strong if close_dec > ema_val else self.config.rsi_threshold_weak
        rsi_dipped = rsi_val < active_threshold
        self.pullback_history.append(rsi_dipped)
        if len(self.pullback_history) > 10:
            self.pullback_history.pop(0)
        self.pullback_setup_primed = any(self.pullback_history)
        
        # Position and Order Management
        is_flat = self.portfolio.is_flat(self.config.instrument_id)
        if not is_flat:
            if self.entry_price is None or self.entry_atr is None:
                self.entry_price = close_dec
                self.entry_atr = atr_val
                self.highest_close_since_entry = close_dec
                
            if close_dec > self.highest_close_since_entry:
                self.highest_close_since_entry = close_dec
                
            trailing_stop = self.highest_close_since_entry - (Decimal("2.0") * self.entry_atr)
            initial_stop = self.entry_price - (Decimal("2.0") * self.entry_atr)
            stop_loss = max(initial_stop, trailing_stop)
            take_profit = self.entry_price + (Decimal("4.0") * self.entry_atr)
            
            if close_dec <= stop_loss:
                self.log.info(f"Stop-loss breached at {close_dec} (Stop: {stop_loss}). Exiting position.")
                self.close_all_positions(self.config.instrument_id)
                self._reset_entry_state()
            elif close_dec >= take_profit:
                self.log.info(f"Take-profit hit at {close_dec} (Target: {take_profit}). Exiting position.")
                self.close_all_positions(self.config.instrument_id)
                self._reset_entry_state()
            elif close_dec < sma_val:
                self.log.info(f"Regime exit triggered: close {close_dec} below SMA 100 {sma_val}. Exiting position.")
                self.close_all_positions(self.config.instrument_id)
                self._reset_entry_state()
            elif rsi_val >= self.config.rsi_exit_level:
                self.log.info(f"Momentum exhaustion exit triggered: RSI {rsi_val} >= {self.config.rsi_exit_level}. Exiting position.")
                self.close_all_positions(self.config.instrument_id)
                self._reset_entry_state()
                
        else:
            self._reset_entry_state()
            macro_filter = close_dec > sma_val
            price_trigger = close_dec >= ema_val
            rsi_trigger = (self.prev_rsi is not None) and (self.prev_rsi <= self.config.rsi_trigger_level) and (rsi_val > self.config.rsi_trigger_level)
            
            if macro_filter and self.pullback_setup_primed and (price_trigger or rsi_trigger):
                risk_amount = total_balance * self.config.risk_factor
                if atr_val <= Decimal("0"):
                    return
                position_size = risk_amount / (Decimal("2.0") * atr_val)
                
                max_nominal = total_balance * self.config.max_position_leverage
                calculated_nominal = position_size * close_dec
                if calculated_nominal > max_nominal:
                    position_size = max_nominal / close_dec
                    
                max_allowed_nominal = max_nominal * self.config.max_margin_utilization
                if position_size * close_dec > max_allowed_nominal:
                    self.log.warning(f"Denying entry: required nominal {position_size * close_dec} exceeds limits.")
                    return
                    
                # Min quantity check
                min_qty = self.instrument.min_quantity
                min_qty_dec = min_qty.as_decimal() if min_qty is not None else Decimal("0.0")
                if position_size < min_qty_dec:
                    self.log.warning(f"Trade size {position_size} is below minimum {min_qty_dec}.")
                    return
                    
                # Apply size precision
                if self.instrument.size_precision is not None:
                    position_size = round(position_size, self.instrument.size_precision)
                    
                if position_size < min_qty_dec or position_size <= 0:
                    return
                    
                qty_obj = self.instrument.make_qty(position_size)
                order = self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=qty_obj,
                )
                self.submit_order(order)
                
                self.entry_price = close_dec
                self.entry_atr = atr_val
                self.highest_close_since_entry = close_dec
                
        self.prev_rsi = rsi_val
        
    def _reset_entry_state(self) -> None:
        self.entry_price = None
        self.entry_atr = None
        self.highest_close_since_entry = None
        
    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id)
