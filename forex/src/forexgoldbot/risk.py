"""Risk management: instrument-aware sizing, caps, daily loss limits."""
from typing import Tuple, Optional
import math
import pandas as pd
from .config import InstrumentSpec, BotConfig


class RiskManager:
    """Manages position sizing and risk controls based on instrument specifications."""
    
    def __init__(self, config: BotConfig, instrument: InstrumentSpec):
        self.config = config
        self.instrument = instrument
        self.daily_pnl = 0.0
        self.daily_start_capital = config.CAPITAL

    def reset_daily(self, capital: float) -> None:
        """Reset daily PnL tracking with new starting capital."""
        if not isinstance(capital, (int, float)) or pd.isna(capital):
            raise ValueError("Capital must be a valid positive number")
        self.daily_pnl = 0.0
        self.daily_start_capital = float(capital)

    def daily_loss_exceeded(self) -> bool:
        """Check if daily loss limit has been exceeded."""
        if not isinstance(self.daily_start_capital, (int, float)) or self.daily_start_capital <= 0:
            return True
        
        limit = self.daily_start_capital * self.config.MAX_DAILY_LOSS_PERC
        return self.daily_pnl <= -limit

    def compute_position_size(self, signal: str, entry_price: float,
                             stop_loss: float, capital: float) -> Tuple[float, float, float]:
        """
        Compute position size based on risk parameters.
        
        Returns (units, stop_loss, take_profit_adjusted) where units are lots.
        Risk is computed in account currency using instrument contract size.
        """
        # Validate signal
        if signal not in ("BUY", "SELL"):
            return 0.0, float("nan"), float("nan")

        # Check daily loss limit
        if self.daily_loss_exceeded():
            return 0.0, float("nan"), float("nan")

        # Validate entry price and stop loss distance
        atr_distance = abs(entry_price - stop_loss)
        if atr_distance <= 0 or not math.isfinite(atr_distance):
            return 0.0, float("nan"), float("nan")

        # Calculate max risk amount (e.g., 1% of capital)
        max_risk_amount = capital * self.config.RISK_PERC
        
        # Value per 1 unit (lot) per 1 price unit in account currency
        value_per_unit_per_price = (
            self.instrument.contract_size 
            * self.instrument.quote_to_account_rate
        )
        
        if value_per_unit_per_price <= 0:
            return 0.0, float("nan"), float("nan")
        
        # Risk per unit = distance × value per unit per price
        risk_per_unit = atr_distance * value_per_unit_per_price
        
        if risk_per_unit <= 0:
            return 0.0, float("nan"), float("nan")

        # Calculate units based on risk
        units = max_risk_amount / risk_per_unit
        
        # Cap by instrument maximum
        units = min(units, self.instrument.max_units)
        
        # Cap by affordable units (prevent over-leveraging)
        if entry_price > 0 and value_per_unit_per_price > 0:
            affordable = capital / (entry_price * value_per_unit_per_price)
            units = min(units, affordable)
        
        # Validate final units
        if not math.isfinite(units) or units <= 0:
            return 0.0, float("nan"), float("nan")

        # Calculate take profit at 2:1 reward/risk ratio by default
        tp_distance = atr_distance * 2.0
        
        if signal == "BUY":
            take_profit = entry_price + tp_distance
        else:
            take_profit = entry_price - tp_distance
            
        return float(units), float(stop_loss), float(take_profit)

    def compute_sl_tp_from_atr(self, signal: str, entry_price: float, atr: float,
                               sl_mult: float = 1.5, tp_mult: float = 3.0) -> Tuple[float, float]:
        """
        Compute stop loss and take profit based on ATR multiples.
        
        Args:
            signal: BUY or SELL
            entry_price: Current entry price
            atr: Average True Range value
            sl_mult: Stop loss multiplier (default 1.5)
            tp_mult: Take profit multiplier (default 3.0 for 2:1 R:R)
        
        Returns:
            Tuple of (stop_loss, take_profit) prices
        """
        # Validate inputs
        if signal not in ("BUY", "SELL"):
            return float("nan"), float("nan")
        
        if not math.isfinite(atr) or atr <= 0:
            return float("nan"), float("nan")
        
        if sl_mult <= 0 or tp_mult <= 0:
            return float("nan"), float("nan")

        if signal == "BUY":
            # For BUY: SL below entry, TP above entry
            sl = entry_price - atr * sl_mult
            tp = entry_price + atr * tp_mult
        elif signal == "SELL":
            # For SELL: SL above entry, TP below entry
            sl = entry_price + atr * sl_mult
            tp = entry_price - atr * tp_mult
        else:
            return float("nan"), float("nan")
            
        return sl, tp