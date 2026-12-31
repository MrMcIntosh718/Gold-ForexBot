"""Strategy signal generation."""
import pandas as pd
from functools import cached_property
from typing import Optional, List
from .indicators import IndicatorEngine


class SignalGenerator:
    """Generates trading signals based on various technical analysis strategies."""
    
    def __init__(self, data: pd.DataFrame, config):
        self.data = data
        self.config = config
        self.ind = IndicatorEngine(data, config)

    # One generator per fixed history. Compute only the strategies requested.
    @cached_property
    def _macd(self):
        return self.ind.macd()

    @cached_property
    def _bands(self):
        return self.ind.bollinger()

    @cached_property
    def _cloud(self):
        return self.ind.ichimoku()

    def _macd_signal(self, i: int = -1) -> str:
        """Generate signal from MACD crossover strategy."""
        macd_series, signal_series = self._macd
        
        if len(macd_series) < 2:
            return "HOLD"
            
        lm, pm = macd_series.iloc[i], macd_series.iloc[i - 1]
        ls, ps = signal_series.iloc[i], signal_series.iloc[i - 1]
        
        # Check for NaN values
        if any(pd.isna(x) for x in (lm, pm, ls, ps)):
            return "HOLD"
            
        # BUY: MACD crosses above signal line
        if lm > ls and pm <= ps:
            return "BUY"
        # SELL: MACD crosses below signal line
        if lm < ls and pm >= ps:
            return "SELL"
        
        return "HOLD"

    def _bb_signal(self, i: int = -1) -> str:
        """Generate signal from Bollinger Bands reversion strategy."""
        upper, lower, _ = self._bands
        close = self.data["Close"].iloc[i]
        u, l = upper.iloc[i], lower.iloc[i]
        
        # Check for NaN values
        if any(pd.isna(x) for x in (u, l, close)):
            return "HOLD"
            
        # BUY: Price below lower band (oversold)
        if close < l:
            return "BUY"
        # SELL: Price above upper band (overbought)
        if close > u:
            return "SELL"
        
        return "HOLD"

    def _ichimoku_signal(self, i: int = -1) -> str:
        """Generate signal from Ichimoku Cloud trend strategy."""
        tenkan, kijun, senkou_a, senkou_b = self._cloud
        close = self.data["Close"].iloc[i]
        t, k = tenkan.iloc[i], kijun.iloc[i]
        sa, sb = senkou_a.iloc[i], senkou_b.iloc[i]
        
        # Check for NaN values
        if any(pd.isna(x) for x in (t, k, sa, sb, close)):
            return "HOLD"
            
        # BUY: Price above cloud and Tenkan > Kijun (bullish)
        if close > sa and close > sb and t > k:
            return "BUY"
        # SELL: Price below cloud and Tenkan < Kijun (bearish)
        if close < sa and close < sb and t < k:
            return "SELL"
        
        return "HOLD"

    def generate(self, strategy: str, i: Optional[int] = None) -> Optional[str]:
        """
        Generate trading signal based on specified strategy.
        
        Args:
            strategy: Strategy name (MACD_CROSSOVER, BB_REVERSION, 
                     ICHIMOKU_TREND, or CONSENSUS)
            i: Zero-based bar number, defaulting to the last bar.
        
        Returns:
            Signal string: "BUY", "SELL", or "HOLD"
        """
        if i is None:
            i = len(self.data) - 1
        if i < 2:
            return "HOLD"
            
        s = strategy.upper()
        
        if s == "MACD_CROSSOVER":
            return self._macd_signal(i)
        elif s == "BB_REVERSION":
            return self._bb_signal(i)
        elif s == "ICHIMOKU_TREND":
            return self._ichimoku_signal(i)
        elif s == "CONSENSUS":
            # Aggregate signals from all strategies
            votes = [self._macd_signal(i), self._bb_signal(i), self._ichimoku_signal(i)]
            buy = votes.count("BUY")
            sell = votes.count("SELL")
            
            if buy >= 2:
                return "BUY"
            elif sell >= 2:
                return "SELL"
            else:
                return "HOLD"
        
        # Unknown strategy - default to HOLD
        return "HOLD"

    def get_all_signals(self) -> List[str]:
        """Get signals from all individual strategies."""
        return [
            self._macd_signal(),
            self._bb_signal(),
            self._ichimoku_signal()
        ]