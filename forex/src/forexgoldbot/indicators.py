"""Technical indicators, including Wilder's ATR."""
import pandas as pd
import numpy as np
from typing import Tuple


def wilder_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """
    Calculate Wilder's Average True Range (ATR).
    
    Args:
        high: High price series
        low: Low price series  
        close: Close price series
        period: ATR calculation period (default 14)
    
    Returns:
        ATR series with full history including warmup period
    """
    # True Range components
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    
    # Take maximum of TR components
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    
    # Exponential weighted moving average with Wilder's smoothing
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return atr


def calculate_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """
    Calculate MACD (Moving Average Convergence Divergence).
    
    Args:
        close: Close price series
        fast: Fast EMA period (default 12)
        slow: Slow EMA period (default 26)
        signal: Signal line EMA period (default 9)
    
    Returns:
        Tuple of (MACD line, Signal line) series
    """
    ema_fast = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    
    return macd_line, signal_line


def calculate_bollinger_bands(close: pd.Series, window: int = 20, num_std: float = 2.0):
    """
    Calculate Bollinger Bands.
    
    Args:
        close: Close price series
        window: Rolling window for mean/std (default 20)
        num_std: Number of standard deviations (default 2.0)
    
    Returns:
        Tuple of (upper_band, lower_band, middle_band) series
    """
    rolling_mean = close.rolling(window=window).mean()
    rolling_std = close.rolling(window=window).std()
    upper = rolling_mean + rolling_std * num_std
    lower = rolling_mean - rolling_std * num_std
    
    return upper, lower, rolling_mean


def calculate_ichimoku(high: pd.Series, low: pd.Series, close: pd.Series, 
                       tenkan: int = 9, kijun: int = 26):
    """
    Calculate Ichimoku Cloud components.
    
    Args:
        high: High price series
        low: Low price series
        close: Close price series (used for reference)
        tenkan: Tenkan-sen (Conversion Line) period (default 9)
        kijun: Kijun-sen (Base Line) period (default 26)
    
    Returns:
        Tuple of (tenkan_line, kijun_line, senkou_a, senkou_b) series
    """
    # Tenkan-sen: Conversion line (average of highest low and lowest high)
    tenkan_line = (high.rolling(tenkan).max() + low.rolling(tenkan).min()) / 2
    
    # Kijun-sen: Base line
    kijun_line = (high.rolling(kijun).max() + low.rolling(kijun).min()) / 2
    
    # Senkou Span A: Shifted forward by Kijun period
    senkou_a = ((tenkan_line + kijun_line) / 2).shift(kijun)
    
    # Senkou Span B: Higher-period cloud boundary, shifted forward
    senkou_b = ((high.rolling(kijun * 2).max() + low.rolling(kijun * 2).min()) / 2).shift(kijun)
    
    return tenkan_line, kijun_line, senkou_a, senkou_b


class IndicatorEngine:
    """Encapsulates technical indicator calculations."""
    
    def __init__(self, data: pd.DataFrame, config):
        self.data = data
        self.config = config

    def atr(self, period: int = None) -> pd.Series:
        """Calculate Average True Range using Wilder's method."""
        if period is None:
            period = self.config.ATR_PERIOD
        return wilder_atr(
            self.data["High"], 
            self.data["Low"], 
            self.data["Close"], 
            period
        )

    def macd(self) -> Tuple[pd.Series, pd.Series]:
        """Calculate MACD and signal line."""
        return calculate_macd(
            self.data["Close"], 
            self.config.MACD_FAST,
            self.config.MACD_SLOW,
            self.config.MACD_SIGNAL
        )

    def bollinger(self) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Calculate Bollinger Bands."""
        return calculate_bollinger_bands(
            self.data["Close"], 
            self.config.BB_WINDOW
        )

    def ichimoku(self) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        """Calculate Ichimoku Cloud components."""
        return calculate_ichimoku(
            self.data["High"], 
            self.data["Low"], 
            self.data["Close"],
            self.config.ICHIMOKU_TENKAN_PERIOD,
            self.config.ICHIMOKU_KIJUN_PERIOD
        )

    def get_all_indicators(self) -> dict:
        """Get all indicators at once for efficiency."""
        return {
            "atr": self.atr(),
            "macd": self.macd(),
            "bollinger": self.bollinger(),
            "ichimoku": self.ichimoku()
        }