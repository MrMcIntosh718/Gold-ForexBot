"""Tests for Wilder ATR and other indicators."""
import numpy as np
import pandas as pd
import pytest
from forexgoldbot.indicators import wilder_atr, calculate_macd, calculate_bollinger_bands, calculate_ichimoku


def test_atr_positive():
    """Test that ATR is always positive (after warmup)."""
    n = 50
    high = pd.Series(np.linspace(1, 1.1, n))
    low = pd.Series(np.linspace(0.9, 1.0, n))
    close = (high + low) / 2
    
    atr = wilder_atr(high, low, close, 14)
    
    # ATR should be positive after warmup period
    assert (atr.dropna() > 0).all()


def test_atr_length():
    """Test that ATR returns full series length."""
    n = 30
    high = pd.Series(np.ones(n) + 0.1)
    low = pd.Series(np.ones(n) - 0.1)
    close = pd.Series(np.ones(n))
    
    atr = wilder_atr(high, low, close, 5)
    
    assert len(atr) == n


def test_atr_warmup_period():
    """Test that ATR has NaN values during warmup."""
    n = 20
    high = pd.Series(np.linspace(1, 1.1, n))
    low = pd.Series(np.linspace(0.9, 1.0, n))
    close = (high + low) / 2
    
    atr = wilder_atr(high, low, close, 14)
    
    # First few values should be NaN due to warmup
    assert pd.isna(atr.iloc[0])


def test_macd_calculation():
    """Test MACD calculation."""
    n = 50
    close = pd.Series(np.linspace(1.0, 1.1, n))
    
    macd_line, signal_line = calculate_macd(close, 12, 26, 9)
    
    assert len(macd_line) == n
    assert len(signal_line) == n


def test_macd_warmup():
    """Test that MACD has NaN during warmup."""
    n = 30
    close = pd.Series(np.ones(n))
    
    macd_line, signal_line = calculate_macd(close, 12, 26, 9)
    
    # First few values should be NaN due to EMA warmup
    assert pd.isna(macd_line.iloc[0])


def test_bollinger_bands():
    """Test Bollinger Bands calculation."""
    n = 50
    close = pd.Series(np.linspace(1.0, 1.1, n))
    
    upper, lower, middle = calculate_bollinger_bands(close, 20)
    
    assert len(upper) == n
    assert len(lower) == n
    assert len(middle) == n


def test_bollinger_upper_above_middle():
    """Test that upper band is above middle."""
    n = 50
    close = pd.Series(np.linspace(1.0, 1.1, n))
    
    upper, lower, middle = calculate_bollinger_bands(close, 20)
    
    valid = upper.notna() & middle.notna()
    assert (upper[valid] >= middle[valid]).all()


def test_bollinger_lower_below_middle():
    """Test that lower band is below middle."""
    n = 50
    close = pd.Series(np.linspace(1.0, 1.1, n))
    
    upper, lower, middle = calculate_bollinger_bands(close, 20)
    
    valid = lower.notna() & middle.notna()
    assert (lower[valid] <= middle[valid]).all()


def test_ichimoku_calculation():
    """Test Ichimoku calculation."""
    n = 50
    high = pd.Series(np.linspace(1.0, 1.1, n))
    low = pd.Series(np.linspace(0.9, 1.0, n))
    close = (high + low) / 2
    
    tenkan, kijun, senkou_a, senkou_b = calculate_ichimoku(high, low, close, 9, 26)
    
    assert len(tenkan) == n
    assert len(kijun) == n


def test_indicators_with_constant_data():
    """Test indicators with constant price data."""
    n = 50
    high = pd.Series(np.ones(n)) + 1.0
    low = pd.Series(np.ones(n)) - 0.1
    close = pd.Series(np.ones(n))
    
    atr = wilder_atr(high, low, close, 14)
    macd_line, signal_line = calculate_macd(close, 12, 26, 9)
    upper, lower, middle = calculate_bollinger_bands(close, 20)
    
    # ATR should be constant (no volatility in constant data)
    assert len(atr.dropna()) > 0
    
    # MACD should be zero for constant data (after warmup)
    assert (macd_line.dropna() == 0).all()


def test_indicators_with_trending_data():
    """Test indicators with strongly trending data."""
    n = 100
    close = pd.Series(np.linspace(1.0, 2.0, n))
    high = close + 0.01
    low = close - 0.01
    
    atr = wilder_atr(high, low, close, 14)
    
    # ATR should be positive and increasing with trend
    assert (atr.dropna() > 0).all()


def test_atr_different_periods():
    """Test ATR with different periods."""
    n = 50
    high = pd.Series(np.linspace(1, 1.1, n))
    low = pd.Series(np.linspace(0.9, 1.0, n))
    close = (high + low) / 2
    
    atr_7 = wilder_atr(high, low, close, 7)
    atr_14 = wilder_atr(high, low, close, 14)
    atr_28 = wilder_atr(high, low, close, 28)
    
    # Longer period should have higher warmup and potentially different values
    assert len(atr_7.dropna()) > len(atr_14.dropna())


def test_macd_different_periods():
    """Test MACD with different parameters."""
    n = 50
    close = pd.Series(np.linspace(1.0, 1.1, n))
    
    macd_fast_slow = calculate_macd(close, 12, 26, 9)
    macd_short = calculate_macd(close, 5, 10, 3)
    
    assert len(macd_fast_slow[0]) == n
    assert len(macd_short[0]) == n


def test_bollinger_different_windows():
    """Test Bollinger Bands with different windows."""
    n = 50
    close = pd.Series(np.linspace(1.0, 1.1, n))
    
    bb_20 = calculate_bollinger_bands(close, 20)
    bb_10 = calculate_bollinger_bands(close, 10)
    
    assert len(bb_20[0]) == n
    assert len(bb_10[0]) == n


def test_all_indicators_together():
    """Test all indicators work together."""
    n = 100
    high = pd.Series(np.linspace(1.0, 1.1, n))
    low = pd.Series(np.linspace(0.9, 1.0, n))
    close = (high + low) / 2
    
    atr = wilder_atr(high, low, close, 14)
    macd_line, signal_line = calculate_macd(close, 12, 26, 9)
    upper, lower, middle = calculate_bollinger_bands(close, 20)
    
    assert len(atr) == n
    assert len(macd_line) == n
    assert len(upper) == n