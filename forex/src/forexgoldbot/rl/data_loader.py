"""Data loader for RL training: Dukascopy CSV + feature engineering.

Loads real forex data (not random walk) from CSV files.
Supports:
- Dukascopy format (timestamp, bid, ask, last)
- OHLCV format (timestamp, open, high, low, close, volume)

Feature engineering:
- Stationary features (log returns, ATR, RSI, distance to EMAs)
- Session sin/cos time features (hour-aware)
- Spread/ATR ratio for liquidity awareness

Paper / research only. No broker wiring, no orders.
"""

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def load_dukascopy_csv(
    csv_path: str,
    instrument: str = "EURUSD",
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """Load Dukascopy CSV file and return OHLCV DataFrame.

    Args:
        csv_path: Path to Dukascopy CSV file.
        instrument: Clean symbol name (e.g., "EURUSD").
        start: Optional start date filter (YYYY-MM-DD).
        end: Optional end date filter (YYYY-MM-DD).

    Returns:
        DataFrame with columns: timestamp, open, high, low, close, volume.
    """
    df = pd.read_csv(csv_path, skiprows=1)  # Skip header line

    # Parse columns (Dukascopy format varies; handle common variants)
    cols = df.columns.tolist()
    if len(cols) >= 6:
        # Standard: Date, Bid, Ask, Last, Volume, Bid_Size, Ask_Size
        df = df.iloc[:, :6]
        df.columns = ["timestamp", "open", "high", "low", "close", "volume"]
    else:
        # Minimal: Date, Bid, Ask, Last
        df = df.iloc[:, :4]
        df.columns = ["timestamp", "open", "high", "low", "close"]
        df["volume"] = 0

    # Parse timestamp (Dukascopy format: YYYY.MM.DD HH:MM:SS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y.%m.%d %H:%M:%S")
    df["timestamp"] = df["timestamp"].dt.tz_localize("UTC")

    # Calculate spread from bid/ask (if available)
    if "high" in df.columns and "low" in df.columns:
        # Already OHLCV
        pass
    else:
        df["high"] = df["open"]  # Fallback: no OHLC in minimal format
        df["low"] = df["open"]

    # Filter by date range if specified
    if start:
        df = df[df["timestamp"] >= pd.Timestamp(start, tz="UTC")]
    if end:
        df = df[df["timestamp"] <= pd.Timestamp(end, tz="UTC")]

    df = df.reset_index(drop=True)
    return df


def load_ohlcv_csv(
    csv_path: str,
    symbol: str = "EURUSD",
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """Load generic OHLCV CSV file.

    Args:
        csv_path: Path to CSV file.
        symbol: Clean symbol name.
        start: Optional start date filter.
        end: Optional end date filter.

    Returns:
        DataFrame with columns: timestamp, open, high, low, close, volume, spread.
    """
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Normalize column names
    col_map = {}
    for col in df.columns:
        col_lower = col.lower()
        if "time" in col_lower or "date" in col_lower:
            col_map[col] = "timestamp"
        elif col_lower == "open":
            col_map[col] = "open"
        elif col_lower == "high":
            col_map[col] = "high"
        elif col_lower == "low":
            col_map[col] = "low"
        elif col_lower == "close":
            col_map[col] = "close"
        elif col_lower == "volume":
            col_map[col] = "volume"

    df = df.rename(columns=col_map)
    df = df.dropna(subset=["open", "high", "low", "close"])

    # Calculate spread if not present
    if "spread" not in df.columns:
        df["spread"] = (df["high"] - df["low"]) * 0.01  # Approximate

    if start:
        df = df[df["timestamp"] >= pd.Timestamp(start)]
    if end:
        df = df[df["timestamp"] <= pd.Timestamp(end)]

    df = df.reset_index(drop=True)
    return df


def build_stationary_features(
    df: pd.DataFrame,
    spread_col: str = "spread",
) -> np.ndarray:
    """Build stationary feature array from OHLCV DataFrame.

    Features (all stationary, never raw price):
    1. Log return (t-1 to t)
    2. ATR(14) / price (normalized volatility)
    3. Distance to EMA50 / ATR (trend position)
    4. Distance to EMA200 / ATR (long-term trend)
    5. RSI centered (momentum)
    6. Spread / ATR (liquidity awareness)
    7. Session sin(time) (time of day awareness)
    8. Session cos(time) (time of day awareness)

    Args:
        df: DataFrame with OHLCV columns + spread.
        spread_col: Column name for spread values.

    Returns:
        np.ndarray of shape (N, 8) float32.
    """
    close = df["close"].values.astype(np.float64)
    high = df["high"].values.astype(np.float64)
    low = df["low"].values.astype(np.float64)
    open_ = df["open"].values.astype(np.float64)
    spread = df[spread_col].values.astype(np.float64) if spread_col in df.columns else close * 0.00012

    n = len(close)
    features = np.zeros((n, 8), dtype=np.float32)

    # 1. Log return
    features[1:, 0] = np.log(close[1:] / close[:-1])

    # 2. ATR(14) / price
    tr = np.zeros(n)
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], high[i] - close[i - 1], low[i] - close[i - 1])
    atr = np.zeros(n)
    for i in range(14, n):
        atr[i] = np.mean(tr[i - 14 : i])
    atr[14:] = atr[14:]  # Already computed
    # Fill early values
    for i in range(1, 14):
        atr[i] = np.mean(tr[:i]) if i > 0 else 0.0
    features[1:, 1] = atr[1:] / close[1:]

    # 3. Distance to EMA50 / ATR
    ema50 = np.zeros(n)
    span = 50
    alpha = 2.0 / (span + 1)
    ema50[0] = close[0]
    for i in range(1, n):
        ema50[i] = alpha * close[i] + (1 - alpha) * ema50[i - 1]
    for i in range(50, n):
        features[i, 2] = (close[i] - ema50[i]) / (atr[i] + 1e-8)

    # 4. Distance to EMA200 / ATR
    ema200 = np.zeros(n)
    span = 200
    alpha = 2.0 / (span + 1)
    ema200[0] = close[0]
    for i in range(1, n):
        ema200[i] = alpha * close[i] + (1 - alpha) * ema200[i - 1]
    for i in range(200, n):
        features[i, 3] = (close[i] - ema200[i]) / (atr[i] + 1e-8)

    # 5. RSI centered (momentum)
    delta = np.diff(close)
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)

    rsi = np.zeros(n)
    avg_gain = np.zeros(n)
    avg_loss = np.zeros(n)

    for i in range(14, n):
        if i == 14:
            avg_gain[i] = np.mean(gain[:i])
            avg_loss[i] = np.mean(loss[:i])
        else:
            avg_gain[i] = (avg_gain[i - 1] * 13 + gain[i - 1]) / 14
            avg_loss[i] = (avg_loss[i - 1] * 13 + loss[i - 1]) / 14

        rs = avg_gain[i] / (avg_loss[i] + 1e-8)
        rsi[i] = 100 - (100 / (1 + rs))

    features[14:, 4] = (rsi[14:] - 50.0) / 100.0  # Centered RSI

    # 6. Spread / ATR (liquidity)
    for i in range(14, n):
        features[i, 5] = spread[i] / (atr[i] + 1e-8)

    # 7-8. Session sin/cos (time of day awareness)
    for i in range(n):
        hour = df["timestamp"].iloc[i].hour + df["timestamp"].iloc[i].minute / 60.0
        features[i, 6] = np.sin(2 * np.pi * hour / 24)  # sin(session_time)
        features[i, 7] = np.cos(2 * np.pi * hour / 24)  # cos(session_time)

    return features


def load_and_prepare(
    csv_path: str,
    instrument: str = "EURUSD",
    start: Optional[str] = None,
    end: Optional[str] = None,
    spread_col: str = "spread",
) -> tuple:
    """Load data and build features for RL training.

    Args:
        csv_path: Path to CSV file.
        instrument: Clean symbol name.
        start: Optional start date filter.
        end: Optional end date filter.
        spread_col: Column name for spread values.

    Returns:
        Tuple of (features, prices, spreads) arrays.
    """
    # Try Dukascopy format first, fall back to generic OHLCV
    try:
        df = load_dukascopy_csv(csv_path, instrument, start, end)
    except Exception:
        df = load_ohlcv_csv(csv_path, instrument, start, end)

    # Build features
    features = build_stationary_features(df, spread_col)
    prices = df["close"].values.astype(np.float64)
    spreads = df[spread_col].values.astype(np.float64) if spread_col in df.columns else prices * 0.00012

    return features, prices, spreads
