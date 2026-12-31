"""Tests for OHLC validation."""
import numpy as np
import pandas as pd
import pytest
from forexgoldbot.data import validate_ohlc


def make_df():
    """Create a valid DataFrame with 10 hours of data."""
    dates = pd.date_range("2022-01-01", periods=10, freq="h")
    df = pd.DataFrame({
        "Open": np.ones(10),
        "High": np.ones(10) + 0.1,
        "Low": np.ones(10) - 0.1,
        "Close": np.ones(10),
    }, index=dates)
    return df


def test_valid_data_passes():
    """Test that valid data passes validation."""
    df = make_df()
    out = validate_ohlc(df)
    
    assert list(out.columns) == ["Open", "High", "Low", "Close"]
    assert len(out) == 10


def test_empty_raises():
    """Test that empty DataFrame raises ValueError."""
    with pytest.raises(ValueError, match="empty"):
        validate_ohlc(pd.DataFrame())


def test_high_low_inversion_raises():
    """Test that High < Low raises ValueError."""
    df = make_df()
    df.loc[df.index[0], "High"] = 0.5
    
    with pytest.raises(ValueError, match="High < Low"):
        validate_ohlc(df)


def test_nan_raises():
    """Test that NaN values raise ValueError."""
    df = make_df()
    df.loc[df.index[0], "Close"] = np.nan
    
    with pytest.raises(ValueError, match="NaN"):
        validate_ohlc(df)


def test_nonpositive_raises():
    """Test that non-positive prices raise ValueError."""
    df = make_df()
    df.loc[df.index[0], "Close"] = 0
    df.loc[df.index[0], "Low"] = -0.1
    
    with pytest.raises(ValueError, match="Non-positive"):
        validate_ohlc(df)


def test_high_below_open_raises():
    """Test that High < Open raises ValueError."""
    df = make_df()
    df.loc[df.index[0], "High"] = 0.95  # Below Open
    
    with pytest.raises(ValueError, match="High below"):
        validate_ohlc(df)


def test_high_below_close_raises():
    """Test that High < Close raises ValueError."""
    df = make_df()
    df.loc[df.index[0], "High"] = 0.95  # Below Close
    
    with pytest.raises(ValueError, match="High below"):
        validate_ohlc(df)


def test_low_above_open_raises():
    """Test that Low > Open raises ValueError."""
    df = make_df()
    df.loc[df.index[0], "Low"] = 1.1  # Above Open
    
    with pytest.raises(ValueError, match="Low above"):
        validate_ohlc(df)


def test_low_above_close_raises():
    """Test that Low > Close raises ValueError."""
    df = make_df()
    df.loc[df.index[0], "Low"] = 1.1  # Above Close
    
    with pytest.raises(ValueError, match="Low above"):
        validate_ohlc(df)


def test_missing_columns_raises():
    """Test that missing columns raise ValueError."""
    dates = pd.date_range("2022-01-01", periods=10, freq="h")
    df = pd.DataFrame({
        "Open": np.ones(10),
        "Close": np.ones(10),  # Missing High and Low
    }, index=dates)
    
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_ohlc(df)


def test_inf_values_raises():
    """Test that infinite values raise ValueError."""
    df = make_df()
    df.loc[df.index[0], "Close"] = np.inf
    
    with pytest.raises(ValueError, match="non-finite"):
        validate_ohlc(df)


def test_negative_price_raises():
    """Test that negative prices raise ValueError."""
    df = make_df()
    df.loc[df.index[0], "Open"] = -1.0
    df.loc[df.index[0], "Low"] = -1.1
    
    with pytest.raises(ValueError, match="Non-positive"):
        validate_ohlc(df)


def test_validation_returns_copy():
    """Test that validation returns a copy, not the original."""
    df = make_df()
    out = validate_ohlc(df)
    
    # Modify original
    df.loc[df.index[0], "Close"] = np.nan
    
    # Output should be unchanged
    assert not pd.isna(out.iloc[0]["Close"])


def test_all_prices_positive():
    """Test that all prices must be positive."""
    dates = pd.date_range("2022-01-01", periods=5, freq="h")
    
    # All zeros should fail
    df = pd.DataFrame({
        "Open": np.zeros(5),
        "High": np.ones(5) * 0.1,
        "Low": -np.ones(5) * 0.1,
        "Close": np.zeros(5),
    }, index=dates)
    
    with pytest.raises(ValueError, match="Non-positive"):
        validate_ohlc(df)