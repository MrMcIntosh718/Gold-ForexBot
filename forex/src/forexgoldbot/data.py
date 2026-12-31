"""OHLC data validation."""
import pandas as pd
import numpy as np


REQUIRED_COLUMNS = ["Open", "High", "Low", "Close"]


def validate_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate and clean OHLC (Open, High, Low, Close) price data.
    
    Performs the following checks:
    - Ensures DataFrame is not empty
    - Verifies all required columns exist
    - Checks for NaN values in any column
    - Validates that all prices are finite numbers
    - Ensures High >= Low for each bar
    - Ensures High >= Open and High >= Close (high must be maximum)
    - Ensures Low <= Open and Low <= Close (low must be minimum)
    - Verifies all prices are positive
    
    Args:
        df: DataFrame with OHLC columns
        
    Returns:
        Validated DataFrame copy
        
    Raises:
        ValueError: If any validation check fails
    """
    # Check for empty DataFrame
    if df is None or df.empty:
        raise ValueError("Input DataFrame is empty.")
    
    # Check required columns exist
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    # Create a copy to avoid modifying original data
    df = df.copy()
    
    # Validate each column
    for col in REQUIRED_COLUMNS:
        # Check for NaN values
        if df[col].isna().any():
            raise ValueError(f"Column '{col}' contains NaN values.")
        
        # Check for non-finite values (inf, -inf)
        if not np.isfinite(df[col]).all():
            raise ValueError(f"Column '{col}' contains non-finite values.")
    
    # Validate OHLC relationships
    if (df["High"] < df["Low"]).any():
        raise ValueError("High < Low detected in some bars.")
        
    if (df["High"] < df["Open"]).any() or (df["High"] < df["Close"]).any():
        raise ValueError("High below Open/Close detected in some bars.")
        
    if (df["Low"] > df["Open"]).any() or (df["Low"] > df["Close"]).any():
        raise ValueError("Low above Open/Close detected in some bars.")
    
    # Check all prices are positive
    if (df[REQUIRED_COLUMNS] <= 0).any().any():
        raise ValueError("Non-positive prices detected.")
        
    return df