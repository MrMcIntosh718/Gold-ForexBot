"""Integration test for backtester."""
from forexgoldbot.config import BotConfig
from forexgoldbot.data import validate_ohlc
from forexgoldbot.backtest import Backtester
import numpy as np
import pandas as pd


def make_data(n=300, base_price=1.0):
    """Create synthetic OHLC data."""
    dates = pd.date_range("2022-01-01", periods=n, freq="h")
    rng = np.random.default_rng(1)
    
    if base_price == 1800:  # XAU/USD
        noise = 0.5
    else:  # EUR/USD
        noise = 0.0005
        
    base = base_price + np.cumsum(rng.normal(0, noise, n))
    open_ = base
    close = base + rng.normal(0, noise, n)
    
    if base_price == 1800:
        high_noise = 0.3
        low_noise = 0.3
    else:
        high_noise = 0.0002
        low_noise = 0.0002
        
    high = np.maximum(open_, close) + np.abs(rng.normal(0, high_noise, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, low_noise, n))
    
    df = pd.DataFrame({
        "Open": open_, 
        "High": high, 
        "Low": low, 
        "Close": close
    }, index=dates)
    
    return validate_ohlc(df)


def test_backtest_runs():
    """Test that backtest executes and returns metrics."""
    cfg = BotConfig()
    cfg.START_DATE = "2022-01-01"
    cfg.END_DATE = "2022-01-15"
    data = make_data(300)
    
    bt = Backtester(data, symbol="EUR/USD", config=cfg)
    res = bt.run("CONSENSUS")
    
    # Verify all expected metrics exist
    assert "total_trades" in res
    assert "win_rate" in res
    assert "max_drawdown" in res
    assert "net_profit" in res
    assert "profit_factor" in res
    
    # Capital should not be negative
    assert res["final_balance"] > 0


def test_backtest_xau():
    """Test backtest with XAU/USD (Gold)."""
    cfg = BotConfig()
    dates = pd.date_range("2022-01-01", periods=300, freq="h")
    rng = np.random.default_rng(2)
    
    base = 1800.0 + np.cumsum(rng.normal(0, 0.5, 300))
    open_ = base
    close = base + rng.normal(0, 0.5, 300)
    high = np.maximum(open_, close) + 0.3
    low = np.minimum(open_, close) - 0.3
    
    df = pd.DataFrame({
        "Open": open_, 
        "High": high, 
        "Low": low, 
        "Close": close
    }, index=dates)
    
    data = validate_ohlc(df)
    bt = Backtester(data, symbol="XAU/USD", config=cfg)
    res = bt.run("CONSENSUS")
    
    assert res["final_balance"] > 0


def test_backtest_equity_curve():
    """Test that equity curve is tracked."""
    cfg = BotConfig()
    cfg.START_DATE = "2022-01-01"
    cfg.END_DATE = "2022-01-15"
    data = make_data(300)
    
    bt = Backtester(data, symbol="EUR/USD", config=cfg)
    res = bt.run("CONSENSUS")
    
    # Equity curve should have entries
    assert len(bt.equity_curve) > 0


def test_backtest_different_strategies():
    """Test all available strategies."""
    cfg = BotConfig()
    cfg.START_DATE = "2022-01-01"
    cfg.END_DATE = "2022-01-15"
    data = make_data(300)
    
    bt = Backtester(data, symbol="EUR/USD", config=cfg)
    
    strategies = ["MACD_CROSSOVER", "BB_REVERSION", "ICHIMOKU_TREND", "CONSENSUS"]
    
    for strategy in strategies:
        res = bt.run(strategy)
        assert "total_trades" in res
        assert res["final_balance"] > 0


def test_backtest_metrics_completeness():
    """Test that all metrics are properly calculated."""
    cfg = BotConfig()
    cfg.START_DATE = "2022-01-01"
    cfg.END_DATE = "2022-01-15"
    data = make_data(300)
    
    bt = Backtester(data, symbol="EUR/USD", config=cfg)
    res = bt.run("CONSENSUS")
    
    # Check metric types and ranges
    assert isinstance(res["total_trades"], int)
    assert 0 <= res["win_rate"] <= 1.0
    assert isinstance(res["net_profit"], (int, float))
    assert isinstance(res["max_drawdown"], float)
    assert -1.0 < res["max_drawdown"] <= 0.0  # Drawdown is negative or zero
    assert isinstance(res["final_balance"], (int, float))