"""Tests for risk management."""
import numpy as np
import pytest
from forexgoldbot.config import BotConfig, INSTRUMENTS
from forexgoldbot.risk import RiskManager


def test_position_size_positive():
    """Test that position size is positive with valid inputs."""
    cfg = BotConfig()
    inst = INSTRUMENTS["EUR/USD"]
    rm = RiskManager(cfg, inst)
    
    units, sl, tp = rm.compute_position_size("BUY", 1.0, 0.98, 10000.0)
    
    assert units > 0
    assert sl == 0.98
    assert tp > 1.0


def test_daily_loss_blocks():
    """Test that daily loss limit blocks new positions."""
    cfg = BotConfig()
    inst = INSTRUMENTS["EUR/USD"]
    rm = RiskManager(cfg, inst)
    
    # Simulate large losses exceeding the limit (3% of capital)
    rm.daily_pnl = -10000 * 0.05  # exceeds 3%
    
    units, sl, tp = rm.compute_position_size("BUY", 1.0, 0.98, 10000.0)
    
    assert units == 0.0


def test_units_capped():
    """Test that position size is capped by instrument max."""
    cfg = BotConfig()
    inst = INSTRUMENTS["EUR/USD"]
    rm = RiskManager(cfg, inst)
    
    # Tiny SL -> huge raw units, should be capped
    units, sl, tp = rm.compute_position_size("BUY", 1.0, 0.9999, 10000.0)
    
    assert units <= inst.max_units


def test_xau_units():
    """Test position sizing for XAU/USD."""
    cfg = BotConfig()
    inst = INSTRUMENTS["XAU/USD"]
    rm = RiskManager(cfg, inst)
    
    units, sl, tp = rm.compute_position_size("BUY", 1800.0, 1790.0, 10000.0)
    
    assert units > 0
    assert units <= inst.max_units


def test_invalid_signal():
    """Test that invalid signal returns zeros."""
    cfg = BotConfig()
    inst = INSTRUMENTS["EUR/USD"]
    rm = RiskManager(cfg, inst)
    
    units, sl, tp = rm.compute_position_size("HOLD", 1.0, 0.98, 10000.0)
    
    assert units == 0.0


def test_invalid_entry_price():
    """Test handling of invalid entry price."""
    cfg = BotConfig()
    inst = INSTRUMENTS["EUR/USD"]
    rm = RiskManager(cfg, inst)
    
    # NaN entry price should return zeros
    units, sl, tp = rm.compute_position_size("BUY", np.nan, 0.98, 10000.0)
    
    assert units == 0.0


def test_invalid_stop_loss():
    """Test handling of invalid stop loss."""
    cfg = BotConfig()
    inst = INSTRUMENTS["EUR/USD"]
    rm = RiskManager(cfg, inst)
    
    # Stop loss above entry for BUY should be handled
    units, sl, tp = rm.compute_position_size("BUY", 1.0, 1.05, 10000.0)
    
    # Should still calculate but with very small position due to tiny risk distance
    assert units >= 0


def test_compute_sl_tp_from_atr():
    """Test SL/TP calculation from ATR."""
    cfg = BotConfig()
    inst = INSTRUMENTS["EUR/USD"]
    rm = RiskManager(cfg, inst)
    
    sl, tp = rm.compute_sl_tp_from_atr("BUY", 1.0, 0.01)
    
    # SL should be below entry for BUY
    assert sl < 1.0
    
    # TP should be above entry for BUY
    assert tp > 1.0


def test_compute_sl_tp_sell():
    """Test SL/TP calculation for SELL."""
    cfg = BotConfig()
    inst = INSTRUMENTS["EUR/USD"]
    rm = RiskManager(cfg, inst)
    
    sl, tp = rm.compute_sl_tp_from_atr("SELL", 1.0, 0.01)
    
    # SL should be above entry for SELL
    assert sl > 1.0
    
    # TP should be below entry for SELL
    assert tp < 1.0


def test_compute_sl_tp_invalid_signal():
    """Test that invalid signal returns NaN."""
    cfg = BotConfig()
    inst = INSTRUMENTS["EUR/USD"]
    rm = RiskManager(cfg, inst)
    
    sl, tp = rm.compute_sl_tp_from_atr("HOLD", 1.0, 0.01)
    
    assert np.isnan(sl)


def test_compute_sl_tp_zero_atr():
    """Test that zero ATR returns NaN."""
    cfg = BotConfig()
    inst = INSTRUMENTS["EUR/USD"]
    rm = RiskManager(cfg, inst)
    
    sl, tp = rm.compute_sl_tp_from_atr("BUY", 1.0, 0.0)
    
    assert np.isnan(sl)


def test_compute_sl_tp_negative_atr():
    """Test that negative ATR returns NaN."""
    cfg = BotConfig()
    inst = INSTRUMENTS["EUR/USD"]
    rm = RiskManager(cfg, inst)
    
    sl, tp = rm.compute_sl_tp_from_atr("BUY", 1.0, -0.01)
    
    assert np.isnan(sl)


def test_compute_sl_tp_nan_atr():
    """Test that NaN ATR returns NaN."""
    cfg = BotConfig()
    inst = INSTRUMENTS["EUR/USD"]
    rm = RiskManager(cfg, inst)
    
    sl, tp = rm.compute_sl_tp_from_atr("BUY", 1.0, np.nan)
    
    assert np.isnan(sl)


def test_reset_daily():
    """Test daily reset functionality."""
    cfg = BotConfig()
    inst = INSTRUMENTS["EUR/USD"]
    rm = RiskManager(cfg, inst)
    
    # Set up some PnL
    rm.daily_pnl = -100.0
    
    # Reset with new capital
    rm.reset_daily(20000.0)
    
    assert rm.daily_pnl == 0.0
    assert rm.daily_start_capital == 20000.0


def test_reset_daily_invalid_capital():
    """Test that invalid capital raises ValueError."""
    cfg = BotConfig()
    inst = INSTRUMENTS["EUR/USD"]
    rm = RiskManager(cfg, inst)
    
    with pytest.raises(ValueError):
        rm.reset_daily(np.nan)


def test_compute_sl_tp_different_mults():
    """Test SL/TP with different multiplier values."""
    cfg = BotConfig()
    inst = INSTRUMENTS["EUR/USD"]
    rm = RiskManager(cfg, inst)
    
    sl1, tp1 = rm.compute_sl_tp_from_atr("BUY", 1.0, 0.01, sl_mult=2.0, tp_mult=4.0)
    sl2, tp2 = rm.compute_sl_tp_from_atr("BUY", 1.0, 0.01, sl_mult=1.5, tp_mult=3.0)
    
    # Different multipliers should give different SL/TP distances
    assert abs(sl1 - sl2) > 0


def test_compute_position_size_with_different_capitals():
    """Test position sizing with different capital levels."""
    cfg = BotConfig()
    inst = INSTRUMENTS["EUR/USD"]
    rm = RiskManager(cfg, inst)
    
    units_small, _, _ = rm.compute_position_size("BUY", 1.0, 0.98, 1000.0)
    units_large, _, _ = rm.compute_position_size("BUY", 1.0, 0.98, 100000.0)
    
    # Larger capital should allow larger positions (up to max_units cap)
    assert units_small <= units_large


def test_compute_sl_tp_invalid_mults():
    """Test that invalid multipliers return NaN."""
    cfg = BotConfig()
    inst = INSTRUMENTS["EUR/USD"]
    rm = RiskManager(cfg, inst)
    
    sl, tp = rm.compute_sl_tp_from_atr("BUY", 1.0, 0.01, sl_mult=-1.0, tp_mult=3.0)
    
    assert np.isnan(sl)