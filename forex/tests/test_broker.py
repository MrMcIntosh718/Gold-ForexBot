"""Tests for paper broker."""
import os
import numpy as np
import pandas as pd
from forexgoldbot.config import INSTRUMENTS
from forexgoldbot.broker import PaperBroker


def test_market_order_and_close():
    """Test basic market order and take-profit execution."""
    inst = INSTRUMENTS["EUR/USD"]
    b = PaperBroker(inst, 10000.0)
    
    # Open a position
    pos = b.market_order("BUY", 1.0, 1.0, 0.99, 1.02)
    assert pos is not None
    assert len(b.positions) == 1
    
    # Update market - TP should trigger at 1.02
    b.update_market({"High": 1.03, "Low": 0.995, "Close": 1.01})
    
    assert len(b.positions) == 0
    assert len(b.trades) == 1
    assert b.trades[0].close_reason == "TP"


def test_sl_trigger():
    """Test stop-loss execution."""
    inst = INSTRUMENTS["EUR/USD"]
    b = PaperBroker(inst, 10000.0)
    
    # Open position with SL at 0.99
    b.market_order("BUY", 1.0, 1.0, 0.99, 1.02)
    
    # Price drops to trigger SL
    b.update_market({"High": 1.005, "Low": 0.985, "Close": 0.99})
    
    assert len(b.positions) == 0
    assert b.trades[0].close_reason == "SL"


def test_sell_order():
    """Test SELL order execution."""
    inst = INSTRUMENTS["EUR/USD"]
    b = PaperBroker(inst, 10000.0)
    
    # Open a sell position
    pos = b.market_order("SELL", 1.0, 1.0, 1.02, 0.98)
    assert pos is not None
    
    # Price rises to trigger SL (for SELL, SL is above entry)
    b.update_market({"High": 1.03, "Low": 0.995, "Close": 1.01})
    
    assert len(b.positions) == 0
    assert b.trades[0].close_reason == "SL"


def test_invalid_order_size():
    """Test that invalid order sizes are rejected."""
    inst = INSTRUMENTS["EUR/USD"]
    b = PaperBroker(inst, 10000.0)
    
    # Zero units should return None
    pos = b.market_order("BUY", 0.0, 1.0, 0.99, 1.02)
    assert pos is None
    
    # Negative units should return None
    pos = b.market_order("BUY", -1.0, 1.0, 0.99, 1.02)
    assert pos is None


def test_invalid_price_handling():
    """Test handling of invalid prices."""
    inst = INSTRUMENTS["EUR/USD"]
    b = PaperBroker(inst, 10000.0)
    
    # Open valid position
    pos = b.market_order("BUY", 1.0, 1.0, 0.99, 1.02)
    assert len(b.positions) == 1
    
    # Update with invalid high price (NaN)
    b.update_market({"High": float('nan'), "Low": 0.995, "Close": 1.01})
    
    # Position should still be open since we handled NaN gracefully
    assert len(b.positions) == 1


def test_close_all():
    """Test closing all positions at end of day."""
    inst = INSTRUMENTS["EUR/USD"]
    b = PaperBroker(inst, 10000.0)
    
    # Open multiple positions
    b.market_order("BUY", 1.0, 1.0, 0.99, 1.02)
    b.market_order("SELL", 1.0, 1.0, 1.02, 0.98)
    
    assert len(b.positions) == 2
    
    # Close all at end of day
    b.close_all(1.01)
    
    assert len(b.positions) == 0
    assert len(b.trades) == 2


def test_multiple_trades():
    """Test handling multiple trades in sequence."""
    inst = INSTRUMENTS["EUR/USD"]
    b = PaperBroker(inst, 50000.0)  # Larger capital for more trades
    
    # Open and close several positions
    for i in range(5):
        price = 1.0 + i * 0.001
        b.market_order("BUY", 1.0, price, price - 0.01, price + 0.02)
        
        # Close with TP
        b.update_market({
            "High": price + 0.03, 
            "Low": price - 0.005, 
            "Close": price + 0.01
        })
    
    assert len(b.trades) == 5


def test_trade_pnl_calculation():
    """Test that PnL is calculated correctly."""
    inst = INSTRUMENTS["EUR/USD"]
    b = PaperBroker(inst, 10000.0)
    
    # Open BUY at 1.0 with TP at 1.02
    pos = b.market_order("BUY", 1.0, 1.0, 0.99, 1.02)
    
    # Close at TP
    b.update_market({"High": 1.03, "Low": 0.995, "Close": 1.02})
    
    trade = b.trades[0]
    
    # PnL should be positive (profitable)
    assert trade.pnl > 0
    
    # Balance should have increased
    assert b.balance > 10000.0


def test_exit_slippage_always_adverse():
    """Regression test: slippage must always hurt the trader on entry AND exit.

    Verifies that _exec_price() applies slippage as a penalty (worse price)
    regardless of whether it is an entry or exit, and for both BUY and SELL.
    """
    inst = INSTRUMENTS["EUR/USD"]
    b = PaperBroker(inst, 10000.0)

    raw = 1.0
    slip = b._slip
    half = b._spread / 2.0

    # ── BUY entry (BUY side): raw + half + slip (higher, worse) ──
    entry_buy = b._exec_price("BUY", raw)
    assert entry_buy == raw + half + slip

    # ── BUY exit (SELL side): raw - half - slip (lower, worse) ──
    exit_buy = b._exec_price("SELL", raw)
    assert exit_buy == raw - half - slip
    assert exit_buy < raw           # adverse: lower than raw price

    # ── SELL entry (SELL side): raw - half - slip (lower, worse) ──
    entry_sell = b._exec_price("SELL", raw)
    assert entry_sell == raw - half - slip

    # ── SELL exit (BUY side): raw + half + slip (higher, worse) ──
    exit_sell = b._exec_price("BUY", raw)
    assert exit_sell == raw + half + slip
    assert exit_sell > raw          # adverse: higher than raw price

    # ── Full trade confirmation: BUY SL exit is adverse ──
    b2 = PaperBroker(inst, 10000.0)
    b2.market_order("BUY", 1.0, 1.0, 0.99, 1.02)
    b2.update_market({"High": 1.005, "Low": 0.985, "Close": 0.99})
    trade_buy = b2.trades[0]
    # Exit price should be raw SL price minus spread-half minus slippage
    assert trade_buy.exit_price < 0.99  # adverse to trader

    # ── Full trade confirmation: SELL SL exit is adverse ──
    b3 = PaperBroker(inst, 10000.0)
    b3.market_order("SELL", 1.0, 1.0, 1.02, 0.98)
    b3.update_market({"High": 1.03, "Low": 0.995, "Close": 1.01})
    trade_sell = b3.trades[0]
    # Exit price should be raw SL price plus spread-half plus slippage
    assert trade_sell.exit_price > 1.02  # adverse to trader


def test_journal_persistence(tmp_path):
    """Test that trades are persisted to journal (cwd-independent via tmp_path)."""
    import json
    from forexgoldbot.config import BotConfig
    from forexgoldbot.backtest import Backtester

    cfg = BotConfig()
    cfg.START_DATE = "2022-01-01"
    cfg.END_DATE = "2022-01-05"
    journal_path = tmp_path / "trade_journal.jsonl"
    cfg.JOURNAL_PATH = str(journal_path)

    # Create minimal data
    dates = pd.date_range("2022-01-01", periods=100, freq="h")
    rng = np.random.default_rng(42)
    base = 1.0 + np.cumsum(rng.normal(0, 0.0005, 100))
    close = base + rng.normal(0, 0.0005, 100)

    df = pd.DataFrame({
        "Open": base,
        "High": np.maximum(base, close) + 0.0002,
        "Low": np.minimum(base, close) - 0.0002,
        "Close": close
    }, index=dates)

    from forexgoldbot.data import validate_ohlc
    data = validate_ohlc(df)

    bt = Backtester(data, symbol="EUR/USD", config=cfg)
    # Ensure there is a trade to journal even if the strategy always holds.
    pos = bt.broker.market_order("BUY", 1000, close[0], 0.98, 1.02, time=dates[0])
    assert pos is not None
    bt.run("CONSENSUS")

    records = journal_path.read_text(encoding="utf-8").splitlines()
    assert any(json.loads(line)["id"] == pos.id for line in records)
