"""Historical backtester with realistic execution."""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from .config import BotConfig, INSTRUMENTS
from .data import validate_ohlc
from .signals import SignalGenerator
from .risk import RiskManager
from .broker import PaperBroker
from .journal import TradeJournal


class Backtester:
    def __init__(self, data: pd.DataFrame, symbol: str = "EUR/USD", config: BotConfig = None):
        self.data = validate_ohlc(data)
        self.config = config or BotConfig()
        self.config.SYMBOL = symbol
        self.instrument = INSTRUMENTS[symbol]
        self.risk = RiskManager(self.config, self.instrument)
        self.broker = PaperBroker(self.instrument, self.config.CAPITAL)
        self.journal = TradeJournal(self.config.JOURNAL_PATH)
        
        # Calculate warmup period based on indicator requirements
        self.warmup = max(
            self.config.MACD_SLOW, 
            self.config.BB_WINDOW,
            self.config.ICHIMOKU_KIJUN_PERIOD * 2, 
            self.config.ATR_PERIOD
        ) + 5
        
        self.equity_curve: List[float] = []

    def run(self, strategy: str = "CONSENSUS") -> Dict:
        """Run backtest with given strategy."""
        signal_gen = SignalGenerator(self.data, self.config)
        atr_series = signal_gen.ind.atr()

        current_day = None
        for i in range(self.warmup, len(self.data)):
            bar = self.data.iloc[i]
            ts = self.data.index[i]
            day = ts.date() if hasattr(ts, "date") else None
            
            # Reset daily risk limits at day boundary
            if day != current_day:
                self.risk.reset_daily(self.broker.balance)
                current_day = day

            # Trade the completed bar at the next open, before testing that bar's range.
            signal = signal_gen.generate(strategy, i - 1)
            atr = float(atr_series.iloc[i - 1])
            if (signal in ("BUY", "SELL") and not self.risk.daily_loss_exceeded()
                    and np.isfinite(atr) and atr > 0):
                entry_price = float(bar["Open"])

                # Compute SL/TP from ATR
                sl, tp = self.risk.compute_sl_tp_from_atr(
                    signal, entry_price, atr
                )
                
                # Compute position size with risk management
                units, sl, tp = self.risk.compute_position_size(
                    signal, entry_price, sl, self.broker.balance
                )
                
                # Execute order if valid
                if units > 0:
                    self.broker.market_order(signal, units, entry_price, sl, tp, time=ts)

            # Update market conditions (SL/TP checks)
            self.broker.update_market({
                "High": bar["High"], 
                "Low": bar["Low"], 
                "Close": bar["Close"]
            }, time=ts)

            # Track equity curve
            self.equity_curve.append(self.broker.equity)

        # Close all positions at end of period
        last_close = float(self.data["Close"].iloc[-1])
        self.broker.close_all(last_close, time=self.data.index[-1])

        # Record trades to journal
        for t in self.broker.trades:
            self.journal.record({
                "id": t.id, 
                "symbol": t.symbol, 
                "side": t.side, 
                "units": t.units,
                "entry_price": t.entry_price, 
                "exit_price": t.exit_price,
                "stop_loss": t.stop_loss, 
                "take_profit": t.take_profit,
                "pnl": t.pnl, 
                "open_time": str(t.open_time),
                "close_time": str(t.close_time), 
                "close_reason": t.close_reason,
            })

        return self.metrics()

    def metrics(self) -> Dict:
        """Calculate backtest performance metrics."""
        trades = self.broker.trades
        pnls = [t.pnl for t in trades]
        
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        total = sum(pnls)
        
        win_rate = len(wins) / len(pnls) if pnls else 0.0
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
        
        # Calculate max drawdown from equity curve
        curve = np.array(self.equity_curve) if self.equity_curve else np.array([self.config.CAPITAL])
        peak = np.maximum.accumulate(curve)
        dd = (curve - peak) / peak
        max_dd = float(dd.min()) if len(dd) else 0.0
        
        return {
            "total_trades": len(pnls),
            "win_rate": round(win_rate, 4),
            "net_profit": round(total, 2),
            "profit_factor": round(profit_factor, 4) if np.isfinite(profit_factor) else "inf",
            "max_drawdown": round(max_dd, 4),
            "final_balance": round(self.broker.balance, 2),
            "final_equity": round(self.broker.equity, 2),
        }

    def get_equity_curve(self) -> np.ndarray:
        """Return equity curve as numpy array."""
        return np.array(self.equity_curve) if self.equity_curve else np.array([self.config.CAPITAL])