"""Live trading loop for MetaTrader 5 (MT5) Forex trading."""
import time
import logging
import pandas as pd
from typing import Optional

from .config import BotConfig, INSTRUMENTS, MT5Config
from .broker_mt5 import MT5Broker
from .indicators import IndicatorEngine
from .signals import SignalGenerator
from .risk import RiskManager
from .journal import TradeJournal

logger = logging.getLogger(__name__)


class LiveTrader:
    """
    Live trading engine connected to MetaTrader 5.

    This class manages the continuous trading loop:
    1. Fetch fresh OHLC data from MT5
    2. Update market conditions (SL/TP checks)
    3. Generate trading signals
    4. Execute orders with risk management
    5. Log completed trades

    Usage:
        trader = LiveTrader(symbol="EUR/USD", strategy="CONSENSUS")
        trader.start()
        # ... run for a while ...
        trader.stop()
    """

    def __init__(
            self,
            symbol: str = "EUR/USD",
            strategy: str = "CONSENSUS",
            timeframe: int = 21,  # MT5_TIMEFRAME_H1
            loop_interval_s: float = 60.0,
            max_hours: int = 8,
            max_holds: int = 5,
    ):
        """
        Initialize the live trader.

        Args:
            symbol: Trading symbol (e.g., "EUR/USD", "XAU/USD")
            strategy: Strategy name (MACD_CROSSOVER, BB_REVERSION, etc.)
            timeframe: MT5 timeframe constant (e.g., 21 = H1)
            loop_interval_s: Seconds between loop iterations (default: 60)
            max_hours: Max continuous run hours before auto-stop (default: 8)
            max_holds: Stop trading after N consecutive HOLD signals (default: 5)
        """
        self.symbol = symbol
        self.strategy = strategy
        self.timeframe = timeframe
        self.loop_interval = loop_interval_s
        self.max_hours = max_hours
        self.max_holds = max_holds

        # Load configuration
        self.config = BotConfig()
        self.config.SYMBOL = symbol

        # Resolve MT5 symbol (strip "/" from e.g. "EUR/USD" -> "EURUSD")
        self.mt5_config = MT5Config(symbol=symbol.replace("/", ""))
        self.instrument = INSTRUMENTS[symbol]

        # Initialize components
        self.broker: Optional[MT5Broker] = None
        self.risk: Optional[RiskManager] = None
        self.journal: Optional[TradeJournal] = None

        # Internal state
        self._running: bool = False
        self._start_time: float = 0

    def start(self) -> bool:
        """
        Start the live trading loop.

        Returns:
            True if trading loop started successfully, False otherwise.

        Note:
            The MT5 terminal must be running for connection to succeed.
        """
        # Initialize components
        self.broker = MT5Broker(
            self.instrument,
            starting_balance=self.config.CAPITAL,
            mt5_config=self.mt5_config,
        )
        self.risk = RiskManager(self.config, self.instrument)
        self.journal = TradeJournal(self.config.JOURNAL_PATH)

        # Connect to MT5
        print(f"Connecting to MT5 for {self.symbol}...")
        if not self.broker.connect():
            print("Failed to connect to MT5. Exiting.")
            return False

        try:
            return self._run_connected()
        finally:
            self._running = False
            self.broker.disconnect()
            print("MT5 session closed.")

    def _run_connected(self) -> bool:
        # Main trading loop
        print(f"\n{'=' * 60}")
        print(f"Live Trading Started: {self.symbol}")
        print(f"  Strategy: {self.strategy}")
        print(f"  Timeframe: {self.timeframe}")
        print(f"  Interval: {self.loop_interval}s")
        print(f"  Max runtime: {self.max_hours} hours")
        print(f"{'=' * 60}\n")

        self._running = True
        self._start_time = time.time()
        consecutive_holds = 0
        bar_index = 0

        try:
            while self._running:
                # Check max runtime
                elapsed = (time.time() - self._start_time) / 3600.0
                if elapsed >= self.max_hours:
                    print(f"\nMax runtime ({self.max_hours} hours) reached. Stopping.")
                    self._shutdown()
                    break

                # Fetch fresh data from MT5
                data = self.broker.get_data(timeframe=self.timeframe, bars=200)
                if data.empty or len(data) < 50:
                    print("Insufficient data from MT5, waiting...")
                    time.sleep(self.loop_interval)
                    continue

                # Update market conditions (SL/TP checks)
                latest_bar = data.iloc[-1].to_dict()
                self.broker.update_market(latest_bar, time=data.index[-1])

                # Generate signal using IndicatorEngine and SignalGenerator
                ind_engine = IndicatorEngine(data, self.config)
                signal_gen = SignalGenerator(data, self.config)
                signal = signal_gen.generate(self.strategy)

                # Get entry price (last close)
                entry_price = float(data["Close"].iloc[-1])

                # Get ATR for position sizing
                atr = None
                try:
                    atr_series = ind_engine.atr(period=self.config.ATR_PERIOD)
                    atr = float(atr_series.iloc[-1])
                except Exception:
                    pass

                # NaN check
                if atr is None or atr <= 0 or atr != atr:
                    atr = None

                # Reset daily risk
                self.risk.reset_daily(self.broker.balance)

                if signal in ("BUY", "SELL"):
                    # Check daily loss limit
                    if self.risk.daily_loss_exceeded():
                        print("[SKIP] Daily loss limit exceeded")
                        consecutive_holds += 1
                    else:
                        # Compute SL/TP from ATR
                        if atr:
                            sl, tp = self.risk.compute_sl_tp_from_atr(
                                signal, entry_price, atr
                            )
                        else:
                            # Fallback: use fixed multiplier (EUR/USD default)
                            sl_mult = 1.5
                            tp_mult = 3.0
                            if signal == "BUY":
                                sl = entry_price - 0.001 * sl_mult
                                tp = entry_price + 0.001 * tp_mult
                            else:
                                sl = entry_price + 0.001 * sl_mult
                                tp = entry_price - 0.001 * tp_mult

                        # Compute position size
                        units, sl, tp = self.risk.compute_position_size(
                            signal, entry_price, sl, self.broker.balance
                        )

                        if units > 0:
                            print(
                                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                                f"{signal} signal — "
                                f"Units: {units:.4f}, "
                                f"Entry: {entry_price:.5f}, "
                                f"SL: {sl:.5f}, "
                                f"TP: {tp:.5f}"
                            )

                            # Place order through MT5
                            pos = self.broker.market_order(
                                signal, units, entry_price, sl, tp
                            )

                            if pos:
                                print(f"  ✓ Order placed — Position ID: {pos.id}")
                            else:
                                print(f"  ✗ Order failed")
                        else:
                            consecutive_holds += 1
                else:
                    consecutive_holds += 1

                # Check consecutive holds (potential market stall)
                if signal == "HOLD":
                    consecutive_holds += 1
                    if consecutive_holds >= self.max_holds:
                        print(
                            f"\n{self.max_holds} consecutive HOLD signals — "
                            "market may be stalled"
                        )
                        consecutive_holds = 0
                else:
                    consecutive_holds = 0

                bar_index += 1

                # Sleep until next iteration
                time.sleep(self.loop_interval)

        except KeyboardInterrupt:
            print("\n\nReceived Ctrl+C — stopping live trading...")
            self.stop()

        return True

    def stop(self):
        """Stop the live trading loop gracefully."""
        self._running = False

    def _shutdown(self):
        """Clean up resources and record trades."""
        print("\nClosing all positions and disconnecting from MT5...")

        if self.broker:
            # Close all open positions
            self.broker.close_all()

            # Record trades to journal
            for trade in self.broker.get_trades():
                self.journal.record({
                    "id": trade.id,
                    "symbol": trade.symbol,
                    "side": trade.side,
                    "units": trade.units,
                    "entry_price": trade.entry_price,
                    "exit_price": trade.exit_price,
                    "stop_loss": trade.stop_loss,
                    "take_profit": trade.take_profit,
                    "pnl": trade.pnl,
                    "open_time": str(trade.open_time),
                    "close_time": str(trade.close_time),
                    "close_reason": trade.close_reason,
                })

            # Print final account info
            acct = self.broker.get_account_info()
            if acct:
                print(f"\nFinal Account Info:")
                print(f"  Balance: {acct['balance']:.2f}")
                print(f"  Equity:  {acct['equity']:.2f}")
                print(f"  Profit:  {acct['profit']:.2f}")


def run_live_trading(
        symbol: str,
        strategy: str,
        timeframe: int = 21,
        loop_interval_s: float = 60.0,
        max_hours: int = 8,
) -> bool:
    """
    Run live trading loop connected to MT5.

    Convenience function that creates and starts a LiveTrader instance.

    Args:
        symbol: Trading symbol (e.g., "EUR/USD")
        strategy: Strategy name (MACD_CROSSOVER, BB_REVERSION, etc.)
        timeframe: MT5 timeframe constant (e.g., MT5_TIMEFRAME_H1)
        loop_interval_s: Seconds between loop iterations (default: 60)
        max_hours: Max continuous run hours before auto-stop (default: 8)

    Returns:
        True if trading started successfully, False otherwise
    """
    trader = LiveTrader(
        symbol=symbol,
        strategy=strategy,
        timeframe=timeframe,
        loop_interval_s=loop_interval_s,
        max_hours=max_hours,
    )
    return trader.start()
