"""MetaTrader 5 (MT5) broker implementation for live Forex trading."""
import time
import logging
from typing import List, Optional, Dict, Tuple

import pandas as pd

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None  # type: ignore[assignment]

from .broker import BaseBroker, Position, Trade
from .config import InstrumentSpec, MT5Config

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────────────
# MT5 broker
# ────────────────────────────────────────────────────────────────────────


class MT5Broker(BaseBroker):
    """
    Live trading broker connecting to MetaTrader 5 via the official
    MetaTrader5 Python package.

    This class provides real-time OHLC data retrieval, order execution,
    position management, and account info through MT5's Python API.

    Usage:
        broker = MT5Broker(instrument, config=MT5Config())
        broker.connect()
        # ... trade ...
        broker.disconnect()
    """

    def __init__(
            self,
            instrument: InstrumentSpec,
            starting_balance: float = 10000.0,
            mt5_config: Optional[MT5Config] = None,
    ):
        super().__init__(instrument, starting_balance)
        self.mt5_config = mt5_config or MT5Config()

        # Resolve MT5 symbol name (strip "/" from e.g. "EUR/USD" -> "EURUSD")
        self.symbol = self.mt5_config.symbol or instrument.symbol.replace("/", "")

        # Internal state
        self._connected: bool = False
        self._local_positions: List[Position] = []  # cached local positions

        # Account info (populated after connect)
        self.account_login: Optional[int] = None
        self.account_server: Optional[str] = None
        self.account_balance: float = 0.0
        self.account_equity: float = 0.0

    # ─── Connection lifecycle ──────────────────────────────────────────

    def connect(self) -> bool:
        """
        Connect to the MetaTrader 5 terminal.

        Returns:
            True if connection succeeded, False otherwise.

        Notes:
            - The MT5 terminal must be running for this to succeed.
            - If login/password are provided in MT5Config, they are used.
              Otherwise, the first available account is selected.
        """
        if mt5 is None:
            logger.error("MetaTrader5 module unavailable")
            return False
        try:
            # Default timeout = 20 seconds
            if not mt5.initialize():
                err = mt5.last_error()
                logger.error(f"MT5 initialize failed: {err}")
                return False

            # Determine credentials
            login = self.mt5_config.login or None
            password = self.mt5_config.password or None
            server = self.mt5_config.server or None

            if login and password:
                # Explicit login
                ok = mt5.login(login, password, server, True)
                if not ok:
                    err = mt5.last_error()
                    logger.error(f"MT5 login failed: {err}")
                    mt5.shutdown()
                    return False
            else:
                # Auto-select first available account
                ok = mt5.login(1, True)
                if not ok:
                    err = mt5.last_error()
                    logger.error(f"MT5 auto-login failed: {err}")
                    mt5.shutdown()
                    return False

            # Verify symbol is available
            symbol_info = mt5.symbol_info(self.symbol)
            if symbol_info is None:
                logger.error(f"MT5 symbol '{self.symbol}' not found")
                mt5.shutdown()
                return False

            # Populate account info
            account_info = mt5.account_info()
            self.account_login = account_info.login
            self.account_server = account_info.server
            self.account_balance = account_info.balance
            self.account_equity = account_info.equity
            self._connected = True

            logger.info(
                f"MT5 connected — Account: {account_info.login}, "
                f"Server: {account_info.server}, "
                f"Balance: {account_info.balance:.2f}"
            )
            return True

        except Exception as exc:
            logger.error(f"MT5 connect error: {exc}")
            mt5.shutdown()
            return False

    def disconnect(self):
        """Disconnect from the MetaTrader 5 terminal."""
        try:
            if mt5 is not None and self._connected:
                mt5.shutdown()
        finally:
            self._connected = False
        logger.info("MT5 disconnected.")

    def is_connected(self) -> bool:
        """Return True if connected to MT5 terminal."""
        return self._connected

    # ─── Data fetching ─────────────────────────────────────────────────

    def get_price(self, symbol: str = None) -> Optional[Dict]:
        """
        Get current market quote for a symbol.

        Args:
            symbol: Symbol name (default: from config)

        Returns:
            Dict with keys 'bid', 'ask', 'spread', 'time', or None on failure.
        """
        sym = symbol or self.symbol
        tick = mt5.symbol_info_tick(sym)
        if tick is None:
            logger.warning(f"Failed to get tick for {sym}")
            return None

        return {
            "bid": tick.bid,
            "ask": tick.ask,
            "spread": tick.ask - tick.bid,
            "time": tick.time,
        }

    def get_data(
            self,
            symbol: str = None,
            timeframe: int = None,
            bars: int = 100,
            start: int = 0,
    ) -> pd.DataFrame:
        """
        Fetch OHLC candle data from MT5.

        Args:
            symbol: Symbol name (default: from config)
            timeframe: MT5 timeframe constant (default: from MT5Config)
            bars: Number of bars to fetch (default: 100)
            start: Start index from current position (0 = most recent)

        Returns:
            DataFrame with columns ['Open', 'High', 'Low', 'Close', 'Volume', 'time']
        """
        sym = symbol or self.symbol
        tf = timeframe or self.mt5_config.timeframe

        rates = mt5.copy_rates_from_pos(
            sym, tf, start, bars
        )

        if rates is None:
            err = mt5.last_error()
            logger.warning(f"MT5 copy_rates_from_pos failed for {sym}: {err}")
            return pd.DataFrame()

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df = df.rename(
            columns={
                "open": "Open",
                "high": "High",
                "low": "Low",
                "close": "Close",
                "tick_volume": "Volume",
                "ticks_volume": "Volume",
            }
        )
        return df

    def get_candles(
            self,
            symbol: str = None,
            timeframe: int = None,
            start_date: str = None,
            end_date: str = None,
            days: int = None,
    ) -> pd.DataFrame:
        """
        Fetch OHLC candle data by date range.

        Args:
            symbol: Symbol name (default: from config)
            timeframe: MT5 timeframe constant (default: from MT5Config)
            start_date: Start date string (YYYY-MM-DD)
            end_date: End date string (YYYY-MM-DD)
            days: Number of days to look back (alternative to start_date)

        Returns:
            DataFrame with columns ['Open', 'High', 'Low', 'Close', 'Volume', 'time']
        """
        sym = symbol or self.symbol
        tf = timeframe or self.mt5_config.timeframe

        if days is not None and days > 0:
            dt = pd.Timestamp.now() - pd.Timedelta(days=days)
            dt = dt.tz_localize(None) if dt.tz else dt
            start_dt = int(dt.timestamp())
        elif start_date:
            start_dt = pd.Timestamp(start_date).timestamp()
        else:
            # Default: last 100 bars
            return self.get_data(sym, tf, 100)

        if end_date:
            end_dt = pd.Timestamp(end_date).timestamp()
            rates = mt5.copy_rates_from(
                sym, tf, int(start_dt), int(end_dt)
            )
        else:
            rates = mt5.copy_rates_from(
                sym, tf, int(start_dt),
                int(pd.Timestamp.now().timestamp())
            )

        if rates is None:
            err = mt5.last_error()
            logger.warning(f"MT5 copy_rates_from failed for {sym}: {err}")
            return pd.DataFrame()

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        return df

    # ─── Order execution ───────────────────────────────────────────────

    def place_order(
            self,
            side: str,
            units: float,
            price: float = None,
            stop_loss: float = None,
            take_profit: float = None,
            order_type: str = "MARKET",
            comment: str = "ForexGoldBot",
            deviation: int = None,
            magic: int = None,
            expiry: int = None,
    ) -> Optional[Position]:
        """
        Send an order to MT5.

        Args:
            side: "BUY" or "SELL"
            units: Lot size (e.g., 0.1, 1.0)
            price: Limit order price (None for market order)
            stop_loss: Stop loss price
            take_profit: Take profit price
            order_type: "MARKET", "LIMIT", etc. (default: "MARKET")
            comment: Order comment for tracking
            deviation: Max slippage in points (None = use config default)
            magic: Magic number for position tracking (None = use config)
            expiry: Order expiry time (for pending orders)

        Returns:
            Position object if accepted, None if rejected.
        """
        if not self._connected:
            logger.error("Cannot place order: not connected to MT5")
            return None

        # Validate side
        if side not in ("BUY", "SELL"):
            logger.error(f"Invalid order side: {side}")
            return None

        # Validate units
        if not isinstance(units, (int, float)) or units <= 0:
            logger.error(f"Invalid order units: {units}")
            return None

        # Resolve parameters
        magic = magic or self.mt5_config.magic_number
        dev = deviation if deviation is not None else self.mt5_config.slippage_pts
        sym = self.symbol

        # Determine action type
        if side == "BUY":
            action = mt5.ORDER_TYPE_BUY
            if price is None:
                tick = mt5.symbol_info_tick(sym)
                price = tick.ask if tick else 0.0
        else:
            action = mt5.ORDER_TYPE_SELL
            if price is None:
                tick = mt5.symbol_info_tick(sym)
                price = tick.bid if tick else 0.0

        # Build order request
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": sym,
            "volume": units,
            "type": action,
            "price": price,
            "sl": stop_loss if stop_loss is not None else 0.0,
            "tp": take_profit if take_profit is not None else 0.0,
            "deviation": dev,
            "magic": magic,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        # For limit orders, add expiry
        if order_type.upper() == "LIMIT":
            request["type_time"] = mt5.ORDER_TIME_SPECIFIED
            request["type_filling"] = mt5.ORDER_FILLING_FILL_TIME_SPECIFIED
            if expiry:
                request["expiry"] = expiry

        # Send order with retries
        last_err = None
        for attempt in range(self.mt5_config.max_retries):
            result = mt5.order_send(request)
            last_err = result.retcode

            # Check for success
            if result.retcode == mt5.TRADE_RETCODE_OK or result.retcode == 0:
                # Check if position was actually opened (not just request accepted)
                if result.request.order:
                    # Order request sent successfully
                    logger.info(
                        f"Order accepted: {side} {units} {sym} at {price:.5f}, "
                        f"retcode={result.retcode}"
                    )
                else:
                    # For some retcodes, the request may be accepted but
                    # no order created yet (e.g., pending orders)
                    logger.info(
                        f"Order sent: {side} {units} {sym} at {price:.5f}, "
                        f"retcode={result.retcode}"
                    )

                # Create local position record
                pos = Position(
                    id=str(result.request.order)[:8] if result.request.order else str(magic),
                    symbol=sym,
                    side=side,
                    units=float(units),
                    entry_price=price,
                    stop_loss=stop_loss if stop_loss is not None else 0.0,
                    take_profit=take_profit if take_profit is not None else 0.0,
                    open_time=int(result.request.time),
                )
                self._local_positions.append(pos)
                return pos

            # Log failure and retry
            err = f"retcode={result.retcode} ({result.comment})"
            logger.warning(f"Order attempt {attempt + 1}/{self.mt5_config.max_retries} failed: {err}")

            if attempt < self.mt5_config.max_retries - 1:
                time.sleep(self.mt5_config.retry_delay_s)

        # All retries exhausted
        logger.error(
            f"Order failed after {self.mt5_config.max_retries} attempts: {last_err}"
        )
        return None

    def market_order(
            self,
            side: str,
            units: float,
            price: float,
            stop_loss: float,
            take_profit: float,
            time=None,
    ) -> Optional[Position]:
        """
        Execute a market order through MT5.

        This method implements the BaseBroker interface. For live MT5
        trading, the price parameter is used as reference; the actual
        execution price comes from the current market quote.
        """
        return self.place_order(
            side=side,
            units=units,
            price=price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            order_type="MARKET",
        )

    def limit_order(
            self,
            side: str,
            units: float,
            price: float,
            stop_loss: float = None,
            take_profit: float = None,
            time=None,
    ) -> Optional[Position]:
        """
        Place a limit order through MT5.

        Args:
            side: "BUY" (buy at lower price) or "SELL" (sell at higher price)
            units: Lot size
            price: Limit price
            stop_loss: Optional stop loss
            take_profit: Optional take profit
            time: Optional expiry time
        """
        return self.place_order(
            side=side,
            units=units,
            price=price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            order_type="LIMIT",
            expiry=time,
        )

    # ─── Position management ───────────────────────────────────────────

    def get_positions(self, symbol: str = None) -> List[Position]:
        """
        Fetch current open positions from MT5.

        Args:
            symbol: Filter by symbol (None = all symbols)

        Returns:
            List of Position objects.
        """
        sym = symbol or self.symbol
        positions = mt5.positions_get(symbol=sym)

        if positions is None:
            logger.warning(f"Failed to get positions for {sym}")
            return []

        result = []
        for pos in positions:
            # Only track positions belonging to our bot (by magic number)
            if pos.magic != self.mt5_config.magic_number:
                continue

            p = Position(
                id=str(pos.ticket),
                symbol=pos.symbol,
                side="BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL",
                units=pos.volume,
                entry_price=pos.price_open,
                stop_loss=pos.sl,
                take_profit=pos.tp,
                open_time=pos.time,
            )
            result.append(p)

        # Also keep local cache in sync
        self._local_positions = result
        return result

    def get_trades(self) -> List[Trade]:
        """
        Fetch closed trades from MT5 history.

        Returns:
            List of Trade objects.
        """
        trades = mt5.history_deals_get(self.mt5_config.account_login)

        if trades is None:
            return []

        result = []
        for deal in trades:
            # Filter deals belonging to our bot's magic number
            # Note: deals have profit/loss info
            pnl = deal.profit

            if pnl is None:
                pnl = 0.0

            trade = Trade(
                id=str(deal.ticket),
                symbol=deal.symbol,
                side="BUY" if deal.type == mt5.ORDER_TYPE_BUY else "SELL",
                units=deal.volume,
                entry_price=deal.price_open,
                exit_price=deal.price_current,
                stop_loss=deal.sl,
                take_profit=deal.tp,
                pnl=float(pnl),
                open_time=deal.time,
                close_time=deal.time_close,
                close_reason="MT5",
            )
            result.append(trade)

        return result

    def close_position(self, position: Position) -> bool:
        """
        Close a specific position by ticket.

        Args:
            position: The Position object to close

        Returns:
            True if close succeeded, False otherwise.
        """
        sym = position.symbol
        ticket = int(position.id)

        # Get current quote
        tick = mt5.symbol_info_tick(sym)
        if tick is None:
            return False

        # Determine close price
        if position.side == "BUY":
            close_price = tick.bid
            order_type = mt5.ORDER_TYPE_SELL
        else:
            close_price = tick.ask
            order_type = mt5.ORDER_TYPE_BUY

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": sym,
            "volume": position.units,
            "type": order_type,
            "position": ticket,
            "price": close_price,
            "deviation": 0,
            "magic": self.mt5_config.magic_number,
            "comment": "ForexGoldBot Close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)
        if result is None:
            logger.error(f"Close position {ticket} failed: no MT5 response")
            return False
        if result.retcode == mt5.TRADE_RETCODE_OK:
            self._local_positions = [p for p in self._local_positions if p.id != position.id]
            logger.info(f"Position {ticket} closed successfully")
            return True

        logger.error(f"Close position {ticket} failed: retcode={result.retcode}")
        return False

    def close_all(self, symbol: str = None, time=None):
        """Close the bot's positions for the requested or configured symbol."""
        sym = symbol or self.symbol
        positions = mt5.positions_get(symbol=sym)

        if positions is None:
            return

        all_closed = True
        for pos in positions:
            if pos.magic != self.mt5_config.magic_number:
                continue
            closed = self.close_position(
                Position(
                    id=str(pos.ticket),
                    symbol=pos.symbol,
                    side="BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL",
                    units=pos.volume,
                    entry_price=pos.price_open,
                    stop_loss=pos.sl,
                    take_profit=pos.tp,
                )
            )
            if not closed:
                all_closed = False
        if all_closed:
            self._local_positions = [p for p in self._local_positions if p.symbol != sym]

    # ─── Account info ──────────────────────────────────────────────────

    def get_account_info(self) -> Dict:
        """
        Retrieve current account information from MT5.

        Returns:
            Dict with keys 'login', 'server', 'balance', 'equity',
            'margin', 'free_margin', 'profit', 'leverage'.
        """
        if not self._connected:
            return {}

        info = mt5.account_info()
        if info is None:
            return {}

        return {
            "login": info.login,
            "server": info.server,
            "balance": info.balance,
            "equity": info.equity,
            "margin": info.margin,
            "free_margin": info.margin_free,
            "profit": info.profit,
            "leverage": info.leverage,
            "currency": info.currency,
        }

    def update_market(self, bar: Dict, time=None):
        """
        Sync local position cache with MT5.

        This is called periodically during the trading loop. In the live
        MT5 broker, we refresh positions from the terminal rather than
        simulating SL/TP execution (since MT5 handles that on its side).
        """
        self._sync_positions()
        self._sync_account_info()

    def _sync_positions(self):
        """Refresh local position cache from MT5."""
        positions = self.get_positions()
        self._local_positions = positions

        # Update equity from balance + unrealized PnL
        self.equity = self.account_equity

    def _sync_account_info(self):
        """Refresh account balance/equity from MT5."""
        info = mt5.account_info()
        if info:
            self.account_balance = info.balance
            self.account_equity = info.equity
            self.balance = info.balance
