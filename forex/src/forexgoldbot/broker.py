"""Abstract broker interface and Paper (simulated) broker implementation."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
import uuid
import pandas as pd
from .config import InstrumentSpec


# ────────────────────────────────────────────────────────────────────────
# Shared data structures
# ────────────────────────────────────────────────────────────────────────


@dataclass
class Position:
    """Trading position with risk parameters."""
    id: str
    symbol: str
    side: str            # BUY/SELL
    units: float         # lots
    entry_price: float
    stop_loss: float
    take_profit: float
    open_time: object = None


@dataclass
class Trade:
    """Completed trade record."""
    id: str
    symbol: str
    side: str
    units: float
    entry_price: float
    exit_price: float
    stop_loss: float
    take_profit: float
    pnl: float
    open_time: object = None
    close_time: object = None
    close_reason: str = ""


# ────────────────────────────────────────────────────────────────────────
# Abstract broker interface
# ────────────────────────────────────────────────────────────────────────


class BaseBroker(ABC):
    """
    Abstract broker interface.
    
    Both PaperBroker and MT5Broker (and future RobinhoodBroker) must implement
    this interface so the backtester and live trading loop can work with any
    broker interchangeably.
    """

    def __init__(self, instrument: InstrumentSpec, starting_balance: float = 10000.0):
        self.instrument = instrument
        self.balance = starting_balance
        self.equity = starting_balance

    @abstractmethod
    def market_order(self, side: str, units: float, price: float,
                     stop_loss: float, take_profit: float,
                     time=None) -> Optional[Position]:
        """
        Execute a market order.

        Args:
            side: "BUY" or "SELL"
            units: Number of lots to trade
            price: Current market price
            stop_loss: Stop loss price
            take_profit: Take profit price
            time: Timestamp of the trade

        Returns:
            Position object if order accepted, None if rejected
        """
        pass

    @abstractmethod
    def update_market(self, bar: Dict, time=None):
        """
        Check SL/TP conditions against current bar and close triggered positions.

        Args:
            bar: Dict with keys "High", "Low", "Close"
            time: Current timestamp
        """
        pass

    @abstractmethod
    def close_all(self, price: float, time=None):
        """Close all open positions at the given price."""
        pass

    @abstractmethod
    def get_positions(self) -> List[Position]:
        """Return current open positions."""
        pass

    @abstractmethod
    def get_trades(self) -> List[Trade]:
        """Return completed trade history."""
        pass

    @abstractmethod
    def disconnect(self):
        """Disconnect from the broker/terminal."""
        pass


# ────────────────────────────────────────────────────────────────────────
# Paper (simulated) broker
# ────────────────────────────────────────────────────────────────────────


class PaperBroker(BaseBroker):
    """Paper broker with spread, slippage, and SL/TP execution."""

    def __init__(self, instrument: InstrumentSpec, starting_balance: float = 10000.0):
        super().__init__(instrument, starting_balance)
        self.positions: List[Position] = []
        self.trades: List[Trade] = []

        # Validate spread and slippage are reasonable
        if instrument.spread < 0 or instrument.slippage < 0:
            raise ValueError("Spread and slippage must be non-negative")
        self._spread = instrument.spread
        self._slip = instrument.slippage

    def _exec_price(self, side: str, raw_price: float) -> Optional[float]:
        """Execute price with spread and slippage adjustments.

        Slippage always hurts the trader regardless of entry or exit:
        BUY side → price = raw + half + slip (higher, worse for buyer)
        SELL side → price = raw - half - slip (lower, worse for seller)
        """
        if not isinstance(raw_price, (int, float)) or pd.isna(raw_price):
            return None

        half = self._spread / 2.0
        slip = self._slip

        try:
            if side == "BUY":
                price = raw_price + half + slip
            else:
                price = raw_price - half - slip

            if not isinstance(price, (int, float)) or pd.isna(price):
                return None

            return float(price)
        except Exception:
            return None

    def market_order(self, side: str, units: float, price: float,
                     stop_loss: float, take_profit: float,
                     time=None) -> Optional[Position]:
        """Execute market order with validation."""
        if not isinstance(units, (int, float)) or units <= 0:
            return None

        exec_price = self._exec_price(side, price)
        if exec_price is None:
            return None

        pos = Position(
            id=str(uuid.uuid4())[:8],
            symbol=self.instrument.symbol,
            side=side,
            units=float(units),
            entry_price=exec_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            open_time=time,
        )
        self.positions.append(pos)
        return pos

    def update_market(self, bar: Dict, time=None):
        """Check SL/TP against bar high/low and close positions."""
        if not isinstance(bar, dict):
            return

        high = float(bar.get("High", 0))
        low = float(bar.get("Low", 0))
        close = float(bar.get("Close", 0))

        if any(pd.isna(x) or x <= 0 for x in [high, low, close]):
            return

        to_close = []
        for pos in list(self.positions):
            hit_sl = False
            hit_tp = False
            exit_price = None
            reason = ""

            if pos.side == "BUY":
                if low <= pos.stop_loss:
                    hit_sl = True
                    exit_price = self._exec_price("SELL", pos.stop_loss)
                    reason = "SL"
                elif high >= pos.take_profit:
                    hit_tp = True
                    exit_price = self._exec_price("SELL", pos.take_profit)
                    reason = "TP"
            else:
                if high >= pos.stop_loss:
                    hit_sl = True
                    exit_price = self._exec_price("BUY", pos.stop_loss)
                    reason = "SL"
                elif low <= pos.take_profit:
                    hit_tp = True
                    exit_price = self._exec_price("BUY", pos.take_profit)
                    reason = "TP"

            if hit_sl or hit_tp:
                to_close.append((pos, exit_price, reason, time))

        for pos, exit_price, reason, t in to_close:
            self._close_position(pos, exit_price, reason, t)

        # mark-to-market equity
        self.equity = self.balance
        for pos in self.positions:
            mtm = (close - pos.entry_price) if pos.side == "BUY" else (pos.entry_price - close)
            self.equity += mtm * pos.units * self.instrument.contract_size * self.instrument.quote_to_account_rate

    def _close_position(self, pos: Position, exit_price: float, reason: str, time=None):
        """Close a position and record the trade."""
        if not isinstance(exit_price, (int, float)) or pd.isna(exit_price):
            return

        if pos.side == "BUY":
            pnl = (exit_price - pos.entry_price) * pos.units * self.instrument.contract_size * self.instrument.quote_to_account_rate
        else:
            pnl = (pos.entry_price - exit_price) * pos.units * self.instrument.contract_size * self.instrument.quote_to_account_rate

        self.balance += pnl
        trade = Trade(
            id=pos.id, symbol=pos.symbol, side=pos.side, units=pos.units,
            entry_price=pos.entry_price, exit_price=exit_price,
            stop_loss=pos.stop_loss, take_profit=pos.take_profit,
            pnl=float(pnl), open_time=pos.open_time,
            close_time=time, close_reason=reason,
        )
        self.trades.append(trade)
        self.positions = [p for p in self.positions if p.id != pos.id]

    def close_all(self, price: float, time=None):
        """Close all positions at given price."""
        if not isinstance(price, (int, float)) or pd.isna(price):
            return

        for pos in list(self.positions):
            exit_price = self._exec_price(
                "SELL" if pos.side == "BUY" else "BUY", price
            )
            if exit_price is not None:
                self._close_position(pos, exit_price, "EOD", time)

    def get_positions(self) -> List[Position]:
        return list(self.positions)

    def get_trades(self) -> List[Trade]:
        return list(self.trades)

    def disconnect(self):
        """Paper broker has no network connection; no-op."""
        pass
