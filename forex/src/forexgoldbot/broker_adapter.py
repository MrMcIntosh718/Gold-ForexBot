"""Unified BrokerAdapter interface keeping strategy code decoupled from broker SDKs.

OANDA is the planned primary live/practice broker; MT5 sits behind the same
adapter contract. Strategy modules must NOT import ``broker_mt5`` directly.
"""
from abc import ABC, abstractmethod
from typing import List, Optional

from .broker import PaperBroker, Position, Trade
from .config import InstrumentSpec


class BrokerAdapter(ABC):
    """Minimal broker adapter interface required by execution/strategy layers."""

    @abstractmethod
    def market_order(
        self,
        side: str,
        units: float,
        price: float,
        stop_loss: float,
        take_profit: float,
        time=None,
    ) -> Optional[Position]:
        """Submit a market order and return the opened Position, or None if rejected."""

    @abstractmethod
    def close_position(
        self,
        position_id: str,
        price: Optional[float] = None,
        time=None,
    ) -> bool:
        """Close the open position matching ``position_id``. Return True if closed."""

    @abstractmethod
    def positions(self) -> List[Position]:
        """Return currently open positions."""

    @abstractmethod
    def balance(self) -> float:
        """Return current account balance."""


class PaperBrokerAdapter(BrokerAdapter):
    """BrokerAdapter implementation backed by the local simulated PaperBroker."""

    def __init__(
        self,
        instrument: InstrumentSpec,
        starting_balance: float = 10000.0,
        paper_broker: Optional[PaperBroker] = None,
    ):
        self._broker = paper_broker or PaperBroker(instrument, starting_balance=starting_balance)

    @property
    def broker(self) -> PaperBroker:
        """Underlying PaperBroker instance."""
        return self._broker

    def market_order(
        self,
        side: str,
        units: float,
        price: float,
        stop_loss: float,
        take_profit: float,
        time=None,
    ) -> Optional[Position]:
        return self._broker.market_order(side, units, price, stop_loss, take_profit, time=time)

    def close_position(
        self,
        position_id: str,
        price: Optional[float] = None,
        time=None,
    ) -> bool:
        target = next((p for p in self._broker.positions if p.id == position_id), None)
        if target is None:
            return False

        exit_price = target.entry_price if price is None else float(price)
        direction = 1.0 if target.side == "BUY" else -1.0
        pnl = (exit_price - target.entry_price) * direction * target.units * self._broker.instrument.contract_size

        self._broker.balance += pnl
        self._broker.equity = self._broker.balance
        self._broker.positions.remove(target)
        self._broker.trades.append(
            Trade(
                id=target.id,
                symbol=target.symbol,
                side=target.side,
                units=target.units,
                entry_price=target.entry_price,
                exit_price=exit_price,
                stop_loss=target.stop_loss,
                take_profit=target.take_profit,
                pnl=float(pnl),
                open_time=target.open_time,
                close_time=time,
                close_reason="MANUAL",
            )
        )
        return True

    def positions(self) -> List[Position]:
        return list(self._broker.get_positions())

    def balance(self) -> float:
        return float(self._broker.balance)


class OandaBrokerAdapter(BrokerAdapter):
    """Stub adapter for OANDA (primary target live/practice broker). No credentials stored."""

    _MSG = (
        "OandaBrokerAdapter is not yet implemented. "
        "Configure the OANDA v20 REST client with external credentials before live/practice trading."
    )

    def market_order(
        self,
        side: str,
        units: float,
        price: float,
        stop_loss: float,
        take_profit: float,
        time=None,
    ) -> Optional[Position]:
        raise NotImplementedError(self._MSG)

    def close_position(
        self,
        position_id: str,
        price: Optional[float] = None,
        time=None,
    ) -> bool:
        raise NotImplementedError(self._MSG)

    def positions(self) -> List[Position]:
        raise NotImplementedError(self._MSG)

    def balance(self) -> float:
        raise NotImplementedError(self._MSG)


class MT5BrokerAdapter(BrokerAdapter):
    """Stub adapter for MetaTrader 5 (secondary broker behind BrokerAdapter). No credentials stored."""

    _MSG = (
        "MT5BrokerAdapter is not yet implemented. "
        "MT5 sits behind BrokerAdapter with OANDA primary; do not import broker_mt5 from strategy code."
    )

    def market_order(
        self,
        side: str,
        units: float,
        price: float,
        stop_loss: float,
        take_profit: float,
        time=None,
    ) -> Optional[Position]:
        raise NotImplementedError(self._MSG)

    def close_position(
        self,
        position_id: str,
        price: Optional[float] = None,
        time=None,
    ) -> bool:
        raise NotImplementedError(self._MSG)

    def positions(self) -> List[Position]:
        raise NotImplementedError(self._MSG)

    def balance(self) -> float:
        raise NotImplementedError(self._MSG)
