"""Tests for MetaTrader 5 (MT5) broker implementation."""
import pytest
import time
from unittest.mock import patch, MagicMock

from forexgoldbot.config import INSTRUMENTS, MT5Config
from forexgoldbot.broker import BaseBroker, Position, Trade


# ────────────────────────────────────────────────────────────────────────
# Check if MT5Broker can be imported (it may fail if mt5 module isn't installed)
# ────────────────────────────────────────────────────────────────────────

try:
    from forexgoldbot.broker_mt5 import MT5Broker
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False


# ────────────────────────────────────────────────────────────────────────
# Mock MT5 module (for testing when MT5 is not installed)
# ────────────────────────────────────────────────────────────────────────

class MockMT5:
    """Mock MetaTrader5 module for testing."""

    @staticmethod
    def initialize():
        return True

    @staticmethod
    def shutdown():
        pass

    @staticmethod
    def last_error():
        return "No error"

    @staticmethod
    def login(login=None, password=None, server=None, remember_password=False):
        return True

    @staticmethod
    def symbol_info(symbol):
        class Info:
            name = symbol
            spread = 0.0001
            digits = 5 if symbol == "EURUSD" else 3
            point = 0.00001 if symbol == "EURUSD" else 0.01
            trade_tick_value = 0.01
            trade_tick_size = 0.00001 if symbol == "EURUSD" else 0.01
        return Info()

    @staticmethod
    def symbol_info_tick(symbol):
        class Tick:
            bid = 1.08000
            ask = 1.08005
            time = time.time()
        return Tick()

    @staticmethod
    def account_info():
        class Info:
            login = 12345
            server = "BrokerServer"
            balance = 10000.0
            equity = 10000.0
            margin = 1000.0
            free_margin = 9000.0
            margin_free = 9000.0
            profit = 0.0
            margin_level = 1000.0
            leverage = 100
            currency = "USD"
        return Info()

    @staticmethod
    def positions_get():
        return []

    @staticmethod
    def orders_get():
        return []

    @staticmethod
    def history_deals_get(t_from):
        return []

    @staticmethod
    def copy_rates_from_pos(symbol, timeframe, offset, count):
        import numpy as np
        import pandas as pd
        dates = pd.date_range(start=pd.Timestamp.now(), periods=count, freq="h")
        n = len(dates)
        rng = np.random.default_rng(42)
        base = 1.0 + np.cumsum(rng.normal(0, 0.0005, n))
        return pd.DataFrame({
            "time": dates,
            "open": base,
            "high": base + 0.0002,
            "low": base - 0.0002,
            "close": base + rng.normal(0, 0.0005, n),
            "ticks_volume": 1000,
        })


# ────────────────────────────────────────────────────────────────────────
# Fixtures
# ────────────────────────────────────────────────────────────────────────


@pytest.fixture
def mock_mt5(monkeypatch):
    """Mock the MetaTrader5 module."""
    import forexgoldbot.broker_mt5
    monkeypatch.setattr(forexgoldbot.broker_mt5, 'mt5', MockMT5())
    yield MockMT5()


@pytest.fixture
def instrument():
    """Return EUR/USD instrument spec."""
    return INSTRUMENTS["EUR/USD"]


@pytest.fixture
def mt5_config():
    """Return default MT5 config."""
    return MT5Config(symbol="EURUSD")


# ────────────────────────────────────────────────────────────────────────
# Tests: BaseBroker interface
# ────────────────────────────────────────────────────────────────────────


def test_basebroker_abstract_methods():
    """Verify BaseBroker has all required abstract methods."""
    abstract_methods = BaseBroker.__abstractmethods__
    expected = {"market_order", "update_market", "close_all", "get_positions", "get_trades", "disconnect"}
    assert expected.issubset(abstract_methods)


# ────────────────────────────────────────────────────────────────────────
# Tests: MT5Broker initialization
# ────────────────────────────────────────────────────────────────────────


def test_mt5broker_init(instrument, mt5_config):
    """Test MT5Broker initialization."""
    broker = MT5Broker(instrument, starting_balance=10000.0, mt5_config=mt5_config)
    assert broker.symbol == "EURUSD"
    assert broker.balance == 10000.0
    assert broker.equity == 10000.0
    assert not broker.is_connected()
    assert broker.mt5_config.symbol == "EURUSD"


def test_mt5broker_default_config(instrument):
    """Test MT5Broker with default MT5Config."""
    broker = MT5Broker(instrument)
    assert broker.symbol == "EURUSD"  # Default from MT5Config
    assert broker.mt5_config.magic_number == 42


def _configure_order_send(mock_mt5, order_id=123456):
    mock_mt5.TRADE_RETCODE_OK = 10009
    mock_mt5.ORDER_TYPE_BUY = 0
    mock_mt5.ORDER_TYPE_SELL = 1
    result = MagicMock()
    result.retcode = mock_mt5.TRADE_RETCODE_OK
    result.comment = "ok"
    result.request = MagicMock(order=order_id, time=int(time.time()))
    mock_mt5.order_send.return_value = result
    return result


def test_mt5broker_symbol_resolution():
    """Test symbol name resolution (strip '/')."""
    xau_inst = INSTRUMENTS["XAU/USD"]
    broker = MT5Broker(xau_inst, mt5_config=MT5Config(symbol=""))
    assert broker.symbol == "XAUUSD"


# ────────────────────────────────────────────────────────────────────────
# Tests: Connection lifecycle (mocked MT5)
# ────────────────────────────────────────────────────────────────────────


@patch("forexgoldbot.broker_mt5.mt5")
def test_connect_success(mock_mt5, instrument, mt5_config):
    """Test successful MT5 connection."""
    mock_mt5.initialize.return_value = True
    mock_mt5.login.return_value = True
    mock_mt5.symbol_info.return_value = MockMT5.symbol_info("EURUSD")
    mock_mt5.account_info.return_value = MockMT5.account_info()

    broker = MT5Broker(instrument, mt5_config=mt5_config)
    result = broker.connect()
    assert result is True
    assert broker.is_connected()


@patch("forexgoldbot.broker_mt5.mt5")
def test_connect_fail_initialize(mock_mt5, instrument, mt5_config):
    """Test connection failure when initialize() fails."""
    mock_mt5.initialize.return_value = False
    mock_mt5.last_error.return_value = "Terminal not running"

    broker = MT5Broker(instrument, mt5_config=mt5_config)
    result = broker.connect()
    assert result is False


@patch("forexgoldbot.broker_mt5.mt5")
def test_connect_fail_symbol(mock_mt5, instrument, mt5_config):
    """Test connection failure when symbol not found."""
    mock_mt5.initialize.return_value = True
    mock_mt5.login.return_value = True
    mock_mt5.symbol_info.return_value = None  # Symbol not found

    broker = MT5Broker(instrument, mt5_config=mt5_config)
    result = broker.connect()
    assert result is False


# ────────────────────────────────────────────────────────────────────────
# Tests: Data fetching (mocked MT5)
# ────────────────────────────────────────────────────────────────────────


@patch("forexgoldbot.broker_mt5.mt5")
def test_get_price(mock_mt5, instrument, mt5_config):
    """Test get_price returns valid quote."""
    mock_mt5.symbol_info_tick.return_value = MockMT5.symbol_info_tick("EURUSD")

    broker = MT5Broker(instrument, mt5_config=mt5_config)
    broker._connected = True  # Skip connect
    price = broker.get_price()
    assert price is not None
    assert "bid" in price
    assert "ask" in price
    assert "spread" in price
    assert "time" in price


@patch("forexgoldbot.broker_mt5.mt5")
def test_get_data(mock_mt5, instrument, mt5_config):
    """Test get_data fetches OHLC candles."""
    mock_mt5.copy_rates_from_pos.return_value = MockMT5.copy_rates_from_pos("EURUSD", 21, 0, 24)

    broker = MT5Broker(instrument, mt5_config=mt5_config)
    broker._connected = True  # Skip connect
    data = broker.get_data(timeframe=21, bars=24)
    assert not data.empty
    assert len(data) == 24
    assert "Open" in data.columns
    assert "High" in data.columns
    assert "Low" in data.columns
    assert "Close" in data.columns


# ────────────────────────────────────────────────────────────────────────
# Tests: Order execution (mocked MT5)
# ────────────────────────────────────────────────────────────────────────


@patch("forexgoldbot.broker_mt5.mt5")
def test_market_order_success(mock_mt5, instrument, mt5_config):
    """Test successful market order."""
    mock_mt5.symbol_info_tick.return_value = MockMT5.symbol_info_tick("EURUSD")
    mock_mt5.login.return_value = True
    mock_mt5.account_info.return_value = MockMT5.account_info()
    _configure_order_send(mock_mt5)

    broker = MT5Broker(instrument, starting_balance=10000.0, mt5_config=mt5_config)
    broker._connected = True  # Skip connect

    pos = broker.market_order("BUY", 0.1, 1.08, 1.07, 1.09)
    assert pos is not None
    assert pos.side == "BUY"
    assert pos.units == 0.1
    assert len(broker._local_positions) == 1


@patch("forexgoldbot.broker_mt5.mt5")
def test_market_order_invalid_units(mock_mt5, instrument, mt5_config):
    """Test market order with invalid units returns None."""
    broker = MT5Broker(instrument, mt5_config=mt5_config)
    broker._connected = True
    pos = broker.market_order("BUY", 0.0, 1.08, 1.07, 1.09)
    assert pos is None


# ────────────────────────────────────────────────────────────────────────
# Tests: Position management (mocked MT5)
# ────────────────────────────────────────────────────────────────────────


@patch("forexgoldbot.broker_mt5.mt5")
def test_get_positions(mock_mt5, instrument, mt5_config):
    """Test get_positions returns cached positions."""
    mock_mt5.symbol_info_tick.return_value = MockMT5.symbol_info_tick("EURUSD")
    _configure_order_send(mock_mt5, order_id=123456)

    broker = MT5Broker(instrument, mt5_config=mt5_config)
    broker._connected = True

    # Add a mock position
    pos = broker.market_order("BUY", 0.1, 1.08, 1.07, 1.09)
    assert pos is not None

    mock_mt5.positions_get.return_value = [
        MagicMock(
            ticket=int(pos.id),
            symbol="EURUSD",
            type=mock_mt5.ORDER_TYPE_BUY,
            volume=0.1,
            price_open=1.08,
            sl=1.07,
            tp=1.09,
            time=pos.open_time,
            magic=mt5_config.magic_number,
        )
    ]

    positions = broker.get_positions()
    assert len(positions) == 1
    assert positions[0].id == pos.id


@patch("forexgoldbot.broker_mt5.mt5")
def test_close_position(mock_mt5, instrument, mt5_config):
    """Test close_position removes position."""
    mock_mt5.symbol_info_tick.return_value = MockMT5.symbol_info_tick("EURUSD")
    _configure_order_send(mock_mt5, order_id=123456)

    broker = MT5Broker(instrument, mt5_config=mt5_config)
    broker._connected = True

    pos = broker.market_order("BUY", 0.1, 1.08, 1.07, 1.09)
    assert pos is not None
    assert len(broker._local_positions) == 1

    result = broker.close_position(pos)
    assert result is True
    assert len(broker._local_positions) == 0


@patch("forexgoldbot.broker_mt5.mt5")
def test_close_all(mock_mt5, instrument, mt5_config):
    """Test close_all removes all positions."""
    mock_mt5.symbol_info_tick.return_value = MockMT5.symbol_info_tick("EURUSD")
    _configure_order_send(mock_mt5, order_id=123456)

    broker = MT5Broker(instrument, mt5_config=mt5_config)
    broker._connected = True

    # Add multiple positions
    broker.market_order("BUY", 0.1, 1.08, 1.07, 1.09)
    broker.market_order("SELL", 0.1, 1.08, 1.07, 1.09)
    assert len(broker._local_positions) == 2

    mock_mt5.positions_get.return_value = ()
    broker.close_all()
    assert len(broker._local_positions) == 0


@patch("forexgoldbot.broker_mt5.mt5")
def test_close_all_preserves_unconfirmed_positions(mock_mt5, instrument, mt5_config):
    mock_mt5.symbol_info_tick.return_value = MockMT5.symbol_info_tick("EURUSD")
    broker = MT5Broker(instrument, mt5_config=mt5_config)
    broker._connected = True
    for ticket in (123456, 123457):
        _configure_order_send(mock_mt5, order_id=ticket)
        broker.market_order("BUY", 0.1, 1.08, 1.07, 1.09)

    mock_mt5.positions_get.return_value = None
    broker.close_all()
    assert len(broker._local_positions) == 2

    mock_mt5.positions_get.return_value = [
        MagicMock(ticket=int(p.id), symbol=p.symbol, magic=mt5_config.magic_number,
                  type=mock_mt5.ORDER_TYPE_BUY, volume=p.units, price_open=p.entry_price,
                  sl=p.stop_loss, tp=p.take_profit)
        for p in broker._local_positions
    ]
    mock_mt5.order_send.side_effect = [
        MagicMock(retcode=-1), MagicMock(retcode=mock_mt5.TRADE_RETCODE_OK)
    ]
    broker.close_all()
    assert [p.id for p in broker._local_positions] == ["123456"]


# ────────────────────────────────────────────────────────────────────────
# Tests: Account info (mocked MT5)
# ────────────────────────────────────────────────────────────────────────


@patch("forexgoldbot.broker_mt5.mt5")
def test_get_account_info(mock_mt5, instrument, mt5_config):
    """Test get_account_info returns account details."""
    mock_mt5.account_info.return_value = MockMT5.account_info()

    broker = MT5Broker(instrument, mt5_config=mt5_config)
    broker._connected = True
    broker._sync_account_info()

    info = broker.get_account_info()
    assert info is not None
    assert "balance" in info
    assert "equity" in info
    assert info["balance"] == 10000.0
    assert info["leverage"] == mock_mt5.account_info.return_value.leverage


# ────────────────────────────────────────────────────────────────────────
# Tests: Disconnect
# ────────────────────────────────────────────────────────────────────────


@patch("forexgoldbot.broker_mt5.mt5")
def test_disconnect(mock_mt5, instrument, mt5_config):
    """Test disconnect sets _connected to False."""
    mock_mt5.initialize.return_value = True
    mock_mt5.login.return_value = True
    mock_mt5.symbol_info.return_value = MockMT5.symbol_info("EURUSD")
    mock_mt5.account_info.return_value = MockMT5.account_info()

    broker = MT5Broker(instrument, mt5_config=mt5_config)
    broker.connect()
    assert broker.is_connected()

    broker.disconnect()
    assert not broker.is_connected()
