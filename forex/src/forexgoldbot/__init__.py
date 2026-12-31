"""ForexGoldBot — professional trading bot for Forex and Stocks/Options."""
from .config import BotConfig, INSTRUMENTS, InstrumentSpec, MT5Config, RobinhoodConfig
from .data import validate_ohlc
from .indicators import IndicatorEngine, wilder_atr
from .signals import SignalGenerator
from .risk import RiskManager
from .broker import BaseBroker, Position, Trade, PaperBroker
from .broker_mt5 import MT5Broker
from .backtest import Backtester
from .journal import TradeJournal
from .live_trader import LiveTrader, run_live_trading
from .main import main

__all__ = [
    # Config
    "BotConfig",
    "INSTRUMENTS",
    "InstrumentSpec",
    "MT5Config",
    "RobinhoodConfig",
    # Data
    "validate_ohlc",
    # Indicators
    "IndicatorEngine",
    "wilder_atr",
    # Signals
    "SignalGenerator",
    # Risk
    "RiskManager",
    # Broker
    "BaseBroker",
    "Position",
    "Trade",
    "PaperBroker",
    "MT5Broker",
    # Backtest
    "Backtester",
    # Journal
    "TradeJournal",
    # Live trading
    "LiveTrader",
    "run_live_trading",
    # CLI
    "main",
]
