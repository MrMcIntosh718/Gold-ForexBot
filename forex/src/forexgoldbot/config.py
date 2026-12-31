"""Central configuration and instrument specifications."""
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class InstrumentSpec:
    """
    Instrument-specific contract and pricing rules.
    
    Attributes:
        symbol: Trading pair or asset (e.g., "EUR/USD", "XAU/USD")
        pip_size: Value of one pip in price units
        contract_size: Units per lot (e.g., 100,000 for EUR/USD, 100 for XAU)
        quote_currency: Currency being traded (default USD)
        account_currency: Account currency (default USD)
        quote_to_account_rate: Conversion rate from quote to account currency
        max_units: Maximum lots per trade
        spread: Bid-ask spread in price units
        slippage: Expected slippage in price units
    """
    symbol: str
    pip_size: float
    contract_size: float          # units (e.g. oz, base currency units) per 1 lot
    quote_currency: str = "USD"
    account_currency: str = "USD"
    quote_to_account_rate: float = 1.0   # conversion from quote currency to account currency
    max_units: float = 10.0              # max lots/units per trade
    spread: float = 0.0001               # bid-ask spread in price units
    slippage: float = 0.00005            # expected slippage in price units


INSTRUMENTS: Dict[str, InstrumentSpec] = {
    "EUR/USD": InstrumentSpec(
        symbol="EUR/USD", 
        pip_size=0.0001, 
        contract_size=100000.0,
        spread=0.0001, 
        slippage=0.00002, 
        max_units=5.0,
    ),
    "XAU/USD": InstrumentSpec(
        symbol="XAU/USD", 
        pip_size=0.01, 
        contract_size=100.0,
        spread=0.30, 
        slippage=0.10, 
        max_units=2.0,
    ),
}


@dataclass
class BotConfig:
    """
    Trading bot configuration parameters.
    
    Attributes:
        SYMBOL: Default trading symbol
        START_DATE: Backtest/trading start date (YYYY-MM-DD)
        END_DATE: Backtest/trading end date (YYYY-MM-DD)
        CAPITAL: Starting capital for paper trading
        RISK_PERC: Risk per trade as percentage of capital (default 1%)
        MAX_DAILY_LOSS_PERC: Maximum daily loss as percentage of capital (default 3%)
        ATR_PERIOD: Period for ATR calculation (Wilder's method)
        MACD_FAST: Fast EMA period for MACD
        MACD_SLOW: Slow EMA period for MACD
        MACD_SIGNAL: Signal line EMA period for MACD
        BB_WINDOW: Bollinger Bands window
        ICHIMOKU_TENKAN_PERIOD: Tenkan-sen (Conversion Line) period
        ICHIMOKU_KIJUN_PERIOD: Kijun-sen (Base Line) period
        STOCHASTIC_WINDOW: Stochastic oscillator window
        JOURNAL_PATH: Path to trade journal file
        params: Additional custom parameters as dictionary
    """
    SYMBOL = "EUR/USD"
    START_DATE = "2022-01-01"
    END_DATE = "2022-06-30"
    CAPITAL = 10000.0
    RISK_PERC = 0.01              # Risk 1% per trade
    MAX_DAILY_LOSS_PERC = 0.03   # Stop trading if down 3% in a day
    ATR_PERIOD = 14
    MACD_FAST = 12
    MACD_SLOW = 26
    MACD_SIGNAL = 9
    BB_WINDOW = 20
    ICHIMOKU_TENKAN_PERIOD = 9
    ICHIMOKU_KIJUN_PERIOD = 26
    STOCHASTIC_WINDOW = 14
    JOURNAL_PATH = "data/trade_journal.jsonl"
    params: Dict[str, float] = field(default_factory=dict)


# ────────────────────────────────────────────────────────────────────────
# MT5-specific configuration
# ────────────────────────────────────────────────────────────────────────

@dataclass
class MT5Config:
    """
    MetaTrader 5 connection and trading parameters.
    
    Attributes:
        symbol: MT5 symbol name (e.g., "EURUSD", "XAUUSD" without slash)
        timeframe: MT5 timeframe constant (e.g., MT5_TIMEFRAME_H1)
        magic_number: Unique identifier for this bot's positions
        account_id: MT5 account ID (None = auto-select first available)
        login: MT5 account login (optional, explicit login)
        password: MT5 account password (optional)
        server: MT5 trading server (optional, auto-detected if not provided)
        slippage_pts: Slippage tolerance in points (0.5 points default)
        max_retries: Max retries on order send failures
        retry_delay_s: Delay between retries in seconds
    """
    # MT5 symbol names (remove "/" from config SYMBOL)
    symbol: str = "EURUSD"          # "EUR/USD" -> "EURUSD"
    timeframe: int = 21             # MT5_TIMEFRAME_H1 enum value
    
    magic_number: int = 42          # Unique ID for position tracking
    account_id: int = None          # None = auto-select
    login: str = ""
    password: str = ""
    server: str = ""                # "" = auto-detect
    
    slippage_pts: int = 0         # 0 = auto (MT5 default)
    max_retries: int = 3          # Max retries on failed orders
    retry_delay_s: float = 0.5    # Delay between retries


# ────────────────────────────────────────────────────────────────────────
# Robinhood-specific configuration (Phase 2)
# ────────────────────────────────────────────────────────────────────────

@dataclass
class RobinhoodConfig:
    """
    Robinhood API configuration parameters.
    
    Attributes:
        username: Robinhood account username/email
        password: Robinhood account password
        qtoken: Quick Token for API access (optional, generated via login)
        symbol: Stock symbol or options symbol
    """
    username: str = ""
    password: str = ""
    qtoken: str = ""
    symbol: str = ""
