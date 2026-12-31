# ForexGoldBot

A professional trading bot for EUR/USD and XAU/USD (Gold) with paper trading, backtesting capabilities, and comprehensive risk management.

## Features

- ✅ **Paper Trading**: Simulated broker with realistic spread, slippage, and SL/TP execution
- ✅ **Backtesting**: Historical simulation with performance metrics
- ✅ **Risk Management**: Instrument-aware position sizing, daily loss limits, ATR-based stops
- ✅ **Multiple Strategies**: MACD Crossover, Bollinger Bands Reversion, Ichimoku Trend, or Consensus voting
- ✅ **Trade Journal**: Persistent JSONL logging of all trades
- ✅ **Comprehensive Tests**: Full test suite with edge case coverage

## Installation

```bash
# Navigate to project directory
cd "D:/Projects&Ideas/ForexGoldBot Home/ForexGoldBot"

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Run Backtest (EUR/USD)
```bash
PYTHONPATH=src python -m forexgoldbot.main --symbol EUR/USD --strategy CONSENSUS
```

### Run Backtest (XAU/USD / Gold)
```bash
PYTHONPATH=src python -m forexgoldbot.main --symbol XAU/USD --strategy CONSENSUS
```

### Available Strategies
- `MACD_CROSSOVER`: Classic MACD crossover strategy
- `BB_REVERSION`: Bollinger Bands mean reversion
- `ICHIMOKU_TREND`: Ichimoku Cloud trend following
- `CONSENSUS`: Votes from all three strategies (majority wins)

### Run Tests
```bash
PYTHONPATH=src pytest -v
```

## Project Structure

```
ForexGoldBot/
├── src/forexgoldbot/
│   ├── __init__.py          # Package initialization
│   ├── main.py              # CLI entry point with synthetic data generation
│   ├── config.py            # Configuration & instrument specifications
│   ├── data.py              # OHLC validation utilities
│   ├── indicators.py        # Technical indicators (Wilder ATR, MACD, BB, Ichimoku)
│   ├── signals.py           # Strategy signal generation
│   ├── risk.py              # Risk management (position sizing, daily limits)
│   ├── broker.py            # Paper trading simulation engine
│   ├── backtest.py          # Historical backtesting engine
│   └── journal.py           # Trade logging (JSONL format)
├── tests/                   # Comprehensive test suite
│   ├── test_backtest.py    # Backtester integration tests
│   ├── test_broker.py      # Paper broker unit tests
│   ├── test_data.py        # OHLC validation tests
│   ├── test_indicators.py  # Technical indicator tests
│   ├── test_risk.py        # Risk management tests
│   └── test_signals.py     # Strategy signal generation tests
├── pyproject.toml          # Project metadata (setuptools)
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## Configuration

### Default Settings (`config.py`)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `SYMBOL` | EUR/USD | Trading instrument |
| `START_DATE` | 2022-01-01 | Backtest start date |
| `END_DATE` | 2022-06-30 | Backtest end date |
| `CAPITAL` | $10,000 | Starting capital |
| `RISK_PERC` | 1% | Risk per trade (of capital) |
| `MAX_DAILY_LOSS_PERC` | 3% | Max daily loss before stop |
| `ATR_PERIOD` | 14 | ATR calculation period |

### Instrument Specifications

#### EUR/USD
- Contract Size: 100,000 units per lot
- Pip Size: 0.0001
- Spread: 0.0001 (1 pip)
- Max Units: 5 lots
- Account Currency: USD

#### XAU/USD (Gold)
- Contract Size: 100 oz per lot
- Pip Size: 0.01
- Spread: 0.30 (30 pips)
- Max Units: 2 lots
- Account Currency: USD

## Risk Management

### Position Sizing
Position size is calculated based on:
```python
units = (capital × risk_percentage) / (ATR_distance × contract_size × quote_rate)
```

### Safety Features
1. **Daily Loss Limit**: Stops trading if daily loss exceeds 3% of capital
2. **Max Position Cap**: Respects instrument-specific maximum lots
3. **Affordable Units Check**: Prevents over-leveraging based on available capital
4. **ATR-Based Stops**: All positions use ATR for stop-loss calculation

### Stop Loss & Take Profit
- Default SL: 1.5× ATR from entry
- Default TP: 2× ATR from entry (2:1 reward:risk ratio)

## Performance Metrics

The backtester reports:
- **Total Trades**: Number of completed trades
- **Win Rate**: Percentage of profitable trades
- **Net Profit**: Total PnL in account currency
- **Profit Factor**: Gross profit / gross loss
- **Max Drawdown**: Largest peak-to-trough decline
- **Final Balance**: Ending capital after all trades

## Technical Indicators

### Wilder's ATR
Exponential weighted average of True Range using Wilder's smoothing method.

### MACD (Moving Average Convergence Divergence)
Standard MACD with configurable fast/slow periods and signal line.

### Bollinger Bands
Upper/lower bands based on rolling mean ± 2 standard deviations.

### Ichimoku Cloud
Complete Ichimoku system including Tenkan-sen, Kijun-sen, Senkou Span A/B.

## Testing

Run all tests:
```bash
PYTHONPATH=src pytest -v
```

Test coverage includes:
- ✅ All indicator calculations (ATR, MACD, BB, Ichimoku)
- ✅ Signal generation for all strategies
- ✅ Broker order execution and SL/TP triggers
- ✅ Risk management edge cases
- ✅ Data validation error handling
- ✅ Backtest integration tests

## Example Output

```
Running backtest for EUR/USD using CONSENSUS strategy...
Period: 2022-01-01 to 2022-06-30

============================================================
Backtest Results: EUR/USD - CONSENSUS
============================================================
total_trades: 47
win_rate: 0.5532
net_profit: 1247.83
profit_factor: 1.8923
max_drawdown: 0.0421
final_balance: 11247.83
final_equity: 11247.83
============================================================
```

## Milestones Implemented

1. ✅ **Reliability & Risk Controls**: OHLC validation, Wilder ATR, position-size caps, max daily loss
2. ✅ **Paper Trading**: Simulated broker, order management, SL/TP execution, spread & slippage, trade journal
3. ✅ **Backtesting**: Historical simulation, drawdown analysis, win rate, profit factor, strategy comparison
4. ✅ **Instrument-Aware Sizing**: EUR/USD and XAU/USD contract/currency rules properly handled

## Code Improvements Made

### Fixed Issues:
1. **Removed duplicate code** in `backtest.py` - now uses existing `IndicatorEngine` and `SignalGenerator` classes
2. **Added input validation** in `broker.py` - handles NaN, inf, and invalid prices gracefully
3. **Improved type hints** across all modules for better IDE support
4. **Enhanced documentation** with docstrings explaining each function's purpose
5. **Better error handling** throughout the codebase

### Added Features:
1. **Comprehensive test suite** - 60+ tests covering edge cases and integration scenarios
2. **New `get_all_signals()` method** in SignalGenerator for debugging
3. **Equity curve tracking** via `get_equity_curve()` method
4. **Journal clear functionality** to reset trade logs

## License

This project is for educational purposes. Trading involves risk - use responsibly!

## Contributing

Feel free to submit issues or pull requests for improvements!