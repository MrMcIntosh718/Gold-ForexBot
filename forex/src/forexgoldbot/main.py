"""CLI entry point: run a backtest or live trading session."""
import argparse
import json
import time
import logging
import pandas as pd
import numpy as np

from forexgoldbot.config import BotConfig, INSTRUMENTS, MT5Config
from forexgoldbot.data import validate_ohlc
from forexgoldbot.indicators import IndicatorEngine
from forexgoldbot.signals import SignalGenerator
from forexgoldbot.broker import PaperBroker
from forexgoldbot.broker_mt5 import MT5Broker
from forexgoldbot.backtest import Backtester
from forexgoldbot.risk import RiskManager
from forexgoldbot.journal import TradeJournal
from forexgoldbot.live_trader import LiveTrader, run_live_trading

logger = logging.getLogger(__name__)

# ────────────────────────────────────────────────────────────────────────
# Synthetic data generator (for backtesting only)
# ────────────────────────────────────────────────────────────────────────


def make_synthetic_data(symbol: str, start: str, end: str, freq: str = "h") -> pd.DataFrame:
    """
    Generate synthetic OHLC price data for backtesting.

    Args:
        symbol: Trading symbol ("EUR/USD" or "XAU/USD")
        start: Start date (YYYY-MM-DD)
        end: End date (YYYY-MM-DD)
        freq: Date frequency string (default "h" for hourly)

    Returns:
        Validated DataFrame with OHLC columns

    Note:
        Uses a fixed random seed (42) for reproducibility.
        EUR/USD starts around 1.0, XAU/USD starts around 1800.
    """
    dates = pd.date_range(start=start, end=end, freq=freq)
    n = len(dates)

    # Use fixed seed for reproducibility
    rng = np.random.default_rng(42)

    # Generate base price series with random walk
    if symbol == "XAU/USD":
        base = 1800.0 + np.cumsum(rng.normal(0, 0.5, n))
        noise = 0.5
    else:  # EUR/USD
        base = 1.0 + np.cumsum(rng.normal(0, 0.0005, n))
        noise = 0.0005

    open_ = base
    close = base + rng.normal(0, noise, n)

    # Generate high/low with appropriate volatility
    if symbol == "XAU/USD":
        high_noise = 0.3
        low_noise = 0.3
    else:
        high_noise = 0.0002
        low_noise = 0.0002

    high = np.maximum(open_, close) + rng.normal(0, high_noise, n)
    low = np.minimum(open_, close) - rng.normal(0, low_noise, n)

    df = pd.DataFrame({
        "Open": open_,
        "High": high,
        "Low": low,
        "Close": close
    }, index=dates)

    return validate_ohlc(df)


# ────────────────────────────────────────────────────────────────────────
# Backtest mode (unchanged — uses PaperBroker internally)
# ────────────────────────────────────────────────────────────────────────


def run_backtest(symbol: str, strategy: str, start: str, end: str) -> dict:
    """Run a backtest and return performance metrics."""
    cfg = BotConfig()
    cfg.SYMBOL = symbol
    cfg.START_DATE = start
    cfg.END_DATE = end

    print(f"Running backtest for {symbol} using {strategy} strategy...")
    print(f"Period: {cfg.START_DATE} to {cfg.END_DATE}")

    data = make_synthetic_data(symbol, cfg.START_DATE, cfg.END_DATE)

    # Run backtest
    bt = Backtester(data, symbol=symbol, config=cfg)
    result = bt.run(strategy=strategy)

    # Display results
    print("\n" + "=" * 60)
    print(f"Backtest Results: {symbol} - {strategy}")
    print("=" * 60)
    for key, value in result.items():
        print(f"{key}: {value}")
    print("=" * 60)

    return result


# ────────────────────────────────────────────────────────────────────────
# CLI entry point
# ────────────────────────────────────────────────────────────────────────


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="ForexGoldBot - Professional trading bot for Forex & Stocks/Options"
    )

    # ── Mode selection ──────────────────────────────────────────────
    parser.add_argument(
        "--mode",
        default="PAPER",
        choices=["PAPER", "MT5"],
        help="Trading mode: PAPER (default) or MT5 (live Forex trading)",
    )

    # ── Common parameters ──────────────────────────────────────────
    parser.add_argument(
        "--symbol",
        default="EUR/USD",
        choices=["EUR/USD", "XAU/USD"],
        help="Trading symbol (default: EUR/USD)",
    )
    parser.add_argument(
        "--strategy",
        default="CONSENSUS",
        choices=["MACD_CROSSOVER", "BB_REVERSION", "ICHIMOKU_TREND", "CONSENSUS"],
        help="Trading strategy (default: CONSENSUS)",
    )

    # ── Backtest parameters ────────────────────────────────────────
    parser.add_argument(
        "--start",
        default="2022-01-01",
        help="Backtest start date (YYYY-MM-DD). Default: 2022-01-01",
    )
    parser.add_argument(
        "--end",
        default="2022-06-30",
        help="Backtest end date (YYYY-MM-DD). Default: 2022-06-30",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=10000.0,
        help="Starting capital for backtest (default: 10000)",
    )

    # ── Live trading parameters ────────────────────────────────────
    parser.add_argument(
        "--timeframe",
        type=int,
        default=21,  # MT5_TIMEFRAME_H1
        help="MT5 timeframe constant (default: 21 = H1)",
    )
    parser.add_argument(
        "--loop-interval",
        type=float,
        default=60.0,
        help="Seconds between live trading loop iterations (default: 60)",
    )
    parser.add_argument(
        "--max-hours",
        type=int,
        default=8,
        help="Max continuous run hours before auto-stop (default: 8)",
    )

    # ── Logging ────────────────────────────────────────────────────
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # ── Route to correct mode ──────────────────────────────────────
    if args.mode == "MT5":
        # Live trading mode
        run_live_trading(
            symbol=args.symbol,
            strategy=args.strategy,
            timeframe=args.timeframe,
            loop_interval_s=args.loop_interval,
            max_hours=args.max_hours,
        )
    else:
        # Backtest mode (default)
        run_backtest(
            symbol=args.symbol,
            strategy=args.strategy,
            start=args.start,
            end=args.end,
        )


if __name__ == "__main__":
    main()
