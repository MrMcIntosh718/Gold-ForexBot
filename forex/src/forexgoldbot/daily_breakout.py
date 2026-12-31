"""Offline daily breakout basket. Supply aligned, ascending daily OHLC frames."""
from dataclasses import dataclass
from math import inf, isfinite

import numpy as np
import pandas as pd

from .broker import PaperBroker, Trade
from .config import INSTRUMENTS, InstrumentSpec
from .indicators import wilder_atr


@dataclass
class Result:
    trades: list[Trade]
    equity: pd.Series
    trade_count: int
    win_rate: float
    expectancy: float
    profit_factor: float | None
    max_drawdown: float


def signals(bars: pd.DataFrame, ema_filter: bool = True) -> pd.DataFrame:
    """Each row contains only information available before that day's open."""
    high, low, close = bars.High, bars.Low, bars.Close
    buy = close > high.rolling(50).max().shift()
    sell = close < low.rolling(50).min().shift()
    if ema_filter:
        ema = close.ewm(span=200, adjust=False, min_periods=200).mean()
        buy &= close > ema
        sell &= close < ema
    return pd.DataFrame({
        "direction": buy.astype(int) - sell.astype(int),
        "distance": 2 * wilder_atr(high, low, close, 14),
        "floor": low.rolling(20).min(),
        "ceiling": high.rolling(20).max(),
    }).shift()


def _day(broker, bar, signal, budget, date, last):
    spec = broker.instrument
    opening = float(bar.Open)
    if not broker.positions and budget > 0 and signal.distance > 0:
        direction = signal.direction
        if direction in (-1, 1):
            side = "BUY" if direction == 1 else "SELL"
            entry = broker._exec_price(side, opening)
            stop = entry - direction * signal.distance
            # Stop is measured from the actual fill. Budget for exit costs too.
            loss_per_lot = ((signal.distance + spec.spread / 2 + spec.slippage)
                            * spec.contract_size * spec.quote_to_account_rate)
            lots = min(spec.max_units, budget / loss_per_lot)
            broker.market_order(side, lots, opening, stop, direction * inf, date)

    if broker.positions:
        pos = broker.positions[0]
        # On gaps use the worse opening price instead of the missed stop.
        if pos.side == "BUY":
            pos.stop_loss = min(opening, max(pos.stop_loss, signal.floor))
        else:
            pos.stop_loss = max(opening, min(pos.stop_loss, signal.ceiling))
        broker.update_market(bar.to_dict(), date)
        if last:
            broker.close_all(float(bar.Close), date)
    return broker.equity if broker.positions else broker.balance


def run_basket(data: dict[str, pd.DataFrame], *, ema_filter: bool = True,
               capital: float = 10_000, specs: dict[str, InstrumentSpec] = INSTRUMENTS
               ) -> Result:
    """One position per symbol. Win rate and drawdown are positive fractions."""
    if not data or not isfinite(capital) or capital <= 0:
        raise ValueError("Supply daily data and positive capital")
    dates = next(iter(data.values())).index
    if (dates.empty or not dates.is_unique or not dates.is_monotonic_increasing
            or not isinstance(dates, pd.DatetimeIndex) or not dates.normalize().is_unique):
        raise ValueError("Expected sorted, unique daily dates")
    brokers, prepared = {}, {}
    for symbol, frame in data.items():
        bars = frame[["Open", "High", "Low", "Close"]].astype(float)
        if (not dates.equals(bars.index) or not np.isfinite(bars.values).all()
                or (bars.Low <= 0).any() or (bars.High < bars.max(axis=1)).any()
                or (bars.Low > bars.min(axis=1)).any()):
            raise ValueError(f"Invalid or unaligned daily bars for {symbol}")
        spec = specs[symbol]
        if not all(isfinite(x) and x > 0 for x in
                   (spec.slippage, spec.contract_size, spec.max_units, spec.quote_to_account_rate)
                   ) or not isfinite(spec.spread):
            raise ValueError("Positive slippage and valid contract terms required")
        brokers[symbol] = PaperBroker(spec, starting_balance=0.0)
        prepared[symbol] = (bars, signals(bars, ema_filter))
    if len({b.instrument.account_currency for b in brokers.values()}) != 1:
        raise ValueError("Use a common account currency")

    # Brokers track P&L only. All orders on a date share yesterday's equity.
    equity = capital
    curve = []
    for i, date in enumerate(dates):
        budget = equity * 0.005
        equity = capital + sum(
            _day(brokers[s], bars.iloc[i], sig.iloc[i], budget, date, i == len(dates) - 1)
            for s, (bars, sig) in prepared.items()
        )
        curve.append(equity)

    trades = sorted((t for b in brokers.values() for t in b.get_trades()),
                    key=lambda t: t.close_time)
    pnl = [t.pnl for t in trades]
    wins = [p for p in pnl if p > 0]
    losses = -sum(p for p in pnl if p < 0)
    factor = sum(wins) / losses if losses else (inf if wins else None)
    values = pd.Series(curve, index=dates, name="equity")
    drawdown = 1 - values / values.cummax().clip(lower=capital)
    n = len(pnl)
    return Result(trades, values, n, len(wins) / n if n else 0,
                  sum(pnl) / n if n else 0, factor, float(drawdown.max()))
