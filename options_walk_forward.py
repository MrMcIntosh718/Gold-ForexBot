"""Walk-forward building blocks for offline research with observed quotes."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from random import Random
from statistics import mean, quantiles


@dataclass(frozen=True)
class Window:
    feature_start: datetime
    decision_at: datetime
    outcome_at: datetime

    def __post_init__(self):
        times = (self.feature_start, self.decision_at, self.outcome_at)
        if any(value.utcoffset() is None for value in times):
            raise ValueError("Window timestamps must include time zones")
        if not self.feature_start <= self.decision_at < self.outcome_at:
            raise ValueError("Invalid feature, decision, and outcome ordering")


def walk_forward(windows, *, start, train_span, test_span, embargo, end):
    """Yield expanding train / disjoint test indices using explicit information windows."""
    if min(train_span, test_span) <= timedelta(0) or embargo < timedelta(0):
        raise ValueError("Invalid fold lengths or embargo")
    if start.utcoffset() is None or end.utcoffset() is None or end <= start:
        raise ValueError("Use an ordered, time-zone-aware research period")
    ordered = sorted(enumerate(windows), key=lambda item: item[1].decision_at)
    test_start = start + train_span
    while test_start + test_span <= end:
        test_end = test_start + test_span
        test = [
            idx for idx, window in ordered
            if test_start <= window.decision_at and window.outcome_at < test_end
        ]
        if test:
            earliest_test_feature = min(windows[idx].feature_start for idx in test)
            train_cutoff = min(test_start, earliest_test_feature) - embargo
            train = [
                idx for idx, window in ordered
                if start <= window.feature_start and window.outcome_at < train_cutoff
            ]
            if train:
                yield train, test
        test_start = test_end


@dataclass(frozen=True)
class Quote:
    timestamp: datetime
    symbol: str
    bid: float
    ask: float

    def __post_init__(self):
        if self.timestamp.utcoffset() is None or not self.symbol:
            raise ValueError("Quote needs a contract and a time zone")
        if not (isfinite(self.bid) and isfinite(self.ask) and 0 < self.bid < self.ask):
            raise ValueError("Evaluation needs a valid observed spread")


@dataclass(frozen=True)
class ClosedTrade:
    entered_at: datetime
    exited_at: datetime
    pnl: float


def simulate_long(entry: Quote, exit_: Quote, *, decision_at: datetime,
                  exit_decision_at: datetime, contracts: int,
                  max_premium_loss: float, max_total_spend: float,
                  estimated_profit_probability: float,
                  fee_per_contract: float, adverse_slippage: float) -> ClosedTrade:
    """Price a predeclared same-contract round trip using later bid/ask quotes."""
    if entry.symbol != exit_.symbol or not decision_at < entry.timestamp <= exit_decision_at < exit_.timestamp:
        raise ValueError("Use later quotes from the same contract for each decision")
    costs = (max_premium_loss, max_total_spend, fee_per_contract, adverse_slippage)
    if not all(isfinite(cost) and cost >= 0 for cost in costs):
        raise ValueError("Spend, loss, fees, and slippage must be finite and nonnegative")
    if not isinstance(contracts, int) or not 5 <= contracts <= 10:
        raise ValueError("Research sizing requires 5 to 10 contracts")
    if not 0.60 < estimated_profit_probability <= 1:
        raise ValueError("A pre-entry probability estimate over 60% is required")
    mid = entry.bid + (entry.ask - entry.bid) / 2
    if (entry.ask - entry.bid) / mid >= 0.05:
        raise ValueError("Entry spread must be under 5%")
    debit = ((entry.ask + adverse_slippage) * 100 + fee_per_contract) * contracts
    if debit > min(max_premium_loss, max_total_spend, 300):
        raise ValueError("Entry exceeds permitted premium loss or spend")
    credit = (max(0.0, exit_.bid - adverse_slippage) * 100 - fee_per_contract) * contracts
    return ClosedTrade(entry.timestamp, exit_.timestamp, credit - debit)


def score_trades(trades, *, starting_equity, block_size=5, seed=42):
    """Closed-equity drawdown and 95% block-bootstrap intervals for OOS trades."""
    if not isfinite(starting_equity) or starting_equity <= 0 or block_size < 1:
        raise ValueError("Starting equity and block size must be positive")
    trades = sorted(trades, key=lambda trade: trade.entered_at)
    equity = peak = starting_equity
    drawdown = 0.0
    previous_exit = None
    for trade in trades:
        if (not isfinite(trade.pnl) or trade.entered_at >= trade.exited_at
                or (previous_exit is not None and trade.entered_at < previous_exit)):
            raise ValueError("Expected finite, non-overlapping closed trades")
        previous_exit = trade.exited_at
        equity += trade.pnl
        peak = max(peak, equity)
        drawdown = max(drawdown, (peak - equity) / peak)

    pnl = [trade.pnl for trade in trades]
    result = {
        "trade_count": len(pnl),
        "win_rate": mean(value > 0 for value in pnl) if pnl else None,
        "expectancy_dollars": mean(pnl) if pnl else None,
        "max_drawdown": drawdown,
        "win_rate_ci95": None,
        "expectancy_ci95_dollars": None,
    }
    if len(pnl) // block_size >= 8:
        rng = Random(seed)
        win_samples, pnl_samples = [], []
        for _ in range(2000):
            sample = []
            while len(sample) < len(pnl):
                start = rng.randrange(len(pnl) - block_size + 1)
                sample.extend(pnl[start:start + block_size])
            sample = sample[:len(pnl)]
            win_samples.append(mean(value > 0 for value in sample))
            pnl_samples.append(mean(sample))
        for key, samples in (("win_rate_ci95", win_samples), ("expectancy_ci95_dollars", pnl_samples)):
            percentiles = quantiles(samples, n=100, method="inclusive")
            result[key] = ((percentiles[1] + percentiles[2]) / 2,
                           (percentiles[96] + percentiles[97]) / 2)
    return result
