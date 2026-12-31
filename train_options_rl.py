"""Prepare Options RL data and evaluate frozen policies in purged research folds."""

from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np

from options_probability_calibration import write_probability_log
from options_rl_rules import RESEARCH, MarketPolicy, RiskLimits, finite, observed_spread, research_overrides
from options_walk_forward import Window, score_trades, walk_forward


LAKE_ROOT = Path("I:/TradingData/parquet_catalog")
FEATURE_LOOKBACK = 200
INPUT_BAR_HISTORY = timedelta(minutes=2)
REQUIRED_COLUMNS = {
    "underlying", "symbol", "timestamp", "expiry_timestamp", "opt_type",
    "close", "bid", "ask", "price_source", "volume", "underlying_close", "underlying_timestamp",
    "iv", "delta", "theta", "quality_flags", "year", "month",
}


def prepare_options_rl_dataset(
    underlying: str,
    year: int,
    month: int,
    delta_min: float = RESEARCH.min_abs_delta,
    delta_max: float = RESEARCH.max_abs_delta,
    min_dte: float = RESEARCH.min_dte,
    max_dte: float = RESEARCH.max_dte,
    *,
    lake_root: Path | None = None,
    allow_0dte: bool = RESEARCH.allow_0dte,
    allow_assumed_expiry: bool = False,
    allow_unverified_actions: bool = False,
    allow_close_fallback: bool = False,
    volume_policy: str = "require_positive",
) -> dict:
    import polars as pl

    root = LAKE_ROOT if lake_root is None else Path(lake_root)
    policy = MarketPolicy(
        min_dte=min_dte, max_dte=max_dte, allow_0dte=allow_0dte,
        allow_assumed_expiry=allow_assumed_expiry, allow_unverified_actions=allow_unverified_actions,
        allow_close_fallback=allow_close_fallback, volume_policy=volume_policy,
    )
    if not 0 <= delta_min <= delta_max <= 1:
        raise ValueError("Require a valid absolute delta range")
    scan = pl.scan_parquet(str(root / "options_enriched_1m" / "**" / "*.parquet"),
                           hive_partitioning=True)
    missing = REQUIRED_COLUMNS - set(scan.collect_schema().names())
    if missing:
        raise ValueError(f"Enriched data is missing required columns: {', '.join(sorted(missing))}")
    rows = scan.filter(
        (pl.col("underlying") == underlying) & (pl.col("year") == year) & (pl.col("month") == month)
    ).select(sorted(REQUIRED_COLUMNS)).collect().iter_rows(named=True)

    timeline = set()
    market = defaultdict(dict)
    rejected = Counter()
    flag_counts = Counter()
    seen = set()
    for row in rows:
        timestamp = row["timestamp"]
        if timestamp is None or timestamp.utcoffset() is None:
            rejected["invalid_timestamp"] += 1
            continue
        timeline.add(timestamp)
        flags = row["quality_flags"]
        if isinstance(flags, (list, tuple)):
            flag_counts.update(flag for flag in flags if isinstance(flag, str))
        symbol = row["symbol"]
        key = (timestamp, symbol)
        if key in seen:
            market[timestamp].pop(symbol, None)
            rejected["duplicate_dataset_row"] += 1
            continue
        seen.add(key)
        reason = policy.reject_reason(row)
        if reason:
            rejected[reason] += 1
        else:
            market[timestamp][symbol] = row

    timestamps = sorted(timeline)
    candidates = []
    for timestamp in timestamps:
        by_side = {}
        rows_at_time = market[timestamp].values()
        eligible = (
            row for row in rows_at_time if delta_min <= abs(row["delta"]) <= delta_max
            and policy.permits_expiry(timestamp, row["expiry_timestamp"])
            and (policy.quote_source(row) != "observed_quote"
                 or observed_spread(row["bid"], row["ask"]) < RESEARCH.max_entry_spread)
        )
        for row in sorted(eligible, key=selection_key):
            by_side.setdefault(row["opt_type"], row["symbol"])
        candidates.append(by_side)

    suggested = {
        f"{option}=True": flag_counts[flag]
        for flag, option in (("corporate_actions_unverified", "allow_unverified_actions"),
                             ("expiry_time_assumed", "allow_assumed_expiry"))
        if flag_counts[flag] and not getattr(policy, option)
    }
    if not any(candidates):
        raise ValueError(
            f"No eligible contracts for {underlying} {year}-{month:02d}. "
            f"Quality or liquidity rejections: {dict(rejected)}. "
            f"Observed flags: {dict(flag_counts)}. Research overrides: {research_overrides(policy)}. "
            f"Explicit research opt-ins to review (flag counts, other gates still apply): {suggested}. "
            "Zero eligible contracts is a valid research result."
        )

    return {
        "timestamps": timestamps,
        "features": build_features(timestamps, market, candidates),
        "market": dict(market),
        "candidates": candidates,
        "market_policy": policy,
        "market_overrides": research_overrides(policy),
        "suggested_market_opt_ins": suggested,
        "data_quality_rejections": dict(rejected),
        "quality_flag_counts": dict(flag_counts),
        "c_symbols": [sides.get("C", "") for sides in candidates],
        "p_symbols": [sides.get("P", "") for sides in candidates],
        "c_prices": np.array([market[t].get(s.get("C"), {}).get("close", np.nan)
                              for t, s in zip(timestamps, candidates)], dtype=np.float32),
        "p_prices": np.array([market[t].get(s.get("P"), {}).get("close", np.nan)
                              for t, s in zip(timestamps, candidates)], dtype=np.float32),
        "contract_lookup": {
            (timestamp, symbol): row["close"]
            for timestamp, rows in market.items() for symbol, row in rows.items()
        },
    }


def selection_key(row):
    volume = row["volume"]
    return (
        row["price_source"] != "quote_mid",
        -(volume if finite(volume) else 0),
        abs(abs(row["delta"]) - .45),
        row["symbol"],
    )


def build_features(timestamps, market, candidates):
    features = np.zeros((len(timestamps), 9), dtype=np.float32)
    spots = np.full(len(timestamps), np.nan)
    mean_iv = spots.copy()
    returns = spots.copy()
    for idx, timestamp in enumerate(timestamps):
        rows = market[timestamp]
        if rows:
            # A single stock price is typical. Median is deterministic if sources differ.
            spots[idx] = np.median([row["underlying_close"] for row in rows.values()])
            mean_iv[idx] = np.mean([row["iv"] for row in rows.values()])
        if idx and np.isfinite(spots[idx - 1:idx + 1]).all():
            returns[idx] = np.log(spots[idx] / spots[idx - 1])
        recent_returns = returns[max(0, idx - 13):idx + 1]
        observed = recent_returns[np.isfinite(recent_returns)]
        realized = np.mean(np.abs(observed)) if observed.size else .001
        features[idx, 0] = returns[idx] if np.isfinite(returns[idx]) else 0
        features[idx, 3] = realized

        for column, span in ((1, 50), (2, FEATURE_LOOKBACK)):
            history = spots[max(0, idx - span + 1):idx + 1]
            valid = np.isfinite(history)
            if np.isfinite(spots[idx]):
                weights = (1 - 2 / (span + 1)) ** np.arange(history.size - 1, -1, -1)
                ema = np.average(history[valid], weights=weights[valid])
                features[idx, column] = np.clip(
                    (spots[idx] - ema) / (spots[idx] * realized + 1e-6), -10, 10
                )

        if idx >= 59 and np.isfinite(mean_iv[idx - 59:idx + 1]).all():
            history_iv = mean_iv[idx - 59:idx + 1]
            features[idx, 4] = np.clip((mean_iv[idx] - history_iv.mean()) /
                                       (history_iv.std() + 1e-6), -5, 5)
        for side, delta_col, theta_col in (("C", 5, 7), ("P", 6, 8)):
            symbol = candidates[idx].get(side)
            if symbol:
                features[idx, delta_col] = rows[symbol]["delta"]
                features[idx, theta_col] = rows[symbol]["theta"]
    return features


def evaluate_walk_forward(dataset, fit_policy, *, train_span, test_span, embargo,
                          risk: RiskLimits | None = None, window_size=64, block_size=5,
                          probability_model_id: str | None = None, probability_log_path: Path | None = None):
    """Fit via an injected callback on each purged train episode, then score later rows.

    fit_policy(train_env) returns a decision function taking only a Snapshot.
    This entry point contains no model fitting routine or default strategy.
    """
    from options_rl_env import OptionsTradingEnv

    timestamps = dataset["timestamps"]
    if not isinstance(window_size, int) or not 1 <= window_size < len(timestamps):
        raise ValueError("Observation window must fit the dated dataset")
    if embargo <= timedelta(0):
        raise ValueError("Walk-forward evaluation requires a positive embargo")
    if probability_log_path is not None and Path(probability_log_path).exists():
        raise FileExistsError(f"Probability log already exists: {probability_log_path}")
    risk = risk if risk is not None else RiskLimits()
    # A transition ends at the next observation; an episode is closed at its last outcome.
    decisions = list(range(window_size - 1, len(timestamps) - 1))
    windows = [
        Window(timestamps[max(0, idx - window_size - FEATURE_LOOKBACK + 2)] - INPUT_BAR_HISTORY,
               timestamps[idx], timestamps[idx + 1])
        for idx in decisions
    ]
    trades = []
    probability_entries = []
    fold_reports = []
    fill_counts = Counter()
    max_drawdown = 0.0
    prior_test_env = None
    for train, test in walk_forward(
        windows, start=timestamps[0] - INPUT_BAR_HISTORY, train_span=train_span, test_span=test_span,
        embargo=embargo, end=timestamps[-1] + timedelta(microseconds=1),
    ):
        first_train, last_train = decisions[train[0]], decisions[train[-1]]
        first_test, last_test = decisions[test[0]], decisions[test[-1]]
        train_episode = episode_subset(dataset, first_train, last_train, window_size)
        test_episode = episode_subset(dataset, first_test, last_test, window_size)
        policy = fit_policy(OptionsTradingEnv(train_episode, window_size=window_size, risk=risk))
        env = OptionsTradingEnv(test_episode, window_size=window_size, risk=risk,
                                probability_model_id=probability_model_id)
        if prior_test_env is not None:
            env.continue_from(prior_test_env)
        existing_breaches = {date for date, state in env.daily_report().items() if state["breach"]}
        starting_cash = float(env.cash)
        while not env.done:
            _, _, _, _, info = env.step(policy(env.snapshot()))
            max_drawdown = max(max_drawdown, info["drawdown"])
        trades.extend(env.trades)
        probability_entries.extend({**entry, "split": "out_of_sample", "fold": len(fold_reports) + 1}
                                   for entry in env.probability_entries)
        fill_counts.update(env.events)
        fold_reports.append({
            "train_last_outcome_at": timestamps[last_train + 1],
            "test_first_decision_at": timestamps[first_test],
            "test_last_outcome_at": timestamps[last_test + 1],
            "trades": len(env.trades),
            "starting_cash": starting_cash,
            "ending_cash": float(env.cash),
            "daily_blocked_entries": env.events["daily_loss_entry_blocked"],
            "new_daily_breach_dates": [
                date for date, state in env.daily_report().items()
                if state["breach"] and date not in existing_breaches
            ],
        })
        prior_test_env = env
    if prior_test_env is None:
        raise ValueError("No purged folds fit this dataset and window/embargo settings")
    report = score_trades(trades, starting_equity=risk.initial_balance, block_size=block_size)
    report["max_drawdown"] = max_drawdown
    report["folds"] = fold_reports
    report["execution_events"] = dict(fill_counts)
    daily = prior_test_env.daily_report()
    report["daily_risk"] = daily
    report["daily_breach_dates"] = [date for date, state in daily.items() if state["breach"]]
    report["daily_blocked_entries"] = fill_counts["daily_loss_entry_blocked"]
    report["research_overrides"] = prior_test_env.run_overrides
    report["probability_estimate_calibration"] = "uncalibrated"
    report["probability_entries"] = probability_entries
    report["equity_policy"] = "cash, daily realized PnL and equity peak carried across test folds"
    if probability_log_path is not None:
        write_probability_log(probability_entries, probability_log_path)
    return report


def episode_subset(dataset, first_decision, last_decision, window_size):
    start = first_decision - window_size + 1
    stop = last_decision + 2
    times = dataset["timestamps"][start:stop]
    return {
        "timestamps": times,
        "features": dataset["features"][start:stop].copy(),
        "market": {
            time: {symbol: {**row, "quality_flags": tuple(row["quality_flags"])}
                   for symbol, row in dataset["market"].get(time, {}).items()}
            for time in times
        },
        "candidates": [dict(sides) for sides in dataset["candidates"][start:stop]],
        "market_policy": dataset["market_policy"],
    }


def __getattr__(name):
    if name == "OptionsTradingEnv":
        from options_rl_env import OptionsTradingEnv
        return OptionsTradingEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    print("Offline research module. Use prepare_options_rl_dataset and evaluate_walk_forward with an explicit policy.")
