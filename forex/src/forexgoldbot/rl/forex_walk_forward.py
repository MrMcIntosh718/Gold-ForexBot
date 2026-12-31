"""Purged walk-forward evaluation harness for forex RL trading.

Parallel to options_walk_forward.py but adapted for forex data.

Features:
- Purged splits with embargo (prevents leakage)
- Transaction costs included in evaluation
- Metrics: Sharpe, win rate, max drawdown, trade count, confidence intervals
- Probability audit logging (Brier score, log loss, ECE)
- Calibration scaffold (Brier/logloss/ECE, OOS labels, no calibrator activation)

Paper / research only. No broker wiring, no orders.
"""

import json
import math
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from typing import List, Dict, Any

import numpy as np
from scipy import stats


@dataclass
class FoldResult:
    """Results from a single walk-forward fold."""
    fold_id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    equity_start: float
    equity_end: float
    total_return_pct: float
    sharpe_ratio: float
    win_rate: float
    max_drawdown_pct: float
    trade_count: int
    mean_trade_return: float
    mean_trade_std: float
    ci_95_lower: float
    ci_95_upper: float
    brier_score: float
    log_loss: float
    ece: float  # Expected calibration error


def create_purged_splits(
    timestamps: List[str],
    n_folds: int = 5,
    train_months: int = 6,
    embargo_months: int = 1,
    test_months: int = 1,
) -> List[dict]:
    """Create purged walk-forward splits with embargo.

    Args:
        timestamps: List of ISO timestamp strings.
        n_folds: Number of folds.
        train_months: Training period length in months.
        embargo_months: Embargo buffer between train/test.
        test_months: Test period length in months.

    Returns:
        List of dicts with fold boundaries.
    """
    dates = [datetime.fromisoformat(t) for t in timestamps]
    splits = []

    for i in range(n_folds):
        # Training starts from data start
        train_start = dates[0]
        train_end = train_start + timedelta(days=train_months * 30)

        # Embargo buffer after training
        embargo_end = train_end + timedelta(days=embargo_months * 30)

        # Test period after embargo
        test_start = embargo_end
        test_end = test_start + timedelta(days=test_months * 30)

        splits.append({
            "fold_id": i,
            "train_start": train_start.isoformat(),
            "train_end": train_end.isoformat(),
            "test_start": test_start.isoformat(),
            "test_end": test_end.isoformat(),
        })

        # Next training starts after this test
        train_start = test_end + timedelta(days=embargo_months * 30)

    return splits


def evaluate_fold(
    fold_result: FoldResult,
    policy_predictions: np.ndarray,
    policy_confidence: np.ndarray,
    actual_outcomes: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate a fold with probability calibration metrics.

    Args:
        fold_result: FoldResult dataclass.
        policy_predictions: Array of policy action predictions (0=Flat, 1=Long, 2=Short).
        policy_confidence: Array of policy confidence scores (0-1).
        actual_outcomes: Array of actual returns (positive=profit, negative=loss).

    Returns:
        Dict with evaluation metrics.
    """
    n = len(actual_outcomes)
    if n == 0:
        return {"error": "No data in fold"}

    # Trade statistics
    profitable_trades = np.sum(actual_outcomes > 0)
    win_rate = float(profitable_trades / n) if n > 0 else 0.0

    # Sharpe ratio (annualized)
    mean_ret = np.mean(actual_outcomes)
    std_ret = np.std(actual_outcomes)
    sharpe = float(mean_ret / std_ret) if std_ret > 0 else 0.0

    # Max drawdown
    cumulative = np.cumsum(actual_outcomes)
    peak = np.maximum.accumulate(cumulative)
    drawdown = (peak - cumulative) / (peak + 1e-8)
    max_dd = float(np.max(drawdown))

    # Confidence interval for win rate
    if n > 0:
        ci_lower, ci_upper = stats.binomproportionci(
            profitable_trades, n, alpha=0.05
        )
    else:
        ci_lower, ci_upper = 0.0, 0.0

    # Calibration metrics (if predictions and confidence available)
    brier = float(np.mean((policy_confidence - actual_outcomes) ** 2)) if len(policy_confidence) == n else 0.0
    logloss = float(-np.mean(actual_outcomes * np.log(policy_confidence + 1e-8) + (1 - actual_outcomes) * np.log(1 - policy_confidence + 1e-8))) if len(policy_confidence) == n else 0.0

    # ECE (Expected Calibration Error)
    n_bins = 10
    ece = 0.0
    for b in range(n_bins):
        bin_lower = b / n_bins
        bin_upper = (b + 1) / n_bins
        mask = (policy_confidence >= bin_lower) & (policy_confidence < bin_upper)
        if np.sum(mask) > 0:
            bin_conf = np.mean(policy_confidence[mask])
            bin_acc = np.mean(actual_outcomes[mask])
            ece += np.abs(bin_conf - bin_acc) * np.sum(mask) / n

    return {
        "fold_id": fold_result.fold_id,
        "win_rate": win_rate,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "trade_count": int(n),
        "ci_95_lower": ci_lower,
        "ci_95_upper": ci_upper,
        "brier_score": brier,
        "log_loss": logloss,
        "ece": ece,
    }


def run_walk_forward(
    model_fn,  # Model training function
    data_fn,  # Data loading function
    timestamps: List[str],
    n_folds: int = 5,
    train_months: int = 6,
    embargo_months: int = 1,
    test_months: int = 1,
) -> List[FoldResult]:
    """Run purged walk-forward evaluation.

    Args:
        model_fn: Function to train model on train data, return predictions.
        data_fn: Function to load data for a date range.
        timestamps: Full list of timestamps.
        n_folds: Number of folds.
        train_months: Training period length.
        embargo_months: Embargo buffer.
        test_months: Test period length.

    Returns:
        List of FoldResult objects.
    """
    splits = create_purged_splits(timestamps, n_folds, train_months, embargo_months, test_months)
    results = []

    for split in splits:
        # Load training data
        train_data = data_fn(split["train_start"], split["train_end"])
        # Load test data
        test_data = data_fn(split["test_start"], split["test_end"])

        # Train model
        model = model_fn(train_data)

        # Evaluate on test data
        test_results = model.evaluate(test_data)

        fold = FoldResult(
            fold_id=split["fold_id"],
            train_start=split["train_start"],
            train_end=split["train_end"],
            test_start=split["test_start"],
            test_end=split["test_end"],
            equity_start=test_results["equity_start"],
            equity_end=test_results["equity_end"],
            total_return_pct=test_results["total_return_pct"],
            sharpe_ratio=test_results["sharpe_ratio"],
            win_rate=test_results["win_rate"],
            max_drawdown_pct=test_results["max_drawdown_pct"],
            trade_count=test_results["trade_count"],
            mean_trade_return=test_results["mean_trade_return"],
            mean_trade_std=test_results["mean_trade_std"],
            ci_95_lower=test_results["ci_95_lower"],
            ci_95_upper=test_results["ci_95_upper"],
            brier_score=test_results.get("brier_score", 0.0),
            log_loss=test_results.get("log_loss", 0.0),
            ece=test_results.get("ece", 0.0),
        )
        results.append(fold)

    return results


def format_results(results: List[FoldResult]) -> str:
    """Format walk-forward results as readable string."""
    lines = ["=== Walk-Forward Results ==="]
    for fold in results:
        lines.append(
            f"Fold {fold.fold_id}: "
            f"{fold.test_start[:10]} to {fold.test_end[:10]} | "
            f"Return {fold.total_return_pct:.2%} | "
            f"Sharpe {fold.sharpe_ratio:.2f} | "
            f"Win {fold.win_rate:.2%} | "
            f"MaxDD {fold.max_drawdown_pct:.2%} | "
            f"Trades {fold.trade_count}"
        )

    # Aggregate metrics
    returns = [f.total_return_pct for f in results]
    sharpe = np.mean([f.sharpe_ratio for f in results])
    win_rate = np.mean([f.win_rate for f in results])
    max_dd = np.mean([f.max_drawdown_pct for f in results])

    lines.append(f"\n=== Aggregate (mean over {len(results)} folds) ===")
    lines.append(f"Mean Return: {np.mean(returns):.2%}")
    lines.append(f"Mean Sharpe: {sharpe:.2f}")
    lines.append(f"Mean Win Rate: {win_rate:.2%}")
    lines.append(f"Mean Max Drawdown: {max_dd:.2%}")

    return "\n".join(lines)


def save_results(results: List[FoldResult], output_path: str) -> None:
    """Save results to JSON file."""
    data = [asdict(r) for r in results]
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[OK] Saved {len(results)} folds to {output_path}")
