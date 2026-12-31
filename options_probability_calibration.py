"""Score held-out probability entry logs without fitting or changing a gate."""

from argparse import ArgumentParser
import json
from math import log, log1p
from pathlib import Path
from statistics import mean

from options_rl_rules import finite


LOG_LOSS_EPSILON = 1e-15


def calibration_report(records, *, bins=10, model_id=None):
    """Report calibration conditional on observed, executed OOS entries."""
    if type(bins) is not int or bins < 1:
        raise ValueError("Reliability bin count must be a positive integer")
    groups = [[] for _ in range(bins)]
    labeled = []
    model_ids = set()
    unknown = excluded = 0
    for record in records:
        if record.get("split") != "out_of_sample" or (
                model_id is not None and record.get("model_id") != model_id):
            excluded += 1
            continue
        model_ids.add(record.get("model_id"))
        outcome = record.get("outcome_label")
        if outcome is None:
            unknown += 1
            continue
        p = record.get("probability")
        if not finite(p) or not 0 <= p <= 1 or type(outcome) is not int or outcome not in (0, 1):
            raise ValueError("Labeled entries need a probability in [0, 1] and integer label 0 or 1")
        p = float(p)
        labeled.append((p, outcome))
        groups[min(int(p * bins), bins - 1)].append((p, outcome))
    if len(model_ids) > 1:
        raise ValueError("Filter to one model ID before scoring combined logs")

    reliability = []
    ece_sum = 0.0
    for index, group in enumerate(groups):
        predicted = mean(p for p, _ in group) if group else None
        observed = mean(y for _, y in group) if group else None
        if group:
            ece_sum += len(group) * abs(predicted - observed)
        reliability.append({
            "lower": index / bins, "upper": (index + 1) / bins,
            "upper_inclusive": index == bins - 1, "count": len(group),
            "mean_probability": predicted, "observed_profit_rate": observed,
        })

    def loss(p, label):
        clipped = max(LOG_LOSS_EPSILON, min(1 - LOG_LOSS_EPSILON, p))
        return -log(clipped) if label else -log1p(-clipped)

    return {
        "model_id": next(iter(model_ids), model_id), "scope": "out_of_sample_executed_entries",
        "labeled_entries": len(labeled), "unknown_outcome_entries": unknown,
        "excluded_entries": excluded,
        "brier_score": mean((p - y) ** 2 for p, y in labeled) if labeled else None,
        "log_loss": mean(loss(p, y) for p, y in labeled) if labeled else None,
        "ece": ece_sum / len(labeled) if labeled else None,
        "reliability_bins": reliability,
        "gate_effect": "none",
    }


def write_probability_log(records, path):
    """Exclusively create an entry log from a finished evaluation."""
    payload = "".join(json.dumps(row, allow_nan=False, sort_keys=True) + "\n" for row in records)
    with Path(path).open("x", encoding="utf-8") as handle:
        handle.write(payload)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("entries", type=Path, help="Completed walk-forward entry JSONL")
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--model-id", help="Score only entries from this estimator ID")
    parser.add_argument("--output", type=Path, help="Write the report to a new JSON file")
    args = parser.parse_args(argv)
    try:
        with args.entries.open(encoding="utf-8") as handle:
            report = calibration_report((json.loads(line) for line in handle if line.strip()),
                                        bins=args.bins, model_id=args.model_id)
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is not None:
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(payload)
        else:
            print(payload, end="")
    except (AttributeError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
