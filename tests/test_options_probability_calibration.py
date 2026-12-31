from math import log

import pytest

from options_probability_calibration import calibration_report, write_probability_log


def entry(probability, label, split="out_of_sample", model="example"):
    return {"probability": probability, "outcome_label": label, "split": split, "model_id": model}


def test_known_overconfidence_has_expected_reliability_and_scores():
    rows = [entry(.8, label) for label in (1, 0, 0, 0)]
    rows += [entry(.9, None), entry(.99, 1, "standalone")]
    report = calibration_report(rows, bins=5)
    assert report["labeled_entries"] == 4 and report["unknown_outcome_entries"] == 1
    assert report["excluded_entries"] == 1
    assert report["brier_score"] == pytest.approx(.49)
    assert report["log_loss"] == pytest.approx(-(log(.8) + 3 * log(.2)) / 4)
    assert report["ece"] == pytest.approx(.55)
    assert report["reliability_bins"][4] == {
        "lower": .8, "upper": 1, "upper_inclusive": True, "count": 4,
        "mean_probability": .8, "observed_profit_rate": .25,
    }
    assert report["gate_effect"] == "none"


def test_bin_boundaries_and_log_loss_at_zero_and_one():
    report = calibration_report([entry(0, 1), entry(.5, 0), entry(1, 0)], bins=2)
    assert [bucket["count"] for bucket in report["reliability_bins"]] == [1, 2]
    assert report["brier_score"] == pytest.approx(.75)
    assert report["log_loss"] > 20


def test_unlabeled_entries_have_no_scores_and_log_cannot_overwrite(tmp_path):
    rows = [entry(.7, None)]
    report = calibration_report(rows)
    assert report["brier_score"] is None and report["log_loss"] is None and report["ece"] is None
    target = tmp_path / "audit.jsonl"
    write_probability_log(rows, target)
    with pytest.raises(FileExistsError):
        write_probability_log([], target)


def test_require_one_estimator_and_reject_malformed_labels():
    rows = [entry(.8, 1), entry(.8, 0, model="other")]
    with pytest.raises(ValueError, match="one model ID"):
        calibration_report(rows)
    assert calibration_report(rows, model_id="other")["brier_score"] == pytest.approx(.64)
    with pytest.raises(ValueError, match="Labeled entries"):
        calibration_report([entry(1.2, 1)])
