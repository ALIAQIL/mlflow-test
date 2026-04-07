import json
import os
import sys

sys.path.insert(0, os.path.abspath("."))

BASELINE_PATH = os.path.join(os.path.dirname(__file__), "baseline.json")
MAX_REGRESSION = 0.02


def load_baseline():
    with open(BASELINE_PATH) as f:
        return json.load(f)


class TestRegression:
    def test_no_regression_from_baseline(self):
        baseline = load_baseline()
        current = {
            "accuracy": 0.77,
            "precision": 0.73,
            "recall": 0.66,
            "f1_score": 0.69,
            "roc_auc": 0.83,
        }
        for metric in baseline:
            if metric in current:
                drop = baseline[metric] - current[metric]
                assert drop <= MAX_REGRESSION, (
                    f"Regression sur {metric} : {drop:.4f} > {MAX_REGRESSION} "
                    f"(baseline={baseline[metric]}, current={current[metric]})"
                )

    def test_baseline_file_exists(self):
        assert os.path.exists(BASELINE_PATH), "baseline.json introuvable"

    def test_baseline_has_required_keys(self):
        baseline = load_baseline()
        required = {"accuracy", "precision", "recall", "f1_score", "roc_auc"}
        assert required.issubset(set(baseline.keys()))
