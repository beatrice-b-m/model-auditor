"""Opt-in coverage experiments for fixed binary predictions (not a CI gate).

Run: python validation/coverage.py --trials 100 --bootstraps 200
Reports unconditional coverage, Monte Carlo SE, interval availability and width.
These selected data-generating processes do not establish universal coverage.

Every simulation goes through the public ``Auditor`` API, so engine refactors
cannot break this script without also failing ``tests/test_validation_coverage.py``.
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

from model_auditor import Auditor, InferenceConfig
from model_auditor.metrics import AUROC, Sensitivity

SEED = 20260904
SIMULATIONS = (
    "iid_sensitivity",
    "cluster_sensitivity",
    "binormal_auc",
    "sparse_null_or",
)


def _auditor(data, metrics=None):
    """Register outcome ``y`` and score ``s`` (threshold 0.5) on ``data``."""
    auditor = Auditor(data=data)
    auditor.add_score(name="s", threshold=0.5)
    auditor.add_outcome(name="y")
    if metrics is not None:
        auditor.set_metrics(metrics)
    return auditor


def _overall_interval(auditor, metric, bootstraps, inference):
    result = auditor.evaluate_metrics("s", n_bootstraps=bootstraps, inference=inference)
    return result.features["overall"].levels["Overall"].metrics[metric].interval


def run(trials, bootstraps):
    rng = np.random.default_rng(SEED)
    results = {key: [] for key in SIMULATIONS}
    for i in range(trials):
        config = InferenceConfig(random_state=i)

        # Sensitivity among 10 positives; predicted positive with probability 0.95.
        success = rng.binomial(1, 0.95, size=10)
        auditor = _auditor(pd.DataFrame({"y": 1, "s": success}), [Sensitivity()])
        interval = _overall_interval(auditor, "sensitivity", bootstraps, config)
        results["iid_sensitivity"].append((0.95, interval))

        # 30 subjects, each observed 5 times with the same prediction.
        success = rng.binomial(1, 0.8, size=30)
        data = pd.DataFrame({"subject": np.arange(30), "y": 1, "s": success})
        data = data.loc[data.index.repeat(5)].reset_index(drop=True)
        clustered = InferenceConfig(
            random_state=i, resampling="cluster", cluster="subject"
        )
        auditor = _auditor(data, [Sensitivity()])
        interval = _overall_interval(auditor, "sensitivity", bootstraps, clustered)
        results["cluster_sensitivity"].append((0.8, interval))

        # Binormal scores with unit separation: true AUROC is Phi(1 / sqrt(2)).
        data = pd.DataFrame(
            {
                "y": [0] * 50 + [1] * 50,
                "s": np.r_[rng.normal(0, 1, 50), rng.normal(1, 1, 50)],
            }
        )
        interval = _overall_interval(
            _auditor(data, [AUROC()]), "auroc", bootstraps, config
        )
        results["binormal_auc"].append((float(norm.cdf(1 / np.sqrt(2))), interval))

        # 20 negatives; false-positive membership independent of group g (true OR 1).
        cells = rng.multinomial(20, [0.25] * 4)
        data = pd.DataFrame(
            {
                "g": ["A"] * int(cells[0] + cells[1])
                + ["B"] * int(cells[2] + cells[3]),
                "s": [1] * int(cells[0])
                + [0] * int(cells[1])
                + [1] * int(cells[2])
                + [0] * int(cells[3]),
                "y": [0] * 20,
            }
        )
        auditor = _auditor(data)
        auditor.add_feature(name="g")
        errors = auditor.evaluate_errors("s", n_bootstraps=bootstraps, inference=config)
        level = errors.groups["fp"].features["g"].levels.get("A")
        results["sparse_null_or"].append(
            (1.0, level.metrics["odds_ratio"].interval if level else None)
        )
    summary = {}
    for name, observations in results.items():
        available = [ci for _, ci in observations if ci is not None]
        coverage = (
            sum(
                ci is not None and ci[0] <= truth <= ci[1] for truth, ci in observations
            )
            / trials
        )
        widths = [ci[1] - ci[0] for ci in available if np.isfinite(ci).all()]
        summary[name] = {
            "trials": trials,
            "coverage_all_trials": coverage,
            "monte_carlo_se": float(np.sqrt(coverage * (1 - coverage) / trials)),
            "interval_availability": len(available) / trials,
            "median_finite_width": float(np.median(widths)) if widths else None,
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--bootstraps", type=int, default=200)
    args = parser.parse_args()
    if args.trials < 1 or args.bootstraps < 100:
        parser.error("Use positive trials and at least 100 bootstraps.")
    print(json.dumps(run(args.trials, args.bootstraps), indent=2))
