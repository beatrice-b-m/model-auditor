"""Deterministic and integration checks for bootstrap confidence intervals."""

import math

import pandas as pd
import pytest

from model_auditor.metrics import Sensitivity, nData
from tests.helpers import auditor, hand_wilson, overall


def test_independent_sensitivity_uses_wilson_interval():
    # Two true positives among four positives; one false positive.
    df = pd.DataFrame(
        {
            "y": [1, 1, 1, 0, 0, 0, 1, 0],
            "s": [0.9, 0.1, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1],
        }
    )
    result = auditor(df, metrics=[Sensitivity(), nData()]).evaluate_metrics(
        "s", n_bootstraps=64
    )
    # Only the CI-eligible metric receives an interval.
    sensitivity = overall(result, "sensitivity")
    assert overall(result, "n").interval is None
    # Wilson 95% interval for two successes among four positives.
    assert sensitivity.interval_method == "wilson"
    assert sensitivity.interval == pytest.approx(
        (0.15003898915214947, 0.8499610108478506)
    )
    assert sensitivity.interval == pytest.approx(hand_wilson(2, 4))


def test_evaluate_metrics_ci_rules_for_eligible_and_ineligible_metrics():
    df = pd.DataFrame(
        {
            "group": ["A", "A", "A", "B", "B", "B", "B"],
            "score": [0.9, 0.2, 0.8, 0.7, 0.1, 0.6, 0.3],
            "label": [1, 1, 0, 1, 0, 0, 1],
        }
    )

    a = auditor(
        df,
        outcome="label",
        scores="score",
        features=["group"],
        metrics=[Sensitivity(), nData()],
    )
    result = a.evaluate_metrics(score_name="score", n_bootstraps=80)

    for feature_eval in result.features.values():
        for level_eval in feature_eval.levels.values():
            sens_interval = level_eval.metrics["sensitivity"].interval
            n_interval = level_eval.metrics["n"].interval
            if math.isnan(level_eval.metrics["sensitivity"].score):
                assert sens_interval is None
            else:
                assert sens_interval is not None
                lower, upper = sens_interval
                assert lower <= upper
            assert n_interval is None


def test_evaluate_errors_bootstrap_ci_rules():
    df = pd.DataFrame(
        {
            "gender": ["Female", "Female", "Male", "Male", "Other", "Other"],
            "score": [0.9, 0.2, 0.8, 0.4, 0.7, 0.1],
            "label": [1, 1, 0, 1, 0, 0],
        }
    )
    df["gender"] = pd.Categorical(
        df["gender"], categories=["Female", "Male", "Other", "Unknown"], ordered=True
    )

    a = auditor(df, outcome="label", scores="score", features=["gender"])
    result = a.evaluate_errors(score_name="score", n_bootstraps=80)

    for group in ("tp", "tn", "fp", "fn"):
        for level in ("Female", "Male", "Other"):
            lm = (
                result.groups[group]
                .features["gender"]
                .levels[level]
                .metrics["odds_ratio"]
            )
            if not math.isnan(lm.score):
                assert lm.interval is not None
                lower, upper = lm.interval
                assert lower <= upper

        unknown_lm = (
            result.groups[group]
            .features["gender"]
            .levels["Unknown"]
            .metrics["odds_ratio"]
        )
        assert math.isnan(unknown_lm.score)
        assert unknown_lm.interval is None
