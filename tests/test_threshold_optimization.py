"""Tests for score-threshold optimization methods."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_curve

from model_auditor import Auditor
from model_auditor.metrics import Sensitivity, Specificity
from tests.helpers import auditor as build_auditor
from tests.helpers import overall

BASE_DF = pd.DataFrame(
    {
        "risk_score": [0.95, 0.85, 0.8, 0.7, 0.6, 0.55, 0.4, 0.3, 0.2, 0.1],
        "label": [1, 1, 0, 1, 0, 1, 0, 0, 1, 0],
    }
)

INFEASIBLE_SPECIFICITY_DF = pd.DataFrame(
    {
        "risk_score": [0.9, 0.8, 0.7, 0.6],
        "label": [0, 1, 1, 0],
    }
)


def _make_auditor(df: pd.DataFrame) -> Auditor:
    return build_auditor(
        df,
        outcome="label",
        scores={"risk_score": None},
        metrics=[Sensitivity(), Specificity()],
    )


def _overall_metric(result, metric_name: str) -> float:
    return overall(result, metric_name).score


class TestOptimizeScoreThresholdForTarget:
    def test_sensitivity_selects_highest_feasible_threshold(self):
        target = 0.75
        auditor = _make_auditor(BASE_DF)

        with pytest.warns(UserWarning, match="sensitivity >="):
            threshold = auditor.optimize_score_threshold_for_target(
                score_name="risk_score",
                target=target,
                metric="sensitivity",
            )

        fpr, tpr, thresholds = roc_curve(
            BASE_DF["label"].astype(float),
            BASE_DF["risk_score"].astype(float),
            drop_intermediate=False,
        )
        valid = np.flatnonzero((tpr >= target) & np.isfinite(thresholds))
        expected = float(thresholds[valid[0]])

        assert np.isfinite(threshold)
        assert threshold == pytest.approx(expected)

    def test_specificity_selects_lowest_feasible_threshold(self):
        target = 0.60
        auditor = _make_auditor(BASE_DF)

        with pytest.warns(UserWarning, match="specificity >="):
            threshold = auditor.optimize_score_threshold_for_target(
                score_name="risk_score",
                target=target,
                metric="specificity",
            )

        fpr, _, thresholds = roc_curve(
            BASE_DF["label"].astype(float),
            BASE_DF["risk_score"].astype(float),
            drop_intermediate=False,
        )
        specificity = 1.0 - fpr
        valid = np.flatnonzero((specificity >= target) & np.isfinite(thresholds))
        expected = float(thresholds[valid[-1]])

        assert np.isfinite(threshold)
        assert threshold == pytest.approx(expected)

    def test_invalid_metric_raises_value_error(self):
        auditor = _make_auditor(BASE_DF)

        with pytest.raises(ValueError, match="metric must be either"):
            auditor.optimize_score_threshold_for_target(
                score_name="risk_score",
                target=0.70,
                metric="precision",  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("bad_target", [-0.1, 1.1])
    def test_out_of_range_target_raises_value_error(self, bad_target: float):
        auditor = _make_auditor(BASE_DF)

        with pytest.raises(ValueError, match="target must be between 0.0 and 1.0"):
            auditor.optimize_score_threshold_for_target(
                score_name="risk_score",
                target=bad_target,
                metric="sensitivity",
            )

    def test_finite_all_negative_endpoint_is_available(self):
        auditor = _make_auditor(INFEASIBLE_SPECIFICITY_DF)
        with pytest.warns(UserWarning):
            threshold = auditor.optimize_score_threshold_for_target(
                "risk_score", 1.0, "specificity"
            )
        assert np.isfinite(threshold)
        assert threshold > INFEASIBLE_SPECIFICITY_DF["risk_score"].max()
        result = auditor.evaluate_metrics(
            "risk_score", threshold=threshold, n_bootstraps=None
        )
        assert _overall_metric(result, "specificity") == 1.0

    def test_selected_threshold_meets_target_in_evaluation(self):
        auditor = _make_auditor(BASE_DF)

        with pytest.warns(UserWarning, match="sensitivity >="):
            threshold = auditor.optimize_score_threshold_for_target(
                score_name="risk_score",
                target=0.75,
                metric="sensitivity",
            )

        result = auditor.evaluate_metrics(
            score_name="risk_score",
            threshold=threshold,
            n_bootstraps=None,
        )

        assert _overall_metric(result, "sensitivity") >= 0.75


class TestOptimizeScoreThresholdYoudenRegression:
    def test_existing_youden_optimizer_still_returns_finite_float(self):
        auditor = _make_auditor(BASE_DF)

        with pytest.warns(UserWarning, match="Optimal threshold"):
            threshold = auditor.optimize_score_threshold(score_name="risk_score")

        assert isinstance(threshold, float)
        assert np.isfinite(threshold)


@pytest.mark.parametrize("target", [float("nan"), float("inf"), float("-inf")])
def test_target_must_be_finite(target):
    with pytest.raises(ValueError, match="target must be between"):
        Auditor().optimize_score_threshold_for_target("score", target)


def test_youden_threshold_is_usable_for_an_inverted_classifier():
    auditor = _make_auditor(
        pd.DataFrame({"risk_score": [0.9, 0.8, 0.2, 0.1], "label": [0, 0, 1, 1]})
    )
    with pytest.warns(UserWarning, match="Optimal threshold"):
        threshold = auditor.optimize_score_threshold("risk_score")
    assert threshold == 0.1
    assert (
        _overall_metric(
            auditor.evaluate_metrics(
                "risk_score", threshold=threshold, n_bootstraps=None
            ),
            "sensitivity",
        )
        == 1.0
    )


def test_unknown_score_raises_value_error_for_both_optimizers():
    auditor = _make_auditor(BASE_DF)
    with pytest.raises(ValueError, match="Score 'missing' not found"):
        auditor.optimize_score_threshold("missing")
    with pytest.raises(ValueError, match="Score 'missing' not found"):
        auditor.optimize_score_threshold_for_target("missing", 0.5)


def test_single_outcome_class_is_rejected():
    auditor = _make_auditor(BASE_DF.assign(label=1))
    with pytest.raises(ValueError, match="requires both outcome classes"):
        auditor.optimize_score_threshold("risk_score")


@pytest.mark.parametrize(
    "call",
    [
        lambda a: a.optimize_score_threshold("risk_score"),
        lambda a: a.optimize_score_threshold_for_target("risk_score", 0.5),
    ],
)
def test_selection_warnings_point_at_the_caller(call):
    with pytest.warns(UserWarning, match="Optimal threshold") as record:
        call(_make_auditor(BASE_DF))
    assert record[0].filename == __file__
