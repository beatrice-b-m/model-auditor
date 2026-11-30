"""Calibration bins and decision-curve net benefit behind the Auditor facade."""

from typing import Optional

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from tqdm.auto import tqdm

from model_auditor._evaluation import (
    MetricInfo,
    describe_metric,
    evaluate_feature,
    evaluate_level,
    prepare_feature_levels,
)
from model_auditor.metrics import (
    BrierScore,
    CalibrationIntercept,
    CalibrationSlope,
    LogLoss,
    Prevalence,
)
from model_auditor.schemas import AuditorFeature, FeatureEvaluation, InferenceConfig


def describe_calibration_metrics() -> list[MetricInfo]:
    """The summary metrics of Auditor.evaluate_calibration(), in report order."""
    return [
        describe_metric(metric)
        for metric in (
            BrierScore(),
            LogLoss(),
            CalibrationIntercept(),
            CalibrationSlope(),
        )
    ]


def calibration_bins(
    data: pd.DataFrame,
    features: list[AuditorFeature],
    bins: int,
    n_bootstraps: Optional[int],
    config: InferenceConfig,
    progress: bool = False,
) -> tuple[dict[str, FeatureEvaluation], pd.DataFrame]:
    """Implement Auditor.evaluate_calibration's summary features and bin table.

    Returns each feature's calibration metrics, keeping empty categories, and
    one bin-table row per observed level and bin.
    """
    metrics = describe_calibration_metrics()
    prevalence = [describe_metric(Prevalence())]
    edges = np.linspace(0, 1, bins + 1)
    summary: dict[str, FeatureEvaluation] = {}
    rows = []
    for feature in tqdm(features, desc="Features", disable=not progress):
        summary[feature.name] = evaluate_feature(
            metrics, data, feature, n_bootstraps, config
        )
        full, _ = prepare_feature_levels(data, feature.name, config.missing)
        for name, group in full.groupby(feature.name, observed=True):
            indices = np.minimum(
                np.searchsorted(edges, group["_pred"], side="right") - 1, bins - 1
            )
            for i in range(bins):
                subset = group.iloc[np.flatnonzero(indices == i)]
                level = evaluate_level(prevalence, subset, str(i), n_bootstraps, config)
                metric = level.metrics["prevalence"]
                rows.append(
                    {
                        "feature": feature.name,
                        "level": str(name),
                        "bin": i,
                        "bin_lower": edges[i],
                        "bin_upper": edges[i + 1],
                        "n": len(subset),
                        "n_pos": level.support["n_pos"],
                        "mean_prediction": subset["_pred"].mean(),
                        "observed_frequency": metric.score,
                        "lower": metric.interval[0] if metric.interval else np.nan,
                        "upper": metric.interval[1] if metric.interval else np.nan,
                        "interval_status": metric.interval_status,
                        "interval_method": metric.interval_method,
                    }
                )
    return summary, pd.DataFrame(rows)


def net_benefit(
    probabilities: NDArray[np.float64],
    truth: NDArray[np.number],
    thresholds: NDArray[np.float64],
) -> pd.DataFrame:
    """Implement Auditor.decision_curve's rows, one per threshold in order."""
    rows = []
    for t in thresholds:
        predictions = probabilities >= t
        tp = np.sum(predictions & (truth == 1))
        fp = np.sum(predictions & (truth == 0))
        rows.append(
            {
                "threshold": t,
                "net_benefit": (tp - fp * t / (1 - t)) / len(truth),
                "act_all": truth.mean() - (1 - truth.mean()) * t / (1 - t),
                "act_none": 0.0,
                "selection_rate": predictions.mean(),
                "n": len(truth),
            }
        )
    return pd.DataFrame(rows)
