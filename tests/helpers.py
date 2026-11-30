"""Shared builders and independent oracles for the test suite."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from model_auditor import Auditor


def auditor(
    df: pd.DataFrame,
    *,
    outcome: str = "y",
    scores: str | Sequence[str] | Mapping[str, Any] = "s",
    features: Sequence[str] = (),
    metrics: Sequence[Any] | None = None,
    threshold: Any = 0.5,
    metric_inputs: Iterable[Any] = (),
) -> Auditor:
    """Build an Auditor over ``df`` with the usual registrations.

    Args:
        df: Evaluation data; the Auditor keeps its own copy.
        outcome: Binary outcome column.
        scores: One score column, several sharing ``threshold``, or a mapping
            from score column to its own threshold (None registers no threshold).
        features: Feature columns, registered in order.
        metrics: Metric instances; None leaves the metric list empty.
        threshold: Threshold for scores given by name.
        metric_inputs: Metric input classes registered before the metrics.
    """
    if isinstance(scores, str):
        scores = [scores]
    if not isinstance(scores, Mapping):
        scores = {name: threshold for name in scores}

    a = Auditor(data=df)
    a.add_outcome(outcome)
    for name, score_threshold in scores.items():
        a.add_score(name, threshold=score_threshold)
    for name in features:
        a.add_feature(name)
    for metric_input in metric_inputs:
        a.register_metric_input(metric_input)
    if metrics is not None:
        a.set_metrics(list(metrics))
    return a


def overall(result, metric: str):
    """Return the overall-level ``LevelMetric`` for ``metric``."""
    return result.features["overall"].levels["Overall"].metrics[metric]


def hand_wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for ``k`` successes in ``n`` trials, from the formula."""
    z = norm.ppf((1 + level) / 2)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - radius), min(1.0, centre + radius)
