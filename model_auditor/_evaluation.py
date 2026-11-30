"""Binary subgroup estimates and inference, independent of Auditor state."""

import inspect
from collections.abc import Callable, Hashable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm
from scipy.stats.contingency import odds_ratio
from tqdm.auto import tqdm

from model_auditor.error_metrics import AuditorErrorMetric
from model_auditor.metric_inputs import CONFUSION_GROUPS
from model_auditor.metrics import AuditorMetric
from model_auditor.schemas import (
    AuditorFeature,
    FeatureEvaluation,
    InferenceConfig,
    LevelEvaluation,
    LevelMetric,
)

_Statistic = Callable[[np.ndarray], Mapping[Hashable, float]]
"""Maps one resample's row positions to named statistic values."""

ErrorFeatureResult = tuple[FeatureEvaluation, dict[str, int]]
"""One feature's evaluation for one confusion group, and its rows per level."""


def label_or_name(label: Optional[str], name: str) -> str:
    """The display label, or the name when the label is None or empty."""
    return label or name


def prepare_feature_levels(
    data: pd.DataFrame, feature: str, missing: str = "exclude"
) -> tuple[pd.DataFrame, Optional[list[str]]]:
    """Preserve declared order and reject ambiguous display identities."""
    values = data[feature]
    categorical = isinstance(values.dtype, pd.CategoricalDtype)
    identities = list(
        values.cat.categories if categorical else values.dropna().unique()
    )
    labels = [str(value) for value in identities]
    if len(set(labels)) != len(labels):
        raise ValueError(
            f"Feature {feature!r} has distinct values with the same string label; rename the levels before evaluation."
        )
    if values.isna().any() and missing == "error":
        raise ValueError(f"Feature {feature!r} contains missing values.")
    categories = labels if categorical else None
    if missing == "include" and values.isna().any():
        if "(Missing)" in labels:
            raise ValueError(
                f"Feature {feature!r} already contains the reserved missing label '(Missing)'."
            )
        result = data.copy()
        result[feature] = (
            values.astype(object).where(values.notna(), "(Missing)").astype(str)
        )
        if categories is not None:
            categories = [*categories, "(Missing)"]
        return result, categories
    result = data.dropna(subset=[feature]).copy()
    if not categorical:
        result[feature] = result[feature].astype(str)
    return result, categories


def _level_counts(data: pd.DataFrame, feature: str) -> dict[str, int]:
    return {
        str(key): int(count)
        for key, count in data.groupby(feature, observed=True).size().items()
    }


def validate_n_bootstraps(n_bootstraps: Optional[int]) -> None:
    if n_bootstraps is not None and (
        isinstance(n_bootstraps, (bool, np.bool_))
        or not isinstance(n_bootstraps, (int, np.integer))
        or n_bootstraps <= 0
    ):
        raise ValueError("n_bootstraps must be a positive integer or None.")


def support_counts(data: pd.DataFrame, cluster: Optional[str]) -> dict[str, int]:
    """Row, class and decision counts, plus ``n_clusters`` with a cluster column."""
    result = {
        "n": len(data),
        "n_pos": int((data["_truth"] == 1).sum()),
        "n_neg": int((data["_truth"] == 0).sum()),
    }
    if cluster is not None:
        result["n_clusters"] = int(data[cluster].nunique())
    if "_binary_pred" in data and data["_binary_pred"].notna().all():
        result.update(
            n_pred_pos=int((data["_binary_pred"] == 1).sum()),
            n_pred_neg=int((data["_binary_pred"] == 0).sum()),
        )
    return result


@dataclass(frozen=True)
class MetricInfo:
    """A metric's validated capabilities, read once per evaluation call.

    Every consumer reads this instead of probing the metric with getattr; only
    ``data_call`` is still called on the metric itself. Absent optional
    attributes mean scale 1.0, parameters ``{}`` and direction None.
    """

    metric: AuditorMetric
    name: str
    label: str
    inputs: tuple[str, ...]
    ci_eligible: bool
    direction: Optional[str]
    scale: float
    parameters: Any
    alias_of: Optional[str]
    binomial_columns: Optional[tuple[str, ...]]
    binomial_indicator: Optional[str]

    @property
    def dependencies(self) -> list[str]:
        """Direct inputs plus any binomial interval columns."""
        names = list(self.inputs)
        if self.binomial_indicator is not None:
            names.append(self.binomial_indicator)
        if self.binomial_columns is not None:
            names.extend(self.binomial_columns)
        return names

    def provenance(self) -> dict[str, Any]:
        """The metric's entry in result ``metadata["metrics"]``."""
        return {
            "name": self.name,
            "label": self.label,
            "parameters": self.result_parameters(),
            "alias_of": self.alias_of,
        }

    def value(self, data: pd.DataFrame) -> Any:
        """Evaluate on prepared rows and apply the reporting scale.

        The raw ``data_call`` result is returned unchanged (including NumPy
        integer counts) when the scale is 1.0, so unscaled outputs keep types.
        """
        value = self.metric.data_call(data)
        return value if self.scale == 1.0 else value * self.scale

    def result_parameters(self) -> Any:
        """A fresh copy of the parameters, with ``scale`` when it is not 1.0."""
        parameters = deepcopy(self.parameters)
        if self.scale != 1.0:
            parameters["scale"] = self.scale
        return parameters

    def binomial_counts(self, data: pd.DataFrame) -> Optional[tuple[int, int]]:
        """Successes and trials for an analytic rate interval, or None."""
        if self.binomial_columns is not None:
            success, failure = self.binomial_columns
            successes = int(data[success].sum())
            return successes, successes + int(data[failure].sum())
        if self.binomial_indicator is not None:
            return int(data[self.binomial_indicator].sum()), len(data)
        return None


def metric_dependencies(metric: AuditorMetric) -> list[str]:
    """Input names a metric needs, read without validation for input planning."""
    return describe_metric(metric, validate=False).dependencies


def _is_real(value: object) -> bool:
    return not isinstance(value, (bool, np.bool_)) and isinstance(
        value, (int, float, np.integer, np.floating)
    )


def describe_metric(metric: AuditorMetric, *, validate: bool = True) -> MetricInfo:
    """Validate a metric instance and read its capabilities once.

    ``validate=False`` only reads the attributes, for input planning before an
    evaluation's own checks run.

    Raises:
        ValueError: The metric is a class rather than an instance; its name is
            not a nonempty string; its label is not a string; inputs is not a
            list of column names; ci_eligible is not a boolean; data_call is
            not callable; scale is not a finite positive number; or
            binomial_columns or binomial_indicator do not name columns.
    """
    if validate:
        _validate_metric(metric)
    columns = getattr(metric, "binomial_columns", None)
    scale = getattr(metric, "scale", 1.0)
    return MetricInfo(
        metric=metric,
        name=getattr(metric, "name", ""),
        label=getattr(metric, "label", ""),
        inputs=tuple(metric.inputs),
        ci_eligible=bool(getattr(metric, "ci_eligible", False)),
        direction=getattr(metric, "direction", None),
        scale=float(scale) if validate else scale,
        parameters=deepcopy(getattr(metric, "parameters", {})) if validate else {},
        alias_of=getattr(metric, "alias_of", None),
        binomial_columns=None if columns is None else tuple(columns),
        binomial_indicator=getattr(metric, "binomial_indicator", None),
    )


def _validate_common(metric: object, kind: str) -> str:
    """Check the attributes metrics and error metrics share; return the name."""
    if inspect.isclass(metric):
        raise ValueError(
            f"{kind} {metric.__name__!r} is a class; pass an instance such as "
            f"{metric.__name__}()."
        )
    name = getattr(metric, "name", None)
    if not isinstance(name, str) or not name:
        raise ValueError(f"{kind} name must be a nonempty string.")
    if not isinstance(getattr(metric, "label", None), str):
        raise ValueError(f"{kind} {name!r} label must be a string.")
    if not isinstance(getattr(metric, "ci_eligible", None), (bool, np.bool_)):
        raise ValueError(f"{kind} {name!r} ci_eligible must be True or False.")
    return name


def _validate_metric(metric: AuditorMetric) -> None:
    name = _validate_common(metric, "Metric")
    inputs = getattr(metric, "inputs", None)
    if not isinstance(inputs, (list, tuple)) or not all(
        isinstance(item, str) for item in inputs
    ):
        raise ValueError(f"Metric {name!r} inputs must be a list of column names.")
    if not callable(getattr(metric, "data_call", None)):
        raise ValueError(f"Metric {name!r} needs a callable data_call.")
    scale = getattr(metric, "scale", 1.0)
    if not _is_real(scale) or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Metric {name!r} scale must be a finite positive number.")
    columns = getattr(metric, "binomial_columns", None)
    if columns is not None and (
        not isinstance(columns, (list, tuple))
        or len(columns) != 2
        or not all(isinstance(column, str) for column in columns)
    ):
        raise ValueError(f"Metric {name!r} binomial_columns must name two columns.")
    indicator = getattr(metric, "binomial_indicator", None)
    if indicator is not None and not isinstance(indicator, str):
        raise ValueError(f"Metric {name!r} binomial_indicator must name a column.")


EXACT_ERROR_INTERVALS = frozenset({"conditional_odds_ratio"})
"""Analytic intervals an error metric may declare through ``exact_interval``."""


def describe_error_metric(metric: AuditorErrorMetric) -> dict[str, Any]:
    """Validate an error metric and return its result-metadata record.

    Raises:
        ValueError: The metric is a class; its name or label is not a string;
            ci_eligible is not a bool; compute is not callable; or
            exact_interval is set to an unknown value.
    """
    name = _validate_common(metric, "Error metric")
    if not callable(getattr(metric, "compute", None)):
        raise ValueError(f"Error metric {name!r} needs a callable compute.")
    exact = getattr(metric, "exact_interval", None)
    if exact is not None and exact not in EXACT_ERROR_INTERVALS:
        raise ValueError(
            f"Error metric {name!r} exact_interval must be None or one of "
            f"{sorted(EXACT_ERROR_INTERVALS)!r}."
        )
    return {
        "name": name,
        "label": metric.label,
        "parameters": deepcopy(getattr(metric, "parameters", {})),
        "exact_interval": exact,
    }


def _analytic_allowed(config: InferenceConfig) -> bool:
    """Whether auto inference may use an analytic interval for this design."""
    return config.method == "auto" and config.resampling == "iid"


def rate_interval(
    successes: int, total: int, config: InferenceConfig
) -> tuple[float, float, str]:
    """Wilson or, with ``rate_interval="exact"``, Clopper-Pearson bounds."""
    if config.rate_interval == "exact":
        ci = binomtest(successes, total).proportion_ci(
            confidence_level=config.confidence_level, method="exact"
        )
        return float(ci.low), float(ci.high), "clopper_pearson"
    lower, upper = wilson_interval(successes, total, config.confidence_level)
    return lower, upper, "wilson"


def odds_ratio_interval(
    a: int, b: int, c: int, d: int, config: InferenceConfig
) -> tuple[float, float]:
    """Conditional exact interval for the 2x2 table [[a, b], [c, d]]."""
    ci = odds_ratio([[a, b], [c, d]], kind="conditional").confidence_interval(
        confidence_level=config.confidence_level
    )
    return float(ci.low), float(ci.high)


def wilson_interval(
    successes: int, total: int, confidence_level: float
) -> tuple[float, float]:
    """Wilson score interval for independent Bernoulli observations."""
    if total == 0:
        return float("nan"), float("nan")
    z = norm.ppf((1 + confidence_level) / 2)
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = (
        z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    )
    return float(max(0, center - radius)), float(min(1, center + radius))


def make_index_sampler(
    data: pd.DataFrame, config: InferenceConfig
) -> Callable[[np.random.Generator], np.ndarray]:
    """Build a resampler of row positions for ``data``, grouping rows once.

    Each call of the returned function draws shared row positions, whole
    clusters, or truth-stratified observations from ``rng`` and returns their
    positions in ``data``. Group order and generator calls are fixed, so a
    seeded generator gives the same draws as regrouping on every call. The
    Auditor has already checked that cluster IDs exist and are not missing.
    """
    if config.resampling == "cluster":
        clusters = list(
            data.groupby(config.cluster, sort=False, observed=True).indices.values()
        )

        def draw(rng: np.random.Generator) -> np.ndarray:
            return np.concatenate(
                [clusters[i] for i in rng.integers(len(clusters), size=len(clusters))]
            )

    elif config.resampling == "stratified":
        strata = list(data.groupby("_truth", sort=False).indices.values())

        def draw(rng: np.random.Generator) -> np.ndarray:
            return np.concatenate(
                [rng.choice(group, size=len(group), replace=True) for group in strata]
            )

    else:
        n = len(data)

        def draw(rng: np.random.Generator) -> np.ndarray:
            return rng.integers(n, size=n)

    return draw


def resample_statistics(
    data: pd.DataFrame,
    config: InferenceConfig,
    n_bootstraps: int,
    evaluate: _Statistic,
    *,
    progress: bool = False,
) -> Optional[dict[Hashable, np.ndarray]]:
    """Draw ``n_bootstraps`` row-position sets once and evaluate every statistic.

    ``evaluate`` maps drawn positions in ``data`` to ``{key: value}``. Returns
    ``{key: values}`` in draw order, or None when cluster resampling has fewer
    than two clusters. Each call starts a fresh seeded generator. ``progress``
    shows a transient tqdm bar over the draws.
    """
    if config.resampling == "cluster" and data[config.cluster].nunique() < 2:
        return None
    rng = np.random.default_rng(config.random_state)
    sample = make_index_sampler(data, config)
    draws: dict[Hashable, list[float]] = {}
    for _ in tqdm(
        range(n_bootstraps), desc="Resamples", leave=False, disable=not progress
    ):
        for key, value in evaluate(sample(rng)).items():
            draws.setdefault(key, []).append(value)
    return {key: np.asarray(values) for key, values in draws.items()}


def summarize_resamples(
    results: Mapping[Hashable, LevelMetric],
    samples: Optional[Mapping[Hashable, np.ndarray]],
    config: InferenceConfig,
    *,
    allow_degenerate: bool = False,
) -> None:
    """Record percentile intervals, or insufficient clusters when not drawn."""
    for key, result in results.items():
        if samples is None:
            result.interval_status = "insufficient_clusters"
        else:
            bootstrap_summary(
                result, samples[key], config, allow_degenerate=allow_degenerate
            )


def bootstrap_summary(
    result: LevelMetric,
    samples: np.ndarray,
    config: InferenceConfig,
    *,
    allow_degenerate: bool = False,
) -> None:
    """Retain estimates and explicitly diagnose unusable bootstrap distributions."""
    result.interval_method = f"{config.resampling}_percentile"
    result.requested_resamples = len(samples)
    finite = samples[np.isfinite(samples)]
    result.valid_resamples = len(finite)
    result.nonfinite_resamples = len(samples) - len(finite)
    if len(finite) < config.min_resamples:
        result.interval_status = "insufficient_resamples"
    elif len(finite) / len(samples) < config.min_valid_fraction:
        result.interval_status = "too_many_invalid_resamples"
    elif np.ptp(finite) == 0 and not allow_degenerate:
        result.interval_status = "degenerate_distribution"
    else:
        alpha = (1 - config.confidence_level) / 2
        lower, upper = np.quantile(finite, [alpha, 1 - alpha])
        result.interval = float(lower), float(upper)
        result.interval_status = (
            "ok" if len(finite) == len(samples) else "conditional_on_valid_resamples"
        )


def evaluate_level(
    metrics: Sequence[MetricInfo],
    data: pd.DataFrame,
    name: str,
    n_bootstraps: Optional[int],
    config: InferenceConfig,
) -> LevelEvaluation:
    level = LevelEvaluation(name=name, support=support_counts(data, config.cluster))
    bootstrap_metrics = []
    for metric in metrics:
        score = metric.value(data) if len(data) else float("nan")
        level.update(metric.name, metric.label, score)
        result = level.metrics[metric.name]
        result.direction = metric.direction
        result.parameters = metric.result_parameters()
        counts = metric.binomial_counts(data)
        result.denominator = counts[1] if counts is not None else None
        if not np.isfinite(score):
            result.status = _estimate_status(score)
            result.interval_status = "undefined_estimate"
            continue
        if n_bootstraps is None or not metric.ci_eligible:
            continue
        if counts is not None and _analytic_allowed(config):
            lower, upper, result.interval_method = rate_interval(*counts, config)
            scale = metric.scale
            result.interval = (
                (lower, upper) if scale == 1.0 else (lower * scale, upper * scale)
            )
            result.interval_status = "ok"
        else:
            bootstrap_metrics.append(metric)
    if bootstrap_metrics:

        def evaluate(idx: np.ndarray) -> dict[str, float]:
            boot = data.iloc[idx].copy()
            return {metric.name: metric.value(boot) for metric in bootstrap_metrics}

        summarize_resamples(
            {metric.name: level.metrics[metric.name] for metric in bootstrap_metrics},
            resample_statistics(data, config, n_bootstraps, evaluate),
            config,
        )
    return level


def evaluate_feature(
    metrics: Sequence[MetricInfo],
    data: pd.DataFrame,
    feature: AuditorFeature,
    n_bootstraps: Optional[int],
    config: InferenceConfig,
) -> FeatureEvaluation:
    """Evaluate ``metrics`` for every level of one feature.

    Declared categories with no rows get undefined placeholder levels.
    """
    feature_data, categories = prepare_feature_levels(
        data, feature.name, config.missing
    )
    result = FeatureEvaluation(
        name=feature.name,
        label=label_or_name(feature.label, feature.name),
        excluded_n=len(data) - len(feature_data),
        total_n=len(data),
    )
    for name, group in feature_data.groupby(feature.name, observed=True):
        result.levels[str(name)] = evaluate_level(
            metrics, group, str(name), n_bootstraps, config
        )
    if categories is not None:
        result.levels = {
            name: result.levels[name]
            if name in result.levels
            else evaluate_level(metrics, feature_data.iloc[:0], name, None, config)
            for name in categories
        }
    return result


def _estimate_status(score: float) -> str:
    """Point-estimate status: ``undefined`` (NaN), ``unbounded`` (inf) or ``ok``."""
    if np.isnan(score):
        return "undefined"
    return "unbounded" if np.isinf(score) else "ok"


def _error_point_estimates(
    data: pd.DataFrame,
    full: pd.DataFrame,
    levels: list[str],
    feature: AuditorFeature,
    metric: AuditorErrorMetric,
    n_bootstraps: Optional[int],
    config: InferenceConfig,
) -> tuple[dict[str, ErrorFeatureResult], dict[str, list[str]]]:
    """Original-table estimates, support and analytic intervals for each group.

    Returns the per-group results and, per group, the levels still waiting for
    a resampled interval.
    """
    full_counts = _level_counts(full, feature.name)
    rows = dict(tuple(full.groupby(full[feature.name].astype(str), sort=False)))
    level_support = {
        name: support_counts(rows.get(name, full.iloc[:0]), config.cluster)
        for name in levels
    }
    analytic = (
        n_bootstraps is not None
        and metric.ci_eligible
        and _analytic_allowed(config)
        and getattr(metric, "exact_interval", None) == "conditional_odds_ratio"
    )
    resampled = n_bootstraps is not None and metric.ci_eligible and not analytic
    out: dict[str, ErrorFeatureResult] = {}
    pending: dict[str, list[str]] = {}
    for group_col in CONFUSION_GROUPS:
        group = full[full[group_col] == 1]
        group_counts = _level_counts(group, feature.name)
        result = FeatureEvaluation(
            feature.name,
            label_or_name(feature.label, feature.name),
            excluded_n=len(data) - len(full),
            total_n=len(data),
        )
        group_level_counts = {}
        for name in levels:
            count, group_count = full_counts.get(name, 0), group_counts.get(name, 0)
            estimate = metric.compute(group_count, len(group), count, len(full))
            result.update(metric.name, metric.label, {name: estimate})
            level = result.levels[name]
            level.support = deepcopy(level_support[name])
            lm = level.metrics[metric.name]
            lm.status = _estimate_status(estimate)
            lm.direction = "none"
            group_level_counts[name] = group_count
            if np.isnan(estimate):
                lm.interval_status = "undefined_estimate"
            elif analytic:
                c = len(group) - group_count
                lm.interval = odds_ratio_interval(
                    group_count, count - group_count, c, len(full) - count - c, config
                )
                lm.interval_method = "conditional_exact"
                lm.interval_status = "ok"
            elif resampled:
                pending.setdefault(group_col, []).append(name)
        out[group_col] = (result, group_level_counts)
    return out, pending


def _error_resample_statistic(
    full: pd.DataFrame,
    feature: str,
    levels: list[str],
    out: Mapping[str, ErrorFeatureResult],
    pending: dict[str, list[str]],
    metric: AuditorErrorMetric,
) -> tuple[dict[Hashable, LevelMetric], _Statistic]:
    """Pending results and an integer-count statistic for one feature's groups."""
    codes = pd.Categorical(full[feature].astype(str), categories=levels).codes
    position = {name: i for i, name in enumerate(levels)}
    members = {group_col: full[group_col].to_numpy() == 1 for group_col in pending}
    results: dict[Hashable, LevelMetric] = {
        (feature, group_col, name): out[group_col][0].levels[name].metrics[metric.name]
        for group_col, names in pending.items()
        for name in names
    }

    def evaluate(idx: np.ndarray) -> dict[Hashable, float]:
        boot_codes = codes[idx]
        counts = np.bincount(boot_codes, minlength=len(levels))
        values: dict[Hashable, float] = {}
        for group_col, names in pending.items():
            in_group = members[group_col][idx]
            group_counts = np.bincount(boot_codes[in_group], minlength=len(levels))
            group_n = int(in_group.sum())
            for name in names:
                i = position[name]
                values[feature, group_col, name] = metric.compute(
                    int(group_counts[i]), group_n, int(counts[i]), len(idx)
                )
        return values

    return results, evaluate


def evaluate_error_features(
    data: pd.DataFrame,
    features: list[AuditorFeature],
    metric: AuditorErrorMetric,
    n_bootstraps: Optional[int],
    config: InferenceConfig,
    progress: bool = False,
) -> dict[str, dict[str, ErrorFeatureResult]]:
    """Implement Auditor.evaluate_errors(), which documents the estimand.

    Evaluates every confusion group in ``CONFUSION_GROUPS`` for every feature.
    Features that keep the same rows after their missing-value policy share
    one set of ``n_bootstraps`` resamples, used by all of their groups. Each
    feature with different rows draws its own set from a fresh generator, so
    seeded results match evaluating each feature and group separately.

    Returns:
        ``{group: {feature: (FeatureEvaluation, rows per level)}}`` with groups in
        ``CONFUSION_GROUPS`` order and features in input order.
    """
    results: dict[str, dict[str, ErrorFeatureResult]] = {
        group_col: {} for group_col in CONFUSION_GROUPS
    }
    # Keyed by the rows each feature keeps; insertion order is first use.
    shared: dict[
        bytes,
        tuple[pd.DataFrame, dict[Hashable, LevelMetric], list[_Statistic]],
    ] = {}
    for feature in features:
        full, categories = prepare_feature_levels(data, feature.name, config.missing)
        levels = (
            categories
            if categories is not None
            else list(_level_counts(full, feature.name))
        )
        out, pending = _error_point_estimates(
            data, full, levels, feature, metric, n_bootstraps, config
        )
        for group_col, result in out.items():
            results[group_col][feature.name] = result
        if not pending:
            continue
        kept = (
            data[feature.name].notna().to_numpy()
            if config.missing == "exclude"
            else np.ones(len(data), dtype=bool)
        )
        feature_results, statistic = _error_resample_statistic(
            full, feature.name, levels, out, pending, metric
        )
        _, pending_results, statistics = shared.setdefault(
            kept.tobytes(), (full, {}, [])
        )
        pending_results.update(feature_results)
        statistics.append(statistic)
    for full, pending_results, statistics in shared.values():
        summarize_resamples(
            pending_results,
            resample_statistics(
                full,
                config,
                n_bootstraps,
                _combined(statistics),
                progress=progress,
            ),
            config,
        )
    return results


def _combined(statistics: list[_Statistic]) -> _Statistic:
    """One statistic returning every part's values for the same draw."""

    def evaluate(idx: np.ndarray) -> dict[Hashable, float]:
        return {key: v for part in statistics for key, v in part(idx).items()}

    return evaluate
