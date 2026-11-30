"""Private table builders behind the result classes' DataFrame exports.

Level, feature and score results all reduce to a list of rows, each pairing an
index key with one ``LevelEvaluation``. A scalar key gives a flat index; tuple
keys give an unnamed MultiIndex. ``format_table`` and ``style_table`` build
every formatted and styled table from those rows.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from pandas.io.formats.style import Styler

    from model_auditor.schemas import ErrorEvaluation, LevelEvaluation, LevelMetric

Rows = Sequence[tuple[Hashable, "LevelEvaluation"]]


def _is_count_metric(metric_name: str) -> bool:
    """Check if a metric is a count metric (excluded from performance styling by default).

    Count metrics are identified by exact matching against known names,
    not prefix matching. This prevents misclassifying performance
    metrics like tpr/tnr/fpr/fnr as count metrics.

    Args:
        metric_name: Name of the metric to check.

    Returns:
        True if the metric is a count metric, False otherwise.
    """
    metric_name_upper = metric_name.upper()
    # Count metrics: exact matches only (case-insensitive)
    # Names with underscore prefix: n, n_tp, n_tn, n_fp, n_fn, n_pos, n_neg
    # Labels without prefix: N, TP, TN, FP, FN, Pos, Neg (with or without dots)
    count_metrics = {
        "N",
        "TP",
        "TN",
        "FP",
        "FN",
        "POS",
        "NEG",
        "POS.",
        "NEG.",  # labels (with and without dots)
        "N_TP",
        "N_TN",
        "N_FP",
        "N_FN",
        "N_POS",
        "N_NEG",  # with underscore
    }
    return metric_name_upper in count_metrics


def _key(metric: LevelMetric, metric_labels: bool) -> str:
    return metric.label if metric_labels else metric.name


def _cell(metric: LevelMetric, n_decimals: int) -> str:
    if metric.interval is not None:
        lower, upper = metric.interval
        return (
            f"{metric.score:.{n_decimals}f} "
            f"({lower:.{n_decimals}f}, {upper:.{n_decimals}f})"
        )
    if isinstance(metric.score, float):
        return f"{metric.score:.{n_decimals}f}"
    return f"{metric.score:,}"  # integer counts get thousands separators


def _frame(records: list[dict], keys: list[Hashable]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    index = (
        pd.MultiIndex.from_tuples(keys)
        if isinstance(keys[0], tuple)
        else pd.Index(keys)
    )
    frame = pd.DataFrame(records, index=index)
    if frame.columns.empty:
        frame.columns = pd.RangeIndex(0)
    return frame


def format_table(rows: Rows, n_decimals: int, metric_labels: bool) -> pd.DataFrame:
    """Formatted strings, one row per level and one column per metric.

    Columns follow first appearance; a metric absent at a level is NaN. A
    tested metric adds a "<metric> test" column right after it.
    """
    records = []
    for _, level in rows:
        record: dict[str, str] = {}
        for metric in level.metrics.values():
            key = _key(metric, metric_labels)
            record[key] = _cell(metric, n_decimals)
            if metric.hypothesis is not None:
                record[f"{key} test"] = metric.hypothesis.summary(n_decimals)
        records.append(record)
    return _frame(records, [key for key, _ in rows])


def _tier_styles(
    values: pd.Series,
    lower_better: bool,
    low_color: str,
    medium_color: str,
    high_color: str,
) -> list[str]:
    """Rank a column once, retaining strict-less-than tie behavior and NaN blanks."""
    count = values.count()
    if not count:
        return [""] * len(values)
    if values.nunique() == 1:
        return [
            "" if pd.isna(v) else f"background-color: {medium_color}" for v in values
        ]
    percentiles = (values.rank(method="min") - 1) / count
    low, high = (high_color, low_color) if lower_better else (low_color, high_color)
    return [
        ""
        if pd.isna(rank)
        else f"background-color: {high if rank >= 2 / 3 else medium_color if rank >= 1 / 3 else low}"
        for rank in percentiles
    ]


def style_table(
    rows: Rows,
    n_decimals: int,
    metric_labels: bool,
    include_count_metrics: bool,
    low_color: str,
    medium_color: str,
    high_color: str,
    rank: bool,
) -> Styler:
    """The formatted table as a Styler; see LevelEvaluation.style_dataframe.

    With rank=True, each metric with a "higher" or "lower" direction is ranked
    within the first index level (a feature), never across features.
    """
    display = format_table(rows, n_decimals, metric_labels)
    if not rank:
        return display.style

    scores: list[dict[str, float]] = []
    directions: dict[str, str | None] = {}
    for _, level in rows:
        scores.append({})
        for metric in level.metrics.values():
            key = _key(metric, metric_labels)
            scores[-1][key] = metric.score
            directions[key] = metric.direction
    numeric = pd.DataFrame(scores, index=display.index)

    styles = pd.DataFrame("", index=display.index, columns=display.columns)
    for key, direction in directions.items():
        if direction not in {"higher", "lower"}:
            continue
        if not include_count_metrics and _is_count_metric(key):
            continue
        colors = (direction == "lower", low_color, medium_color, high_color)
        values = numeric[key]
        if isinstance(values.index, pd.MultiIndex):
            styles[key] = values.groupby(level=0, sort=False).transform(
                lambda group: _tier_styles(group, *colors)
            )
        else:
            styles[key] = _tier_styles(values, *colors)
    return display.style.apply(lambda _: styles, axis=None)


def error_metric_columns(
    evaluation: ErrorEvaluation, metric_labels: bool
) -> tuple[str, str, str]:
    """Estimate, CI lower and CI upper column names for the error metric.

    IDs give "<name>", "<name>_ci_lower" and "<name>_ci_upper". Labels give
    "<label>" and "<label> 95% CI Lower"/"Upper" at the configured confidence
    level, abbreviated to "OR" for the odds ratio.
    """
    name = evaluation.metadata.get("error_metric", "odds_ratio")
    if not metric_labels:
        return name, f"{name}_ci_lower", f"{name}_ci_upper"
    label = next(
        (
            level.metrics[name].label
            for group in evaluation.groups.values()
            for feature in group.features.values()
            for level in feature.levels.values()
            if name in level.metrics
        ),
        "Odds Ratio" if name == "odds_ratio" else name,
    )
    prefix = "OR" if name == "odds_ratio" else label
    confidence = 100 * evaluation.metadata.get("inference", {}).get(
        "confidence_level", 0.95
    )
    return (
        label,
        f"{prefix} {confidence:g}% CI Lower",
        f"{prefix} {confidence:g}% CI Upper",
    )


def error_table(evaluation: ErrorEvaluation, metric_labels: bool) -> pd.DataFrame:
    """Numeric wide error table; see ErrorEvaluation.to_dataframe."""
    if not evaluation.groups:
        return pd.DataFrame()
    nan = float("nan")
    key = evaluation.metadata.get("error_metric", "odds_ratio")
    estimate, lower, upper = error_metric_columns(evaluation, metric_labels)
    total = evaluation.global_total_n or nan
    support = evaluation.support_data

    keys: list[tuple[str, str]] = []
    records: list[dict[tuple[str, str], float]] = []
    # All groups are evaluated over the same features and levels.
    for feature in next(iter(evaluation.groups.values())).features.values():
        for level_name in feature.levels:
            counts = {
                group: support.get(group, {}).get(feature.name, {}).get(level_name, {})
                for group in evaluation.groups
            }
            n = {group: int(c.get("n", 0)) for group, c in counts.items()}
            n_pos = n.get("tp", 0) + n.get("fn", 0)
            n_neg = n.get("tn", 0) + n.get("fp", 0)
            # Neg % is omitted: it is 1 - Pos %.
            record = {
                ("Overall", "N"): n_pos + n_neg,
                ("Overall", "% overall"): (n_pos + n_neg) / total,
                ("Overall", "N_pos"): n_pos,
                ("Overall", "N_neg"): n_neg,
                ("Overall", "Pos %"): n_pos / (n_pos + n_neg) if n_pos + n_neg else nan,
            }
            for group, result in evaluation.groups.items():
                section = group.upper()
                metric = (
                    result.features[feature.name].levels[level_name].metrics.get(key)
                )
                interval = (metric.interval if metric else None) or (nan, nan)
                record[(section, "N")] = n[group]
                record[(section, "% overall")] = float(
                    counts[group].get("pct_overall", 0.0)
                )
                record[(section, "% group")] = float(
                    counts[group].get("pct_group", 0.0)
                )
                record[(section, estimate)] = metric.score if metric else nan
                record[(section, lower)] = interval[0]
                record[(section, upper)] = interval[1]
            keys.append((feature.label, level_name))
            records.append(record)

    frame = pd.DataFrame(
        records, index=pd.MultiIndex.from_tuples(keys, names=["feature", "level"])
    )
    frame.columns = pd.MultiIndex.from_tuples(list(frame.columns))
    return frame


def _estimate_text(value: float, lower: float, upper: float, n_decimals: int) -> str:
    if pd.isna(value):
        return "\u2014"
    text = f"{value:.{n_decimals}f}"
    if pd.isna(lower) or pd.isna(upper):
        return text
    return f"{text} ({lower:.{n_decimals}f}, {upper:.{n_decimals}f})"


def format_error_table(
    evaluation: ErrorEvaluation, n_decimals: int, metric_labels: bool
) -> Styler:
    """Formatted error table; see ErrorEvaluation.style_dataframe.

    Estimates fold their interval into one cell, CI columns are dropped,
    integer columns get thousands separators and NaN shows as an em dash.
    """
    numeric = error_table(evaluation, metric_labels)
    if numeric.empty:
        return numeric.style
    estimate, lower, upper = error_metric_columns(evaluation, metric_labels)
    display: dict[tuple[str, str], list[str]] = {}
    for (section, column), values in numeric.items():
        if column in (lower, upper):
            continue
        if column == estimate:
            cells = [
                _estimate_text(*bounds, n_decimals)
                for bounds in zip(
                    values, numeric[(section, lower)], numeric[(section, upper)]
                )
            ]
        elif pd.api.types.is_integer_dtype(values):
            cells = [f"{v:,}" for v in values]
        else:
            cells = ["\u2014" if pd.isna(v) else f"{v:.{n_decimals}f}" for v in values]
        display[(section, column)] = cells
    return pd.DataFrame(display, index=numeric.index, dtype=object).style
