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


def style_dataframe(
    evaluation: ErrorEvaluation,
    n_decimals: int = 3,
    metric_labels: bool = False,
    include_count_metrics: bool = False,
    low_color: str = "#f8d7da",
    medium_color: str = "#fff3cd",
    high_color: str = "#d4edda",
) -> Styler:
    """Render style dataframe; see the public method for options."""
    numeric_df = evaluation.to_dataframe(metric_labels=metric_labels)
    if numeric_df.empty:
        return numeric_df.style

    or_col_name = "Odds Ratio" if metric_labels else "odds_ratio"
    confidence = 100 * evaluation.metadata.get("inference", {}).get(
        "confidence_level", 0.95
    )
    or_ci_lower_name = (
        f"OR {confidence:g}% CI Lower" if metric_labels else "odds_ratio_ci_lower"
    )
    or_ci_upper_name = (
        f"OR {confidence:g}% CI Upper" if metric_labels else "odds_ratio_ci_upper"
    )

    # CI bound columns are folded into the OR display string; drop them from
    # the visible output so the table stays narrow.
    ci_col_names = {or_ci_lower_name, or_ci_upper_name}
    display_cols = [c for c in numeric_df.columns if c[1] not in ci_col_names]

    # Build display DataFrame (string-formatted, no CI bound columns).
    display_df = pd.DataFrame(
        index=numeric_df.index,
        columns=pd.MultiIndex.from_tuples(display_cols),
        dtype=object,
    )
    for col in display_cols:
        section, metric = col
        if metric == or_col_name:
            # Fold CI bounds inline: 'or (lo, hi)' when available.
            ci_lower_col = (section, or_ci_lower_name)
            ci_upper_col = (section, or_ci_upper_name)
            formatted = []
            for idx in numeric_df.index:
                or_val = numeric_df.loc[idx, col]
                if pd.isna(or_val):
                    formatted.append("—")
                else:
                    lo = (
                        numeric_df.loc[idx, ci_lower_col]
                        if ci_lower_col in numeric_df.columns
                        else float("nan")
                    )
                    hi = (
                        numeric_df.loc[idx, ci_upper_col]
                        if ci_upper_col in numeric_df.columns
                        else float("nan")
                    )
                    if not pd.isna(lo) and not pd.isna(hi):
                        formatted.append(
                            f"{or_val:.{n_decimals}f} ({lo:.{n_decimals}f}, {hi:.{n_decimals}f})"
                        )
                    else:
                        formatted.append(f"{or_val:.{n_decimals}f}")
            display_df[col] = formatted
        elif metric in ("N", "N_pos", "N_neg"):
            # Integer counts: thousands separator, em dash for NaN.
            display_df[col] = [
                "—" if pd.isna(v) else f"{int(v):,}" for v in numeric_df[col]
            ]
        else:
            # Percentages and ratios: fixed decimal, em dash for NaN.
            display_df[col] = [
                "—" if pd.isna(v) else f"{v:.{n_decimals}f}" for v in numeric_df[col]
            ]

    return display_df.style
