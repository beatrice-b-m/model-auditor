"""Matplotlib interval plots for evaluation results (loaded on demand)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from model_auditor.schemas import (
        FeatureEvaluation,
        LevelEvaluation,
        LevelMetric,
        ScoreEvaluation,
    )


def _is_plottable_level(lm: LevelMetric) -> bool:
    """Return True iff a LevelMetric has a non-NaN score and finite CI bounds.

    Levels with NaN scores (e.g., unobserved categorical placeholders) or
    None/NaN intervals (e.g., count metrics or missing bootstrap runs) are
    excluded from interval plots.
    """
    if not np.isfinite(lm.score):
        return False
    if lm.interval is None:
        return False
    lo, hi = lm.interval
    return bool(np.isfinite(lo) and np.isfinite(hi) and lo <= hi)


# Human-readable explanations for omitted levels, keyed by interval_status.
_INTERVAL_STATUS_MESSAGES = {
    "not_requested": "interval not requested",
    "undefined_estimate": "estimate undefined",
    "insufficient_resamples": "too few valid resamples",
    "too_many_invalid_resamples": "too many invalid resamples",
    "degenerate_distribution": "degenerate resampling distribution",
    "insufficient_clusters": "too few clusters for resampling",
}


def _describe_omission(lm: LevelMetric) -> str:
    """Return a readable reason why a level is not drawn."""
    if lm.interval is None:
        return _INTERVAL_STATUS_MESSAGES.get(lm.interval_status, lm.interval_status)
    return "nonfinite or reversed interval bounds"


def _boxes_overlap(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
    pad: float = 0.0,
) -> bool:
    """Return True when two ``(x0, y0, x1, y1)`` boxes overlap (inflated by pad)."""
    return not (
        first[2] + pad <= second[0]
        or second[2] + pad <= first[0]
        or first[3] + pad <= second[1]
        or second[3] + pad <= first[1]
    )


def _stack_annotations(
    ax,
    fig,
    x_positions: list[float],
    y_positions: list[float],
    texts: list[str],
    fontsize: float = 7.0,
    base_offset_pts: float = 5.0,
    row_gap_pts: float = 20.0,
    pad_pts: float = 4.0,
) -> None:
    """Annotate rotated points, stacking overlapping labels into extra rows.

    Labels are anchored above their point and assigned to the lowest row whose
    rendered box does not collide with an already-placed label.  Placement uses
    real display geometry (including each point's own vertical position), so
    labels stay disjoint even when point estimates differ.  The y-axis grows
    until the tallest label row fits inside the axes.
    """
    if not texts:
        return
    # Force a full draw so transforms reflect final layout.
    fig.canvas.draw()

    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath

    text_to_path = TextToPath()
    properties = FontProperties(size=fontsize)
    pixels_per_point = fig.dpi / 72.0
    widths: list[float] = []
    heights: list[float] = []
    for text in texts:
        lines = text.splitlines() or [""]
        widths.append(
            max(
                text_to_path.get_text_width_height_descent(line, properties, False)[0]
                for line in lines
            )
            * pixels_per_point
        )
        heights.append(len(lines) * fontsize * 1.25 * pixels_per_point)

    pad = pad_pts * pixels_per_point
    assignments: list[int] = []
    y0, y1 = ax.get_ylim()
    for _ in range(8):
        centers = [
            ax.transData.transform((x, y)) for x, y in zip(x_positions, y_positions)
        ]
        placed: list[tuple[float, float, float, float]] = []
        assignments = []
        highest = 0.0
        for (center_x, center_y), width, height in zip(centers, widths, heights):
            row = 0
            while True:
                offset = (base_offset_pts + row * row_gap_pts) * pixels_per_point
                box = (
                    center_x - width / 2,
                    center_y + offset,
                    center_x + width / 2,
                    center_y + offset + height,
                )
                if all(not _boxes_overlap(box, other, pad) for other in placed):
                    break
                row += 1
            placed.append(box)
            assignments.append(row)
            highest = max(highest, box[3])
        overflow = highest - ax.bbox.y1
        if overflow <= 0.5 or ax.bbox.height <= 0:
            break
        units_per_pixel = (y1 - y0) / ax.bbox.height
        y1 = y1 + overflow * units_per_pixel * 1.02
        ax.set_ylim(y0, y1)

    for index, text in enumerate(texts):
        if not text:
            continue
        offset = base_offset_pts + assignments[index] * row_gap_pts
        ax.annotate(
            text,
            xy=(x_positions[index], y_positions[index]),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )


def _layout_interval_figure(fig, ax, rotated: bool, omitted: bool) -> None:
    """Reserve physical space for rotated labels before placing annotations."""
    rect = (0, 0.08 if omitted else 0, 1, 1)
    if rotated:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        label_height = (
            max(
                (
                    label.get_window_extent(renderer).height
                    for label in ax.get_xticklabels()
                ),
                default=0,
            )
            / fig.dpi
        )
        fig.set_figheight(max(fig.get_figheight(), label_height + 3.5))
    fig.tight_layout(rect=rect)
    if rotated:
        # A numeric-axis expansion cannot create space when tick labels consume
        # the figure. Keep at least three inches for the data and annotations.
        for _ in range(3):
            shortfall = 3.0 - ax.get_window_extent().height / fig.dpi
            if shortfall <= 0:
                break
            fig.set_figheight(fig.get_figheight() + shortfall + 0.2)
            fig.tight_layout(rect=rect)


def _resolve_metric_key(
    metric: str,
    selected_features: list[str],
    features: dict[str, FeatureEvaluation],
) -> str:
    """Resolve a metric selector (name or label) to the internal metric name key.

    Performs exact name match first, then label match across all selected
    features.  Raises ValueError with actionable context if neither matches.

    Args:
        metric: User-supplied metric selector.
        selected_features: Feature names to search through.
        features: Feature evaluation dict from ScoreEvaluation.

    Returns:
        The internal metric name (key in LevelEvaluation.metrics).

    Raises:
        ValueError: If the metric is not found in any selected feature.
    """
    label_match: Optional[str] = None
    for fname in selected_features:
        feval = features[fname]
        for leval in feval.levels.values():
            # Exact name match takes priority over label match.
            if metric in leval.metrics:
                return metric
            # Record the first label match as a fallback.
            if label_match is None:
                for key, lm in leval.metrics.items():
                    if lm.label == metric:
                        label_match = key
    if label_match is not None:
        return label_match

    # Build a helpful error message from the first non-empty level.
    seen_names: list[str] = []
    seen_labels: list[str] = []
    for fname in selected_features:
        for leval in features[fname].levels.values():
            if leval.metrics:
                seen_names = sorted(leval.metrics.keys())
                seen_labels = sorted(lm.label for lm in leval.metrics.values())
                break
        if seen_names:
            break
    raise ValueError(
        f"Metric {metric!r} not found by name or label in the selected features. "
        f"Available names: {seen_names!r}, labels: {seen_labels!r}"
    )


def _partition_levels(
    candidates: list[tuple[str, LevelEvaluation]], metric_key: str
) -> tuple[list[tuple[str, LevelEvaluation, LevelMetric]], list[str]]:
    """Split levels carrying the metric into plotted rows and omission notes.

    Args:
        candidates: (name, level) pairs in display order.
        metric_key: Internal metric name.

    Returns:
        Plotted (name, level, metric) rows and "name: reason" strings for levels
        whose metric has no drawable interval. Levels without the metric are
        skipped."""
    plotted: list[tuple[str, LevelEvaluation, LevelMetric]] = []
    omitted: list[str] = []
    for name, leval in candidates:
        lm = leval.metrics.get(metric_key)
        if lm is None:
            continue
        if _is_plottable_level(lm):
            plotted.append((name, leval, lm))
        else:
            omitted.append(f"{name}: {_describe_omission(lm)}")
    return plotted, omitted


def _extract_level_counts(
    leval: "LevelEvaluation",
) -> tuple[Optional[int], Optional[int], Optional[int]]:
    """Extract (n, n_pos, n_neg) from a LevelEvaluation's metrics.

    Tries direct metric lookup first (metric names ``"n"``, ``"n_pos"``,
    ``"n_neg"``), then derives missing values from confusion-matrix component
    counts (n_tp, n_tn, n_fp, n_fn).  Returns ``None`` for any count that
    cannot be determined from the available metrics.
    """

    def _count(key: str) -> Optional[int]:
        if key in leval.support:
            return leval.support[key]
        lm = leval.metrics.get(key)
        if lm is not None and not pd.isna(lm.score):
            return int(lm.score)
        return None

    n = _count("n")
    n_pos = _count("n_pos")
    n_neg = _count("n_neg")
    n_tp = _count("n_tp")
    n_tn = _count("n_tn")
    n_fp = _count("n_fp")
    n_fn = _count("n_fn")

    # Derive n_pos and n_neg from confusion-matrix components when direct
    # count metrics are absent.
    if n_pos is None and n_tp is not None and n_fn is not None:
        n_pos = n_tp + n_fn
    if n_neg is None and n_tn is not None and n_fp is not None:
        n_neg = n_tn + n_fp

    # Derive total n last so it can use the (potentially derived) n_pos/n_neg.
    if n is None:
        if n_pos is not None and n_neg is not None:
            n = n_pos + n_neg
        elif (
            n_tp is not None
            and n_tn is not None
            and n_fp is not None
            and n_fn is not None
        ):
            n = n_tp + n_tn + n_fp + n_fn

    return n, n_pos, n_neg


def _format_level_annotation(
    n_level: Optional[int],
    n_overall: Optional[int],
    n_pos_level: Optional[int],
    n_neg_level: Optional[int],
    include_sample_size: bool,
    include_class_balance: bool,
) -> str:
    """Build annotation text for a single level point.

    Sample size fragment:    ``"N: {n_level} ({pct_of_overall}%)"``
    Class balance fragment:  ``"N Pos: {n_pos_level} ({pct_positive}%)"``

    ``NA`` placeholders are emitted for any value that cannot be computed
    (missing counts or zero denominator).  Returns an empty string when both
    ``include_sample_size`` and ``include_class_balance`` are ``False``.
    """
    fragments: list[str] = []

    if include_sample_size:
        if n_level is not None:
            if n_overall is not None and n_overall > 0:
                pct = 100.0 * n_level / n_overall
                fragments.append(f"N: {n_level} ({pct:.1f}%)")
            else:
                fragments.append(f"N: {n_level} (NA)")
        else:
            fragments.append("N: NA (NA)")

    if include_class_balance:
        if n_pos_level is not None:
            denom = n_pos_level + n_neg_level if n_neg_level is not None else None
            if denom is not None and denom > 0:
                pct = 100.0 * n_pos_level / denom
                fragments.append(f"N Pos: {n_pos_level} ({pct:.1f}%)")
            else:
                fragments.append(f"N Pos: {n_pos_level} (NA)")
        else:
            fragments.append("N Pos: NA (NA)")

    return "\n".join(fragments)


def _interval_plot_figsize(n_levels: int) -> tuple[float, float]:
    """Return (width, height) inches: 8 wide, 0.55 per level, at least 2.5 high."""
    return (8.0, max(2.5, n_levels * 0.55))


def plot_metric_intervals(
    evaluation: ScoreEvaluation,
    metric: str,
    feature_names: Optional[list[str]] = None,
    include_overall: bool = True,
    rotate_plots: bool = False,
    include_sample_size: bool = True,
    include_class_balance: bool = True,
) -> dict[str, tuple[Figure, Axes]]:
    """Implement ScoreEvaluation.plot_metric_intervals, which documents the contract.

    Args:
        evaluation: ScoreEvaluation to render; see the method's self.
        metric: See ScoreEvaluation.plot_metric_intervals.
        feature_names: See ScoreEvaluation.plot_metric_intervals.
        include_overall: See ScoreEvaluation.plot_metric_intervals.
        rotate_plots: See ScoreEvaluation.plot_metric_intervals.
        include_sample_size: See ScoreEvaluation.plot_metric_intervals.
        include_class_balance: See ScoreEvaluation.plot_metric_intervals.

    Returns:
        Feature name to (Figure, Axes), as the method documents."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for interval plots. "
            "Install it with: pip install matplotlib"
        ) from exc

    if not evaluation.features:
        raise ValueError("ScoreEvaluation has no features to plot.")

    # Always exclude the synthetic "overall" feature from standalone
    # subplots — it is shown as a comparator level inside each feature
    # subplot when include_overall=True.
    if feature_names is None:
        selected_features = [f for f in evaluation.features.keys() if f != "overall"]
    else:
        unknown = [f for f in feature_names if f not in evaluation.features]
        if unknown:
            raise ValueError(
                f"Unknown feature(s): {unknown!r}. "
                f"Available features: {list(evaluation.features.keys())!r}"
            )
        selected_features = [f for f in feature_names if f != "overall"]

    if not selected_features:
        raise ValueError(
            "No plottable features remain after excluding 'overall'. "
            "Provide at least one non-'overall' feature in feature_names."
        )

    # Resolve metric selector (name or label) to an internal metric key.
    metric_key = _resolve_metric_key(metric, selected_features, evaluation.features)

    # Resolve overall level data once: used both for prepending the
    # Overall comparator level and as the n_overall denominator in
    # sample-size annotations.
    overall_leval: Optional[LevelEvaluation] = None
    if "overall" in evaluation.features:
        overall_leval = evaluation.features["overall"].levels.get("Overall")
    n_overall: Optional[int] = None
    if overall_leval is not None:
        n_overall, _, _ = _extract_level_counts(overall_leval)

    plots: dict[str, tuple] = {}
    for fname in selected_features:
        feval = evaluation.features[fname]
        # Level insertion order is kept, so rows match to_dataframe().
        candidates = list(feval.levels.items())
        if include_overall and overall_leval is not None:
            candidates.insert(0, ("Overall", overall_leval))
        plotted, omitted = _partition_levels(candidates, metric_key)

        if not plotted:
            fig, ax = plt.subplots()
            ax.axis("off")
            ax.set_title(f"{feval.label}: {metric_key}")
            ax.text(
                0,
                1,
                "No estimable intervals\n" + "\n".join(omitted),
                va="top",
                transform=ax.transAxes,
            )
            plots[fname] = (fig, ax)
            continue

        # The label comes from the feature's first level carrying the metric.
        metric_label = next(
            (
                lm.label
                for leval in feval.levels.values()
                if (lm := leval.metrics.get(metric_key)) is not None
            ),
            metric_key,
        )
        names = [name for name, _, _ in plotted]
        scores = [float(lm.score) for _, _, lm in plotted]
        lowers = [lm.interval[0] for _, _, lm in plotted]  # type: ignore[index]
        uppers = [lm.interval[1] for _, _, lm in plotted]  # type: ignore[index]
        texts: list[str] = []
        if include_sample_size or include_class_balance:
            for _, leval, _ in plotted:
                n_level, n_pos, n_neg = _extract_level_counts(leval)
                texts.append(
                    _format_level_annotation(
                        n_level,
                        n_overall,
                        n_pos,
                        n_neg,
                        include_sample_size,
                        include_class_balance,
                    )
                )

        fig, ax = plt.subplots(figsize=_interval_plot_figsize(len(plotted)))
        ax.set_title(f"{feval.label}: {metric_label}")
        if rotate_plots:
            _draw_rotated(ax, names, scores, lowers, uppers, metric_label)
        else:
            _draw_horizontal(
                fig, ax, names, scores, lowers, uppers, metric_label, texts
            )

        if omitted:
            fig.text(
                0.01, 0.01, "Not drawn: " + "; ".join(omitted), fontsize=8, wrap=True
            )
        _layout_interval_figure(fig, ax, rotate_plots, bool(omitted))

        if rotate_plots and texts:
            # Stack after layout so collision detection uses final geometry.
            # Start above both the estimate and its interval, including
            # percentile intervals that do not contain the point estimate.
            x = list(range(len(names)))
            _stack_annotations(ax, fig, x, np.maximum(scores, uppers), texts)

        plots[fname] = (fig, ax)

    return plots


def _whiskers(
    scores: list[float], lowers: list[float], uppers: list[float]
) -> tuple[np.ndarray, list[list[float]]]:
    """Return whisker anchors and (below, above) error lengths.

    Percentile CIs need not contain the original-sample estimate, so whiskers
    are drawn about the estimate clipped into its interval."""
    anchors = np.clip(scores, lowers, uppers)
    return anchors, [(anchors - lowers).tolist(), (uppers - anchors).tolist()]


def _draw_horizontal(
    fig: Figure,
    ax: Axes,
    names: list[str],
    scores: list[float],
    lowers: list[float],
    uppers: list[float],
    metric_label: str,
    texts: list[str],
) -> None:
    """Draw estimates on x and levels on y, with annotations left of the labels."""
    import matplotlib.transforms as mtransforms

    anchors, errors = _whiskers(scores, lowers, uppers)
    y = list(range(len(names)))
    (points,) = ax.plot(scores, y, "o")
    ax.errorbar(
        x=anchors, y=y, xerr=errors, fmt="none", ecolor=points.get_color(), capsize=4
    )
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    # Invert y so the first level is at the top, matching to_dataframe().
    ax.invert_yaxis()
    ax.set_xlabel(metric_label)
    if not texts:
        return

    # Fixed axes-x (left of the y-tick labels) with data-y per level.
    transform = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    renderer = fig.canvas.get_renderer()
    label_width = (
        max(label.get_window_extent(renderer).width for label in ax.get_yticklabels())
        * 72
        / fig.dpi
    )
    for level_y, text in zip(y, texts):
        if text:
            ax.annotate(
                text,
                xy=(-0.02, level_y),
                xycoords=transform,
                xytext=(-label_width - 8, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=7,
            )


def _draw_rotated(
    ax: Axes,
    names: list[str],
    scores: list[float],
    lowers: list[float],
    uppers: list[float],
    metric_label: str,
) -> None:
    """Draw levels on x and estimates on y; annotations are stacked after layout."""
    anchors, errors = _whiskers(scores, lowers, uppers)
    x = list(range(len(names)))
    (points,) = ax.plot(x, scores, "o")
    ax.errorbar(
        x=x, y=anchors, yerr=errors, fmt="none", ecolor=points.get_color(), capsize=4
    )
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylabel(metric_label)
