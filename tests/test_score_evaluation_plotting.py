"""Tests for ScoreEvaluation.plot_metric_intervals.

All checks go through the public method and the figures it returns.

Coverage:
- Which levels are drawn (finite score, finite ordered bounds) and the
  "Not drawn" caption for the rest.
- Metric selection by name or label, and the axis label fallback.
- Annotation text: counts read or derived from level metrics, percentages
  and NA placeholders.
- Figure size per number of drawn levels.
- Success paths: name match, label match, feature_names=None, subset,
  level exclusion (NaN score / None interval), output dict order.
- Failure paths: empty features, unknown feature, unknown metric,
  all-excluded levels.
- End-to-end integration via a full Auditor + bootstrap evaluation.
"""

import matplotlib.axes
import matplotlib.figure
import pytest
from matplotlib.text import Annotation

from model_auditor.schemas import (
    FeatureEvaluation,
    LevelEvaluation,
    LevelMetric,
    ScoreEvaluation,
)

# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def _make_level(
    name: str,
    score: float,
    interval: "tuple[float, float] | None" = None,
) -> LevelEvaluation:
    """Build a LevelEvaluation with one metric (sensitivity)."""
    leval = LevelEvaluation(name=name)
    leval.metrics["sensitivity"] = LevelMetric(
        name="sensitivity",
        label="Sensitivity",
        score=score,
        interval=interval,
    )
    return leval


def _make_feature(
    name: str,
    label: str,
    levels: "dict[str, LevelEvaluation]",
) -> FeatureEvaluation:
    """Build a FeatureEvaluation from a {level_name: LevelEvaluation} dict."""
    feval = FeatureEvaluation(name=name, label=label)
    feval.levels.update(levels)
    return feval


def _make_score_eval(features: "dict[str, FeatureEvaluation]") -> ScoreEvaluation:
    """Build a ScoreEvaluation from a {feature_name: FeatureEvaluation} dict."""
    seval = ScoreEvaluation(name="score", label="Score")
    seval.features.update(features)
    return seval


def _two_feature_score_eval() -> ScoreEvaluation:
    """Score evaluation with two features, all levels having finite CI bounds."""
    return _make_score_eval(
        {
            "sex": _make_feature(
                "sex",
                "Sex",
                {
                    "M": _make_level("M", 0.85, (0.80, 0.90)),
                    "F": _make_level("F", 0.78, (0.72, 0.84)),
                },
            ),
            "age": _make_feature(
                "age",
                "Age Group",
                {
                    "Young": _make_level("Young", 0.82, (0.76, 0.88)),
                    "Old": _make_level("Old", 0.75, (0.68, 0.82)),
                },
            ),
        }
    )


def _caption(fig) -> str:
    """Return the figure-level text (the "Not drawn" caption)."""
    return "\n".join(text.get_text() for text in fig.texts)


def _ytick_labels(ax) -> list[str]:
    return [t.get_text() for t in ax.get_yticklabels()]


# ===========================================================================
# Level plottability: which levels are drawn
# ===========================================================================


@pytest.mark.parametrize(
    ("score", "interval", "drawn"),
    [
        (0.8, (0.7, 0.9), True),
        (float("nan"), (0.7, 0.9), False),
        (0.8, None, False),
        (0.8, (float("nan"), 0.9), False),
        (0.8, (0.7, float("nan")), False),
        # Integer scores are valid; the check must not crash on them.
        (100, (90, 110), True),
        # Score of 0.0 is a valid float, not NaN.
        (0.0, (0.0, 0.05), True),
        (float("inf"), (0.1, 0.9), False),
        (0.5, (0.1, float("inf")), False),
        (0.5, (0.9, 0.1), False),
    ],
)
def test_level_is_drawn_only_with_finite_score_and_ordered_bounds(
    score, interval, drawn
):
    results = _make_score_eval(
        {
            "grp": _make_feature(
                "grp",
                "Group",
                {
                    "ref": _make_level("ref", 0.5, (0.4, 0.6)),
                    "X": _make_level("X", score, interval),
                },
            )
        }
    )
    fig, ax = results.plot_metric_intervals("sensitivity")["grp"]
    assert ("X" in _ytick_labels(ax)) is drawn
    assert ("X:" in _caption(fig)) is not drawn


# ===========================================================================
# TestMetricSelection: name/label resolution and axis labels
# ===========================================================================


class TestMetricSelection:
    """Metric selectors resolve by name first, then label."""

    def test_name_takes_priority_over_label(self):
        """When name and label are both valid selectors, name wins."""
        # Build a feature where a metric's label happens to equal the name of
        # a *different* metric.  The name-match must win.
        feval = FeatureEvaluation(name="f", label="F")
        leval = LevelEvaluation(name="lvl")
        leval.metrics["auroc"] = LevelMetric(
            name="auroc", label="AUPRC", score=0.9, interval=(0.85, 0.95)
        )
        leval.metrics["auprc"] = LevelMetric(
            name="auprc", label="auroc", score=0.8, interval=(0.75, 0.85)
        )
        feval.levels["lvl"] = leval
        _, ax = _make_score_eval({"f": feval}).plot_metric_intervals("auroc")["f"]
        assert ax.get_xlabel() == "AUPRC"
        assert ax.lines[0].get_xdata().tolist() == [0.9]

    def test_label_selects_metric_by_its_name(self):
        _, ax = _two_feature_score_eval().plot_metric_intervals("Sensitivity")["sex"]
        assert ax.get_xlabel() == "Sensitivity"
        assert ax.lines[0].get_xdata().tolist() == [0.85, 0.78]

    def test_axis_label_falls_back_to_metric_name(self):
        """A feature whose levels lack the metric is labelled with its name.

        Only the Overall comparator is drawn for such features, so the axis
        label cannot come from the feature's own levels.
        """
        absent = LevelEvaluation(name="lvl")
        absent.metrics["auroc"] = LevelMetric(
            name="auroc", label="AUROC", score=0.9, interval=(0.85, 0.95)
        )
        results = _make_score_eval(
            {
                "overall": _make_feature(
                    "overall",
                    "Overall",
                    {"Overall": _make_level("Overall", 0.82, (0.78, 0.86))},
                ),
                "sex": _make_feature(
                    "sex", "Sex", {"M": _make_level("M", 0.85, (0.80, 0.90))}
                ),
                "empty": FeatureEvaluation(name="empty", label="Empty"),
                "absent": _make_feature("absent", "Absent", {"lvl": absent}),
            }
        )
        plots = results.plot_metric_intervals("sensitivity", include_overall=True)
        assert plots["sex"][1].get_xlabel() == "Sensitivity"
        for fname in ("empty", "absent"):
            ax = plots[fname][1]
            assert _ytick_labels(ax) == ["Overall"], fname
            assert ax.get_xlabel() == "sensitivity", fname


# ===========================================================================
# TestPlotMetricIntervalsSuccess
# ===========================================================================


class TestPlotMetricIntervalsSuccess:
    """Success paths for ScoreEvaluation.plot_metric_intervals."""

    def test_returns_dict_keyed_by_feature_name(self):
        results = _two_feature_score_eval()
        plots = results.plot_metric_intervals("sensitivity")
        assert set(plots.keys()) == {"sex", "age"}

    def test_each_value_is_figure_axes_tuple(self):
        results = _two_feature_score_eval()
        plots = results.plot_metric_intervals("sensitivity")
        for fname, (fig, ax) in plots.items():
            assert isinstance(fig, matplotlib.figure.Figure), fname
            assert isinstance(ax, matplotlib.axes.Axes), fname

    def test_metric_by_name(self):
        results = _two_feature_score_eval()
        plots = results.plot_metric_intervals("sensitivity")
        assert len(plots) == 2

    def test_metric_by_label(self):
        results = _two_feature_score_eval()
        plots = results.plot_metric_intervals("Sensitivity")
        assert len(plots) == 2

    def test_metric_by_name_and_label_produce_same_keys(self):
        results = _two_feature_score_eval()
        by_name = results.plot_metric_intervals("sensitivity")
        by_label = results.plot_metric_intervals("Sensitivity")
        assert set(by_name.keys()) == set(by_label.keys())

    def test_feature_names_none_returns_all_features(self):
        results = _two_feature_score_eval()
        plots = results.plot_metric_intervals("sensitivity", feature_names=None)
        assert set(plots.keys()) == {"sex", "age"}

    def test_feature_names_subset_returns_only_specified(self):
        results = _two_feature_score_eval()
        plots = results.plot_metric_intervals("sensitivity", feature_names=["sex"])
        assert list(plots.keys()) == ["sex"]
        assert "age" not in plots

    def test_feature_names_order_preserved_in_output(self):
        """Output dict preserves the order of feature_names, not features dict order."""
        results = _two_feature_score_eval()
        plots = results.plot_metric_intervals(
            "sensitivity", feature_names=["age", "sex"]
        )
        assert list(plots.keys()) == ["age", "sex"]

    def test_ytick_labels_match_level_names(self):
        results = _two_feature_score_eval()
        fig, ax = results.plot_metric_intervals("sensitivity")["sex"]
        labels = [t.get_text() for t in ax.get_yticklabels()]
        assert labels == ["M", "F"]

    def test_xlabel_is_metric_display_label(self):
        results = _two_feature_score_eval()
        fig, ax = results.plot_metric_intervals("sensitivity")["sex"]
        assert ax.get_xlabel() == "Sensitivity"

    def test_title_includes_feature_label(self):
        results = _two_feature_score_eval()
        fig, ax = results.plot_metric_intervals("sensitivity")["sex"]
        assert "Sex" in ax.get_title()

    def test_title_includes_metric_label(self):
        results = _two_feature_score_eval()
        fig, ax = results.plot_metric_intervals("sensitivity")["sex"]
        assert "Sensitivity" in ax.get_title()

    def test_levels_without_ci_silently_excluded(self):
        """Levels with None interval are excluded; the rest are plotted."""
        feval = _make_feature(
            "sex",
            "Sex",
            {
                "M": _make_level("M", 0.85, (0.80, 0.90)),  # plottable
                "F": _make_level("F", 0.78, None),  # excluded
            },
        )
        results = _make_score_eval({"sex": feval})
        plots = results.plot_metric_intervals("sensitivity")
        labels = [t.get_text() for t in plots["sex"][1].get_yticklabels()]
        assert labels == ["M"]
        assert "F" not in labels

    def test_nan_score_levels_silently_excluded(self):
        """Levels with NaN scores (e.g., categorical placeholders) are excluded."""
        feval = _make_feature(
            "sex",
            "Sex",
            {
                "M": _make_level("M", 0.85, (0.80, 0.90)),
                "Unknown": _make_level("Unknown", float("nan"), None),
            },
        )
        results = _make_score_eval({"sex": feval})
        plots = results.plot_metric_intervals("sensitivity")
        labels = [t.get_text() for t in plots["sex"][1].get_yticklabels()]
        assert labels == ["M"]
        assert "Unknown" not in labels

    def test_level_insertion_order_preserved(self):
        """Y-axis order matches level insertion order in FeatureEvaluation.levels."""
        feval = _make_feature(
            "grp",
            "Group",
            {
                "C": _make_level("C", 0.9, (0.85, 0.95)),
                "B": _make_level("B", 0.8, (0.75, 0.85)),
                "A": _make_level("A", 0.7, (0.65, 0.75)),
            },
        )
        results = _make_score_eval({"grp": feval})
        fig, ax = results.plot_metric_intervals("sensitivity")["grp"]
        labels = [t.get_text() for t in ax.get_yticklabels()]
        # Insertion order C → B → A must be preserved (y-axis is inverted,
        # so first-inserted is at the top which is displayed first).
        assert labels == ["C", "B", "A"]


# ===========================================================================
# TestPlotMetricIntervalsErrors
# ===========================================================================


class TestPlotMetricIntervalsErrors:
    """Error paths for ScoreEvaluation.plot_metric_intervals."""

    def test_empty_features_raises_value_error(self):
        results = ScoreEvaluation(name="s", label="S")
        with pytest.raises(ValueError, match="no features"):
            results.plot_metric_intervals("sensitivity")

    def test_unknown_feature_in_feature_names_raises(self):
        results = _two_feature_score_eval()
        with pytest.raises(ValueError, match="Unknown feature"):
            results.plot_metric_intervals("sensitivity", feature_names=["nonexistent"])

    def test_unknown_feature_error_message_lists_available(self):
        results = _two_feature_score_eval()
        with pytest.raises(ValueError) as exc_info:
            results.plot_metric_intervals("sensitivity", feature_names=["nonexistent"])
        msg = str(exc_info.value)
        # At least one valid feature name must appear in the error message.
        assert "sex" in msg or "age" in msg

    def test_unknown_metric_raises_value_error(self):
        results = _two_feature_score_eval()
        with pytest.raises(ValueError, match="not found"):
            results.plot_metric_intervals("completely_made_up_metric")

    def test_unknown_metric_error_message_lists_available(self):
        results = _two_feature_score_eval()
        with pytest.raises(ValueError) as exc_info:
            results.plot_metric_intervals("completely_made_up_metric")
        msg = str(exc_info.value)
        # Both the internal name and the display label must appear in the message.
        assert "sensitivity" in msg
        assert "Sensitivity" in msg

    def test_all_levels_no_ci_are_named_in_placeholder_plot(self):
        """Groups without estimable intervals remain explicitly visible."""
        feval = _make_feature(
            "sex",
            "Sex",
            {
                "M": _make_level("M", 0.85, None),
                "F": _make_level("F", 0.78, None),
            },
        )
        results = _make_score_eval({"sex": feval})
        plots = results.plot_metric_intervals("sensitivity")
        text = " ".join(t.get_text() for t in plots["sex"][1].texts)
        assert "No estimable intervals" in text
        assert all(name in text for name in ["M", "F"])

    def test_all_levels_nan_score_are_named_in_placeholder_plot(self):
        """All-NaN scores retain their labels and diagnostic text."""
        feval = _make_feature(
            "grp",
            "Group",
            {
                "A": _make_level("A", float("nan"), (0.80, 0.90)),
                "B": _make_level("B", float("nan"), (0.72, 0.84)),
            },
        )
        results = _make_score_eval({"grp": feval})
        plots = results.plot_metric_intervals("sensitivity")
        text = " ".join(t.get_text() for t in plots["grp"][1].texts)
        assert "No estimable intervals" in text
        assert all(name in text for name in ["A", "B"])

    def test_no_plottable_ci_error_message_names_feature(self):
        """The placeholder plot identifies the feature and affected level."""
        feval = _make_feature(
            "diagnosis",
            "Diagnosis",
            {"pos": _make_level("pos", 0.9, None)},
        )
        results = _make_score_eval({"diagnosis": feval})
        plots = results.plot_metric_intervals("sensitivity")
        assert "Diagnosis" in plots["diagnosis"][1].get_title()
        assert "pos" in plots["diagnosis"][1].texts[0].get_text()

    def test_first_valid_feature_success_second_no_ci_raises(self):
        """A feature without CIs does not prevent rendering other features."""
        results = _make_score_eval(
            {
                "sex": _make_feature(
                    "sex",
                    "Sex",
                    {"M": _make_level("M", 0.85, (0.80, 0.90))},  # OK
                ),
                "age": _make_feature(
                    "age",
                    "Age",
                    {"Y": _make_level("Y", 0.78, None)},  # no CI
                ),
            }
        )
        plots = results.plot_metric_intervals("sensitivity")
        assert set(plots) == {"sex", "age"}
        assert "Y" in plots["age"][1].texts[0].get_text()


# ===========================================================================
# TestEndToEnd — integration smoke test via full Auditor pipeline
# ===========================================================================


class TestEndToEndPlotting:
    """Full pipeline: Auditor.evaluate_metrics → plot_metric_intervals.

    Verifies that CI data produced by bootstrap resampling is correctly
    surfaced in the interval plots.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def results(cls):
        import pandas as pd

        from model_auditor import Auditor
        from model_auditor.metrics import Sensitivity, Specificity

        rows = []
        for grp, n_pos, n_neg in [("A", 8, 5), ("B", 6, 7), ("C", 4, 3)]:
            rows += [{"group": grp, "score": 0.8, "label": 1}] * n_pos
            rows += [{"group": grp, "score": 0.2, "label": 0}] * n_neg
        df = pd.DataFrame(rows)

        auditor = Auditor()
        auditor.add_data(df)
        auditor.add_feature(name="group")
        auditor.add_score(name="score", threshold=0.5)
        auditor.add_outcome(name="label")
        auditor.set_metrics([Sensitivity(), Specificity()])
        return auditor.evaluate_metrics(score_name="score", n_bootstraps=50)

    def test_returns_figure_per_feature(self, results):
        plots = results.plot_metric_intervals("sensitivity")
        assert "group" in plots
        fig, ax = plots["group"]
        assert isinstance(fig, matplotlib.figure.Figure)

    def test_name_and_label_return_same_features(self, results):
        by_name = results.plot_metric_intervals("sensitivity")
        by_label = results.plot_metric_intervals("Sensitivity")
        assert set(by_name.keys()) == set(by_label.keys())

    def test_yticks_match_observed_levels(self, results):
        fig, ax = results.plot_metric_intervals("sensitivity")["group"]
        labels = [t.get_text() for t in ax.get_yticklabels()]
        # All observed groups must appear in the plot.
        assert "A" in labels
        assert "B" in labels
        assert "C" in labels

    def test_specificity_also_plottable_by_label(self, results):
        plots = results.plot_metric_intervals("Specificity")
        assert "group" in plots

    def test_feature_names_subset_works_end_to_end(self, results):
        plots = results.plot_metric_intervals("sensitivity", feature_names=["group"])
        assert list(plots.keys()) == ["group"]


# ---------------------------------------------------------------------------
# Shared helper for annotation extraction
# ---------------------------------------------------------------------------


def _annotation_texts(ax) -> list[str]:
    """Return text content of all Annotation objects on the axes."""
    return [
        child.get_text() for child in ax.get_children() if isinstance(child, Annotation)
    ]


# ---------------------------------------------------------------------------
# Helper: LevelEvaluation with count metrics
# ---------------------------------------------------------------------------


def _make_level_with_counts(
    name: str,
    score: float,
    interval: "tuple[float, float]",
    n: int,
    n_pos: int,
    n_neg: int,
) -> LevelEvaluation:
    """Build a LevelEvaluation with sensitivity and count metrics."""
    leval = LevelEvaluation(name=name)
    leval.metrics["sensitivity"] = LevelMetric(
        name="sensitivity", label="Sensitivity", score=score, interval=interval
    )
    leval.metrics["n"] = LevelMetric(name="n", label="N", score=n)
    leval.metrics["n_pos"] = LevelMetric(name="n_pos", label="Pos.", score=n_pos)
    leval.metrics["n_neg"] = LevelMetric(name="n_neg", label="Neg.", score=n_neg)
    return leval


# ---------------------------------------------------------------------------
# Helper: ScoreEvaluation with 'overall' and 'sex' features
# ---------------------------------------------------------------------------


def _score_eval_with_overall() -> ScoreEvaluation:
    """Score evaluation with synthetic 'overall' feature and 'sex' feature."""
    return _make_score_eval(
        {
            "overall": _make_feature(
                "overall",
                "Overall",
                {"Overall": _make_level("Overall", 0.82, (0.78, 0.86))},
            ),
            "sex": _make_feature(
                "sex",
                "Sex",
                {
                    "M": _make_level("M", 0.85, (0.80, 0.90)),
                    "F": _make_level("F", 0.78, (0.72, 0.84)),
                },
            ),
        }
    )


def _annotation_for(
    counts: "dict[str, float]",
    n_overall: "int | None" = None,
    include_sample_size: bool = True,
    include_class_balance: bool = True,
) -> list[str]:
    """Render one level carrying ``counts`` and return its annotation texts.

    ``n_overall`` adds an ``overall`` feature whose ``n`` is the percentage
    denominator; it is not drawn as a comparator.
    """
    leval = _make_level("L", 0.8, (0.7, 0.9))
    for name, value in counts.items():
        leval.metrics[name] = LevelMetric(name=name, label=name.upper(), score=value)
    features = {"grp": _make_feature("grp", "Group", {"L": leval})}
    if n_overall is not None:
        overall_leval = LevelEvaluation(name="Overall")
        overall_leval.metrics["n"] = LevelMetric(name="n", label="N", score=n_overall)
        features["overall"] = _make_feature(
            "overall", "Overall", {"Overall": overall_leval}
        )
    _, ax = _make_score_eval(features).plot_metric_intervals(
        "sensitivity",
        feature_names=["grp"],
        include_overall=False,
        include_sample_size=include_sample_size,
        include_class_balance=include_class_balance,
    )["grp"]
    return _annotation_texts(ax)


# ===========================================================================
# Annotation counts: read or derived from level metrics
# ===========================================================================


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        # No count metrics: every value is NA.
        ({}, "N: NA (NA)\nN Pos: NA (NA)"),
        ({"n": 50}, "N: 50 (NA)\nN Pos: NA (NA)"),
        ({"n": 20, "n_pos": 8, "n_neg": 12}, "N: 20 (NA)\nN Pos: 8 (40.0%)"),
        # n_pos = n_tp + n_fn.
        ({"n_tp": 3, "n_fn": 5}, "N: NA (NA)\nN Pos: 8 (NA)"),
        # n_neg = n_tn + n_fp = 9, seen through n and the positive share.
        ({"n_pos": 3, "n_tn": 7, "n_fp": 2}, "N: 12 (NA)\nN Pos: 3 (25.0%)"),
        # n is derived from the derived n_pos (8) and n_neg (9).
        (
            {"n_tp": 3, "n_fn": 5, "n_tn": 7, "n_fp": 2},
            "N: 17 (NA)\nN Pos: 8 (47.1%)",
        ),
        (
            {"n_tp": 2, "n_tn": 3, "n_fp": 4, "n_fn": 5},
            "N: 14 (NA)\nN Pos: 7 (50.0%)",
        ),
        # A NaN count metric is treated as missing.
        ({"n": float("nan")}, "N: NA (NA)\nN Pos: NA (NA)"),
        # An explicit n_pos metric overrides the n_tp + n_fn derivation.
        ({"n_pos": 10, "n_tp": 3, "n_fn": 5}, "N: NA (NA)\nN Pos: 10 (NA)"),
    ],
)
def test_annotation_counts(counts, expected):
    assert _annotation_for(counts) == [expected]


# ===========================================================================
# Annotation format: fragments, percentages and NA placeholders
# ===========================================================================

_COUNTS = {"n": 10, "n_pos": 4, "n_neg": 6}


@pytest.mark.parametrize(
    ("counts", "n_overall", "sample_size", "class_balance", "expected"),
    [
        (_COUNTS, 100, True, False, "N: 10 (10.0%)"),
        (_COUNTS, 100, False, True, "N Pos: 4 (40.0%)"),
        (_COUNTS, 100, True, True, "N: 10 (10.0%)\nN Pos: 4 (40.0%)"),
        ({}, 100, True, False, "N: NA (NA)"),
        (_COUNTS, None, True, False, "N: 10 (NA)"),
        # A zero overall denominator gives NA rather than a percentage.
        (_COUNTS, 0, True, False, "N: 10 (NA)"),
        ({"n": 10, "n_neg": 6}, 100, False, True, "N Pos: NA (NA)"),
        ({"n": 10, "n_pos": 4}, 100, False, True, "N Pos: 4 (NA)"),
        ({"n": 10, "n_pos": 0, "n_neg": 0}, 100, False, True, "N Pos: 0 (NA)"),
    ],
)
def test_annotation_format(counts, n_overall, sample_size, class_balance, expected):
    texts = _annotation_for(counts, n_overall, sample_size, class_balance)
    assert texts == [expected]


# ===========================================================================
# TestPlotMetricIntervalsOverall
# ===========================================================================


class TestPlotMetricIntervalsOverall:
    """Tests for overall feature exclusion and Optional[Overall] comparator level."""

    def test_overall_feature_not_in_plots_when_feature_names_none(self):
        results = _score_eval_with_overall()
        plots = results.plot_metric_intervals("sensitivity")
        assert "overall" not in plots
        assert "sex" in plots

    def test_overall_excluded_when_explicit_in_feature_names(self):
        results = _score_eval_with_overall()
        plots = results.plot_metric_intervals(
            "sensitivity", feature_names=["overall", "sex"]
        )
        assert "overall" not in plots
        assert "sex" in plots

    def test_feature_names_only_overall_raises(self):
        results = _score_eval_with_overall()
        with pytest.raises(ValueError, match="No plottable features"):
            results.plot_metric_intervals("sensitivity", feature_names=["overall"])

    def test_include_overall_true_prepends_overall_to_yticks(self):
        results = _score_eval_with_overall()
        fig, ax = results.plot_metric_intervals("sensitivity", include_overall=True)[
            "sex"
        ]
        labels = [t.get_text() for t in ax.get_yticklabels()]
        # Overall must be the first (top) level.
        assert labels[0] == "Overall"
        assert "M" in labels
        assert "F" in labels

    def test_include_overall_false_no_overall_in_yticks(self):
        results = _score_eval_with_overall()
        fig, ax = results.plot_metric_intervals("sensitivity", include_overall=False)[
            "sex"
        ]
        labels = [t.get_text() for t in ax.get_yticklabels()]
        assert "Overall" not in labels
        assert "M" in labels
        assert "F" in labels

    def test_include_overall_true_no_overall_feature_no_crash(self):
        """include_overall=True is a no-op when the 'overall' feature is absent."""
        results = _two_feature_score_eval()  # no 'overall' feature
        fig, ax = results.plot_metric_intervals("sensitivity", include_overall=True)[
            "sex"
        ]
        labels = [t.get_text() for t in ax.get_yticklabels()]
        assert "Overall" not in labels

    def test_include_overall_skipped_when_overall_has_no_ci(self):
        """Overall level is silently omitted when its CI is not plottable."""
        results = _make_score_eval(
            {
                "overall": _make_feature(
                    "overall",
                    "Overall",
                    {"Overall": _make_level("Overall", 0.82, None)},  # no CI
                ),
                "sex": _make_feature(
                    "sex",
                    "Sex",
                    {"M": _make_level("M", 0.85, (0.80, 0.90))},
                ),
            }
        )
        fig, ax = results.plot_metric_intervals("sensitivity", include_overall=True)[
            "sex"
        ]
        labels = [t.get_text() for t in ax.get_yticklabels()]
        assert "Overall" not in labels
        assert "M" in labels

    def test_overall_level_count_reflects_three_feature_levels(self):
        """When include_overall=True, the plot has N+1 y-ticks (Overall + feature levels)."""
        results = _score_eval_with_overall()
        fig, ax = results.plot_metric_intervals("sensitivity", include_overall=True)[
            "sex"
        ]
        labels = [t.get_text() for t in ax.get_yticklabels()]
        # 1 Overall + 2 feature levels (M, F)
        assert len(labels) == 3


# ===========================================================================
# TestPlotMetricIntervalsRotated
# ===========================================================================


class TestPlotMetricIntervalsRotated:
    """Tests for rotate_plots parameter."""

    def test_rotate_false_levels_on_yaxis(self):
        fig, ax = _two_feature_score_eval().plot_metric_intervals(
            "sensitivity", rotate_plots=False
        )["sex"]
        labels = [t.get_text() for t in ax.get_yticklabels()]
        assert "M" in labels
        assert "F" in labels

    def test_rotate_false_metric_on_xaxis(self):
        fig, ax = _two_feature_score_eval().plot_metric_intervals(
            "sensitivity", rotate_plots=False
        )["sex"]
        assert ax.get_xlabel() == "Sensitivity"

    def test_rotate_true_levels_on_xaxis(self):
        fig, ax = _two_feature_score_eval().plot_metric_intervals(
            "sensitivity", rotate_plots=True
        )["sex"]
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert "M" in labels
        assert "F" in labels

    def test_rotate_true_metric_on_yaxis(self):
        fig, ax = _two_feature_score_eval().plot_metric_intervals(
            "sensitivity", rotate_plots=True
        )["sex"]
        assert ax.get_ylabel() == "Sensitivity"

    def test_rotate_true_xlabel_is_not_metric_label(self):
        fig, ax = _two_feature_score_eval().plot_metric_intervals(
            "sensitivity", rotate_plots=True
        )["sex"]
        assert ax.get_xlabel() != "Sensitivity"

    def test_rotate_true_title_unchanged(self):
        fig, ax = _two_feature_score_eval().plot_metric_intervals(
            "sensitivity", rotate_plots=True
        )["sex"]
        assert "Sex" in ax.get_title()
        assert "Sensitivity" in ax.get_title()

    def test_rotate_true_returns_figure_axes_tuple(self):
        fig, ax = _two_feature_score_eval().plot_metric_intervals(
            "sensitivity", rotate_plots=True
        )["sex"]
        assert isinstance(fig, matplotlib.figure.Figure)
        assert isinstance(ax, matplotlib.axes.Axes)


# ===========================================================================
# TestPlotMetricIntervalsAnnotations
# ===========================================================================


class TestPlotMetricIntervalsAnnotations:
    """Tests for annotation text on interval plots."""

    def test_default_annotations_present(self):
        """Annotations appear by default (both toggles True), showing NA placeholders."""
        fig, ax = _two_feature_score_eval().plot_metric_intervals("sensitivity")["sex"]
        texts = _annotation_texts(ax)
        # sex has two levels (M, F) → two annotations
        assert len(texts) == 2

    def test_default_annotations_contain_na_when_no_count_metrics(self):
        fig, ax = _two_feature_score_eval().plot_metric_intervals("sensitivity")["sex"]
        texts = _annotation_texts(ax)
        for t in texts:
            assert "NA (NA)" in t

    def test_both_disabled_no_annotations(self):
        fig, ax = _two_feature_score_eval().plot_metric_intervals(
            "sensitivity",
            include_sample_size=False,
            include_class_balance=False,
        )["sex"]
        assert len(_annotation_texts(ax)) == 0

    def test_sample_size_only_single_line_per_annotation(self):
        fig, ax = _two_feature_score_eval().plot_metric_intervals(
            "sensitivity",
            include_sample_size=True,
            include_class_balance=False,
        )["sex"]
        for t in _annotation_texts(ax):
            assert "\n" not in t

    def test_class_balance_only_single_line_per_annotation(self):
        fig, ax = _two_feature_score_eval().plot_metric_intervals(
            "sensitivity",
            include_sample_size=False,
            include_class_balance=True,
        )["sex"]
        for t in _annotation_texts(ax):
            assert "\n" not in t

    def test_both_enabled_two_lines_per_annotation(self):
        fig, ax = _two_feature_score_eval().plot_metric_intervals(
            "sensitivity",
            include_sample_size=True,
            include_class_balance=True,
        )["sex"]
        for t in _annotation_texts(ax):
            assert "\n" in t

    def test_sample_size_annotation_formatted_correctly_with_count_metrics(self):
        """n=10, n_overall=20 → 'N: 10 (50.0%)' appears as an annotation."""
        overall_leval = _make_level_with_counts(
            "Overall", 0.82, (0.78, 0.86), n=20, n_pos=8, n_neg=12
        )
        m_leval = _make_level_with_counts(
            "M", 0.85, (0.80, 0.90), n=10, n_pos=4, n_neg=6
        )
        f_leval = _make_level_with_counts(
            "F", 0.78, (0.72, 0.84), n=10, n_pos=4, n_neg=6
        )
        results = _make_score_eval(
            {
                "overall": _make_feature(
                    "overall", "Overall", {"Overall": overall_leval}
                ),
                "sex": _make_feature("sex", "Sex", {"M": m_leval, "F": f_leval}),
            }
        )
        fig, ax = results.plot_metric_intervals(
            "sensitivity",
            include_overall=False,
            include_sample_size=True,
            include_class_balance=False,
        )["sex"]
        texts = _annotation_texts(ax)
        # Each level: n=10, n_overall=20 → 50.0%
        assert "N: 10 (50.0%)" in texts

    def test_class_balance_annotation_formatted_correctly_with_count_metrics(self):
        """n_pos=4, n_neg=6 → 'N Pos: 4 (40.0%)'; n_pos=2, n_neg=8 → 'N Pos: 2 (20.0%)'."""
        m_leval = _make_level_with_counts(
            "M", 0.85, (0.80, 0.90), n=10, n_pos=4, n_neg=6
        )
        f_leval = _make_level_with_counts(
            "F", 0.78, (0.72, 0.84), n=10, n_pos=2, n_neg=8
        )
        results = _make_score_eval(
            {"sex": _make_feature("sex", "Sex", {"M": m_leval, "F": f_leval})}
        )
        fig, ax = results.plot_metric_intervals(
            "sensitivity",
            include_sample_size=False,
            include_class_balance=True,
        )["sex"]
        texts = _annotation_texts(ax)
        assert any("N Pos: 4 (40.0%)" in t for t in texts)
        assert any("N Pos: 2 (20.0%)" in t for t in texts)

    def test_annotation_sample_size_na_when_n_overall_zero(self):
        """n_overall=0 is a zero denominator; percentage must show NA."""
        overall_leval = _make_level_with_counts(
            "Overall", 0.82, (0.78, 0.86), n=0, n_pos=0, n_neg=0
        )
        m_leval = _make_level_with_counts(
            "M", 0.85, (0.80, 0.90), n=10, n_pos=4, n_neg=6
        )
        results = _make_score_eval(
            {
                "overall": _make_feature(
                    "overall", "Overall", {"Overall": overall_leval}
                ),
                "sex": _make_feature("sex", "Sex", {"M": m_leval}),
            }
        )
        fig, ax = results.plot_metric_intervals(
            "sensitivity",
            include_overall=False,
            include_sample_size=True,
            include_class_balance=False,
        )["sex"]
        texts = _annotation_texts(ax)
        # n=10 is available, but n_overall=0 → NA for %
        assert any("N: 10 (NA)" in t for t in texts)

    def test_annotation_class_balance_na_when_zero_denom(self):
        """n_pos=0, n_neg=0 → denominator zero → 'N Pos: 0 (NA)'."""
        m_leval = _make_level_with_counts(
            "M", 0.85, (0.80, 0.90), n=10, n_pos=0, n_neg=0
        )
        results = _make_score_eval({"sex": _make_feature("sex", "Sex", {"M": m_leval})})
        fig, ax = results.plot_metric_intervals(
            "sensitivity",
            include_sample_size=False,
            include_class_balance=True,
        )["sex"]
        texts = _annotation_texts(ax)
        assert any("N Pos: 0 (NA)" in t for t in texts)

    def test_annotations_also_appear_in_rotated_mode(self):
        """Annotations are rendered regardless of orientation."""
        fig, ax = _two_feature_score_eval().plot_metric_intervals(
            "sensitivity",
            rotate_plots=True,
            include_sample_size=True,
            include_class_balance=False,
        )["sex"]
        # sex has two levels (M, F)
        assert len(_annotation_texts(ax)) == 2


# ===========================================================================
# Figure size per number of drawn levels
# ===========================================================================


@pytest.mark.parametrize(
    ("n_levels", "height"),
    [
        # Below the minimum, the height is floored at 2.5 inches.
        (1, 2.5),
        (3, 2.5),
        # Above it, each level gets 0.55 inches.
        (10, 5.5),
        (20, 11.0),
    ],
)
def test_figure_size_follows_level_count(n_levels, height):
    levels = {
        f"L{i}": _make_level(f"L{i}", 0.80, (0.75, 0.85)) for i in range(n_levels)
    }
    results = _make_score_eval({"grp": _make_feature("grp", "Group", levels)})
    fig, _ = results.plot_metric_intervals("sensitivity")["grp"]
    width, actual = fig.get_size_inches()
    # Width is constant; height scales linearly above the minimum.
    assert width == 8.0
    assert actual == pytest.approx(height)


# ===========================================================================
# TestIntervalPlotFigureScaling
# ===========================================================================


class TestIntervalPlotFigureScaling:
    """Tests that plot_metric_intervals produces correctly scaled figures."""

    def test_figure_size_scales_with_level_count(self):
        """More levels → taller figure."""
        results_small = _make_score_eval(
            {
                "sex": _make_feature(
                    "sex",
                    "Sex",
                    {
                        "M": _make_level("M", 0.85, (0.80, 0.90)),
                        "F": _make_level("F", 0.78, (0.72, 0.84)),
                    },
                )
            }
        )
        results_large = _make_score_eval(
            {
                "race": _make_feature(
                    "race",
                    "Race",
                    {
                        name: _make_level(name, 0.80, (0.75, 0.85))
                        for name in ["A", "B", "C", "D", "E", "F", "G", "H"]
                    },
                )
            }
        )
        fig_small, _ = results_small.plot_metric_intervals("sensitivity")["sex"]
        fig_large, _ = results_large.plot_metric_intervals("sensitivity")["race"]
        h_small = fig_small.get_size_inches()[1]
        h_large = fig_large.get_size_inches()[1]
        assert h_large > h_small

    def test_figure_width_constant_across_features(self):
        results = _two_feature_score_eval()
        plots = results.plot_metric_intervals("sensitivity")
        w_sex = plots["sex"][0].get_size_inches()[0]
        w_age = plots["age"][0].get_size_inches()[0]
        assert w_sex == w_age == 8.0

    def test_overall_comparator_increases_figure_height(self):
        """Including Overall adds one effective level to sizing."""
        # Need enough levels that both with/without are above the minimum
        # height floor so the +1 level from Overall is observable.
        level_names = ["A", "B", "C", "D", "E", "F"]
        levels = {name: _make_level(name, 0.80, (0.75, 0.85)) for name in level_names}
        overall_leval = _make_level("Overall", 0.82, (0.78, 0.86))
        results = _make_score_eval(
            {
                "overall": _make_feature(
                    "overall", "Overall", {"Overall": overall_leval}
                ),
                "grp": _make_feature("grp", "Group", levels),
            }
        )
        fig_with, _ = results.plot_metric_intervals(
            "sensitivity", include_overall=True
        )["grp"]
        fig_without, _ = results.plot_metric_intervals(
            "sensitivity", include_overall=False
        )["grp"]
        h_with = fig_with.get_size_inches()[1]
        h_without = fig_without.get_size_inches()[1]
        assert h_with > h_without


# ===========================================================================
# TestIntervalPlotAnnotationPlacement
# ===========================================================================


class TestIntervalPlotAnnotationPlacement:
    """Tests that horizontal-mode annotations are left-aligned at consistent x."""

    def _annotated_plot(self):
        """Return (fig, ax) for a horizontal plot with sample-size annotations."""
        overall_leval = _make_level_with_counts(
            "Overall", 0.82, (0.78, 0.86), n=20, n_pos=8, n_neg=12
        )
        m_leval = _make_level_with_counts(
            "M", 0.85, (0.80, 0.90), n=10, n_pos=4, n_neg=6
        )
        f_leval = _make_level_with_counts(
            "F", 0.78, (0.72, 0.84), n=10, n_pos=4, n_neg=6
        )
        results = _make_score_eval(
            {
                "overall": _make_feature(
                    "overall", "Overall", {"Overall": overall_leval}
                ),
                "sex": _make_feature("sex", "Sex", {"M": m_leval, "F": f_leval}),
            }
        )
        fig, ax = results.plot_metric_intervals(
            "sensitivity",
            include_overall=True,
            include_sample_size=True,
            include_class_balance=True,
        )["sex"]
        return fig, ax

    def _get_annotation_objects(self, ax):
        """Return all Annotation objects from the axes."""
        return [c for c in ax.get_children() if isinstance(c, Annotation)]

    def test_all_annotations_share_same_x_position(self):
        """In horizontal mode, all annotation x-coordinates must be identical."""
        fig, ax = self._annotated_plot()
        annotations = self._get_annotation_objects(ax)
        assert len(annotations) >= 2, "Need at least two annotations to compare"
        # All annotations use axes coordinates for x via blended transform,
        # so their xy[0] should all be the same constant.
        x_positions = [ann.xy[0] for ann in annotations]
        assert all(x == x_positions[0] for x in x_positions)

    def test_annotations_are_right_aligned(self):
        """Annotations must use ha='right' to align against the shared left edge."""
        fig, ax = self._annotated_plot()
        annotations = self._get_annotation_objects(ax)
        for ann in annotations:
            assert ann.get_ha() == "right"

    def test_annotation_x_is_left_of_axes_origin(self):
        """The fixed x anchor must be \u2264 0 in axes coordinates (left of plot area)."""
        fig, ax = self._annotated_plot()
        annotations = self._get_annotation_objects(ax)
        for ann in annotations:
            # xy[0] is in axes-x coordinates; \u2264 0 means left of the y-axis
            assert ann.xy[0] <= 0

    def test_annotation_y_matches_level_data_position(self):
        """Each annotation y should correspond to a level's integer y-position."""
        fig, ax = self._annotated_plot()
        annotations = self._get_annotation_objects(ax)
        y_positions = sorted(ann.xy[1] for ann in annotations)
        # With Overall + M + F → 3 levels at y=0,1,2
        expected = [0.0, 1.0, 2.0]
        assert y_positions == expected

    def test_rotated_mode_annotations_not_axes_transform(self):
        """Rotated mode should use offset points, not the blended axes transform."""
        overall_leval = _make_level_with_counts(
            "Overall", 0.82, (0.78, 0.86), n=20, n_pos=8, n_neg=12
        )
        m_leval = _make_level_with_counts(
            "M", 0.85, (0.80, 0.90), n=10, n_pos=4, n_neg=6
        )
        results = _make_score_eval(
            {
                "overall": _make_feature(
                    "overall", "Overall", {"Overall": overall_leval}
                ),
                "sex": _make_feature("sex", "Sex", {"M": m_leval}),
            }
        )
        fig, ax = results.plot_metric_intervals(
            "sensitivity",
            rotate_plots=True,
            include_overall=True,
            include_sample_size=True,
            include_class_balance=False,
        )["sex"]
        annotations = [c for c in ax.get_children() if isinstance(c, Annotation)]
        # Rotated mode uses offset-points text positioning, so
        # annotations should have textcoords='offset points'.
        for ann in annotations:
            assert ann.anncoords == "offset points"


@pytest.mark.parametrize("rotate", [False, True])
def test_interval_can_exclude_point_estimate(rotate):
    level = _make_level("A", 0.9, (0.5, 0.8))
    result = ScoreEvaluation(
        "score", "Score", {"group": _make_feature("group", "Group", {"A": level})}
    )
    _, ax = result.plot_metric_intervals("sensitivity", rotate_plots=rotate)["group"]
    points = ax.lines[0].get_ydata() if rotate else ax.lines[0].get_xdata()
    assert points.tolist() == [0.9]
    segment = ax.collections[0].get_segments()[0]
    assert segment[:, 1 if rotate else 0].tolist() == [0.5, 0.8]
