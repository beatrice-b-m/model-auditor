"""Tests for feature-level ordering in DataFrame exports.

Coverage:
- Categorical feature columns produce rows in declared category order.
- Unobserved categories appear as placeholder rows with NaN metric scores.
- Non-categorical features list only observed levels, sorted after string
  conversion (not in row order).
- Both to_dataframe() and style_dataframe() honour the category order.
- ScoreEvaluation-level exports inherit the same feature-level order.
- Bootstrap CI computation is unaffected (observed groups only; placeholders
  keep None intervals).
"""

import math

import pandas as pd
import pytest

from model_auditor import Auditor
from model_auditor.metrics import Sensitivity, Specificity, nData
from tests.helpers import auditor

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

CATEGORIES = [
    "C",
    "B",
    "A",
    "D",
]  # custom non-alphabetical order; 'D' unobserved by default


def _make_df(include_d: bool = False) -> pd.DataFrame:
    """Return a synthetic binary-classification DataFrame.

    Groups A, B, C are always present.  Group D is included only when
    include_d=True.  The 'group' column is categorical with declared order
    ['C', 'B', 'A', 'D'].
    """
    rows = []
    for grp, n_pos, n_neg in [("A", 3, 2), ("B", 2, 3), ("C", 4, 1)]:
        rows += [{"group": grp, "score": 0.8, "label": 1}] * n_pos
        rows += [{"group": grp, "score": 0.2, "label": 0}] * n_neg
    if include_d:
        rows += [{"group": "D", "score": 0.8, "label": 1}] * 2
        rows += [{"group": "D", "score": 0.2, "label": 0}] * 2

    df = pd.DataFrame(rows)
    df["group"] = pd.Categorical(df["group"], categories=CATEGORIES, ordered=True)
    return df


def _make_auditor(df: pd.DataFrame, metrics=None) -> Auditor:
    return auditor(
        df,
        outcome="label",
        scores="score",
        features=["group"],
        metrics=metrics or [Sensitivity(), nData()],
    )


def _evaluate(include_d: bool = False, n_bootstraps=None, metrics=None):
    df = _make_df(include_d=include_d)
    return _make_auditor(df, metrics=metrics).evaluate_metrics(
        score_name="score", n_bootstraps=n_bootstraps
    )


# ---------------------------------------------------------------------------
# Shared evaluations (computed once per module, read-only)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def results():
    """Categorical feature with unobserved 'D'; no resampling."""
    return _evaluate()


@pytest.fixture(scope="module")
def boot_results():
    """Categorical feature with unobserved 'D'; bootstrap intervals."""
    return _evaluate(n_bootstraps=50)


@pytest.fixture(scope="module")
def all_observed_results():
    """Categorical feature where every declared category has rows."""
    return _evaluate(include_d=True)


@pytest.fixture(scope="module")
def string_results():
    """Plain string feature whose rows appear in the order C, B, A."""
    df = _make_df().iloc[::-1].reset_index(drop=True)
    # Strip categorical dtype → plain object/string column
    df["group"] = df["group"].astype(str)
    return _make_auditor(df).evaluate_metrics(score_name="score", n_bootstraps=None)


def _feature_levels(results):
    return list(results.features["group"].levels.keys())


def _feature_frame_index(results):
    return list(results.features["group"].to_dataframe().index)


def _score_frame_group_index(results):
    # MultiIndex: level 0 = feature label, level 1 = level name
    return list(results.to_dataframe().loc["group"].index)


def _feature_styler_index(results):
    return list(results.features["group"].style_dataframe().data.index)


def _score_styler_group_index(results):
    return list(results.style_dataframe().data.loc["group"].index)


# ---------------------------------------------------------------------------
# TestCategoricalLevelOrder — ordering and placeholders (primary feature)
# ---------------------------------------------------------------------------


class TestCategoricalLevelOrder:
    """Categorical feature columns follow declared category order in all exports."""

    @pytest.mark.parametrize(
        "rows",
        [
            # FeatureEvaluation.levels preserves declared categorical order.
            _feature_levels,
            # FeatureEvaluation.to_dataframe() index follows declared order.
            _feature_frame_index,
            # ScoreEvaluation.to_dataframe() group rows follow declared order.
            _score_frame_group_index,
            # FeatureEvaluation.style_dataframe() Styler.data index follows it.
            _feature_styler_index,
            # ScoreEvaluation.style_dataframe() group rows follow it.
            _score_styler_group_index,
        ],
    )
    def test_rows_follow_declared_categories(self, results, rows):
        keys = rows(results)
        assert keys == CATEGORIES, f"Expected {CATEGORIES}, got {keys}"


# ---------------------------------------------------------------------------
# TestUnobservedCategoryPlaceholders
# ---------------------------------------------------------------------------


class TestUnobservedCategoryPlaceholders:
    """Categories declared but absent in data appear as NaN rows."""

    def test_unobserved_category_rows_exist(self, results):
        """Row for 'D' (unobserved) is present in both DataFrame exports."""
        df = results.features["group"].to_dataframe()
        assert "D" in df.index, "Missing row for unobserved category 'D'"
        assert "D" in results.to_dataframe().loc["group"].index

    def test_unobserved_category_raw_metrics_are_nan(self, results):
        """LevelEvaluation for unobserved 'D' has NaN scores for every metric."""
        level_d = results.features["group"].levels["D"]
        assert len(level_d.metrics) > 0, (
            "Placeholder level 'D' must have metric entries (not an empty dict)"
        )
        for name, lm in level_d.metrics.items():
            assert math.isnan(lm.score), (
                f"Metric '{name}' for unobserved 'D' must be NaN, got {lm.score}"
            )

    @pytest.mark.parametrize("fixture", ["results", "boot_results"])
    def test_unobserved_category_no_confidence_interval(self, request, fixture):
        """Placeholder 'D' carries no CI, with or without bootstraps."""
        level_d = request.getfixturevalue(fixture).features["group"].levels["D"]
        for name, lm in level_d.metrics.items():
            assert lm.interval is None, (
                f"Metric '{name}' for unobserved 'D' should have no CI, got {lm.interval}"
            )

    def test_placeholder_metric_set_matches_observed_levels(self, results):
        """Placeholder 'D' has the same set of metric names as an observed level."""
        feature = results.features["group"]
        observed_metric_names = set(feature.levels["A"].metrics.keys())
        placeholder_metric_names = set(feature.levels["D"].metrics.keys())
        assert placeholder_metric_names == observed_metric_names, (
            f"Placeholder metric names {placeholder_metric_names} != observed {observed_metric_names}"
        )


# ---------------------------------------------------------------------------
# Known metric values for observed levels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fixture", "expected_n"),
    [
        ("results", {"A": 5, "B": 5, "C": 5}),
        # When D is observed, every level has exact expected metric values.
        ("all_observed_results", {"A": 5, "B": 5, "C": 5, "D": 4}),
        # Non-categorical feature keeps the same deterministic metric values.
        ("string_results", {"A": 5, "B": 5, "C": 5}),
    ],
)
def test_observed_levels_have_expected_metric_values(request, fixture, expected_n):
    feature = request.getfixturevalue(fixture).features["group"]
    for cat, n in expected_n.items():
        level = feature.levels[cat]
        assert level.metrics["sensitivity"].score == pytest.approx(1.0)
        assert level.metrics["n"].score == n


# ---------------------------------------------------------------------------
# TestAllCategoriesObserved
# ---------------------------------------------------------------------------


class TestAllCategoriesObserved:
    """When every declared category has rows, ordering still follows declaration."""

    def test_all_observed_level_order(self, all_observed_results):
        assert _feature_levels(all_observed_results) == CATEGORIES


# ---------------------------------------------------------------------------
# TestBootstrapCIWithCategorical
# ---------------------------------------------------------------------------


class TestBootstrapCIWithCategorical:
    """CI computation runs only on observed groups; placeholders stay CI-free."""

    @pytest.mark.parametrize("cat", ["A", "B", "C"])
    def test_observed_level_intervals(self, boot_results, cat):
        """Sensitivity (ci_eligible) gets a CI; nData (ci_eligible=False) never does."""
        metrics = boot_results.features["group"].levels[cat].metrics
        sensitivity_metric = metrics.get("sensitivity")
        assert sensitivity_metric is not None
        assert sensitivity_metric.interval is not None, (
            f"Observed '{cat}' should have a CI for Sensitivity"
        )
        n_metric = metrics.get("n")
        assert n_metric is not None
        assert n_metric.interval is None, (
            f"nData should never carry a CI, got {n_metric.interval}"
        )


# ---------------------------------------------------------------------------
# TestNonCategoricalLevels
# ---------------------------------------------------------------------------


class TestNonCategoricalLevels:
    """Non-categorical features list observed levels only, sorted as strings."""

    def test_non_categorical_observed_levels_only_and_sorted(self, string_results):
        assert "group" in string_results.features
        levels = string_results.features["group"].levels
        # No phantom row for 'D' when the feature is not categorical.
        assert "D" not in levels, (
            "Non-categorical feature must not generate phantom 'D' row"
        )
        assert set(levels.keys()) == {"A", "B", "C"}
        # Rows appear as C, B, A; levels are sorted, not in first-appearance order.
        assert list(levels.keys()) == ["A", "B", "C"]


# ---------------------------------------------------------------------------
# TestMultipleMetrics
# ---------------------------------------------------------------------------


class TestMultipleMetrics:
    """Ordering and placeholders work across a richer metric set."""

    def test_multiple_metrics_preserve_category_order(self):
        """All metrics populate in category order; placeholders cover every metric."""
        results = _evaluate(metrics=[Sensitivity(), Specificity(), nData()])
        assert _feature_levels(results) == CATEGORIES

        # Placeholder 'D' has one entry per declared metric
        metric_names = {"sensitivity", "specificity", "n"}
        placeholder_names = set(results.features["group"].levels["D"].metrics.keys())
        assert placeholder_names == metric_names
