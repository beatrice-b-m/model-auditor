"""Golden tests that pin the exact table exports of evaluation results.

These tests freeze what users see from ``to_dataframe()`` and
``style_dataframe()`` on level, feature, score and error results (and the
numeric ``ErrorEvaluation.to_wide_dataframe()``): column
names and order, row order, index levels and names, formatted cell text and,
for the numeric error table, dtypes. They compare whole tables, so any
refactor of the table-building code must reproduce the output exactly.

Expected tables are written inline. Styled tables are compared through
``Styler.to_string`` with sparsification off, which is the rendered cell text
(including hidden columns and formatters) rather than the Styler's internals.
"""

import math

import numpy as np
import pandas as pd
import pytest

from model_auditor import Auditor, InferenceConfig
from model_auditor.metrics import AUROC, FPR, Sensitivity, nData
from model_auditor.schemas import (
    ErrorEvaluation,
    FeatureEvaluation,
    HypothesisTestResult,
    LevelEvaluation,
    LevelMetric,
    ScoreEvaluation,
)

nan = math.nan

# ---------------------------------------------------------------------------
# Deterministic input
# ---------------------------------------------------------------------------

# Threshold 0.5. Per copy of the block: A has 3 TP, 1 FP, 1 TN, 1 FN; B has
# 1 TP, 1 FN, 3 TN; C has 2 TP, 2 FP, 2 TN, 1 FN. The block is repeated three
# times so seeded bootstrap intervals are not degenerate.
_ROWS = [
    ("A", "x", 0.90, 1),
    ("A", "y", 0.80, 1),
    ("A", "x", 0.60, 1),
    ("A", "y", 0.70, 0),
    ("A", "x", 0.30, 0),
    ("A", "y", 0.20, 1),
    ("B", "x", 0.55, 1),
    ("B", "y", 0.45, 1),
    ("B", "x", 0.40, 0),
    ("B", "y", 0.35, 0),
    ("B", "x", 0.10, 0),
    ("C", "y", 0.95, 1),
    ("C", "x", 0.85, 0),
    ("C", "y", 0.65, 0),
    ("C", "x", 0.75, 1),
    ("C", "y", 0.25, 0),
    ("C", "x", 0.15, 1),
    ("C", "y", 0.05, 0),
]

# Declared, non-alphabetical order; "D" is never observed.
_GROUP_ORDER = ["C", "A", "B", "D"]


def _make_auditor() -> Auditor:
    df = pd.DataFrame(_ROWS * 3, columns=["group", "site", "score", "label"])
    df["group"] = pd.Categorical(df["group"], categories=_GROUP_ORDER, ordered=True)
    auditor = Auditor()
    auditor.add_data(df)
    auditor.add_feature(name="group", label="Group")
    auditor.add_feature(name="site")
    auditor.add_score(name="score", label="Risk", threshold=0.5)
    auditor.add_outcome(name="label")
    auditor.set_metrics([Sensitivity(), FPR(), AUROC(), nData()])
    return auditor


@pytest.fixture(scope="module")
def scores_no_intervals() -> ScoreEvaluation:
    return _make_auditor().evaluate_metrics("score", n_bootstraps=None)


@pytest.fixture(scope="module")
def scores_bootstrap() -> ScoreEvaluation:
    return _make_auditor().evaluate_metrics(
        "score",
        n_bootstraps=200,
        inference=InferenceConfig(method="bootstrap", random_state=0),
    )


@pytest.fixture(scope="module")
def errors_no_intervals():
    return _make_auditor().evaluate_errors("score", n_bootstraps=None)


@pytest.fixture(scope="module")
def errors_with_intervals():
    # method="auto" uses analytic odds-ratio intervals; the seed fixes anything
    # that would otherwise resample.
    return _make_auditor().evaluate_errors(
        "score", n_bootstraps=200, inference=InferenceConfig(random_state=0)
    )


def _rendered(styler) -> str:
    """Rendered cell text, one line per row, without sparsified labels.

    Surrounding whitespace is stripped from each line so the expected tables can
    be written inline without invisible characters.
    """
    text = styler.to_string(delimiter=" | ", sparse_index=False, sparse_columns=False)
    return "".join(line.strip() + "\n" for line in text.splitlines())


_SCORE_INDEX = pd.MultiIndex.from_tuples(
    [
        ("Overall", "Overall"),
        ("Group", "C"),
        ("Group", "A"),
        ("Group", "B"),
        ("Group", "D"),
        ("site", "x"),
        ("site", "y"),
    ]
)

# ---------------------------------------------------------------------------
# ScoreEvaluation
# ---------------------------------------------------------------------------


class TestScoreEvaluationGolden:
    def test_to_dataframe_without_intervals(self, scores_no_intervals):
        expected = pd.DataFrame(
            [
                ["0.667", "0.333", "0.691", "54"],
                ["0.667", "0.500", "0.667", "21"],
                ["0.750", "0.500", "0.625", "18"],
                ["0.500", "0.000", "1.000", "15"],
                ["nan", "nan", "nan", "nan"],
                ["0.800", "0.250", "0.700", "27"],
                ["0.500", "0.400", "0.700", "27"],
            ],
            index=_SCORE_INDEX,
            columns=["sensitivity", "fpr", "auroc", "n"],
        )
        pd.testing.assert_frame_equal(scores_no_intervals.to_dataframe(), expected)

    def test_to_dataframe_labels_and_decimals(self, scores_no_intervals):
        expected = pd.DataFrame(
            [
                ["0.67", "0.33", "0.69", "54"],
                ["0.67", "0.50", "0.67", "21"],
                ["0.75", "0.50", "0.62", "18"],
                ["0.50", "0.00", "1.00", "15"],
                ["nan", "nan", "nan", "nan"],
                ["0.80", "0.25", "0.70", "27"],
                ["0.50", "0.40", "0.70", "27"],
            ],
            index=_SCORE_INDEX,
            columns=["Sensitivity", "FPR", "AUROC", "N"],
        )
        actual = scores_no_intervals.to_dataframe(n_decimals=2, metric_labels=True)
        pd.testing.assert_frame_equal(actual, expected)

    def test_to_dataframe_with_bootstrap_intervals(self, scores_bootstrap):
        expected = pd.DataFrame(
            [
                ["0.667 (0.499, 0.840)", "0.333 (0.156, 0.482)", "0.691 (0.552, 0.818)", "54"],
                ["0.667 (0.286, 0.919)", "0.500 (0.231, 0.727)", "0.667 (0.379, 0.898)", "21"],
                ["0.750 (0.454, 1.000)", "0.500 (0.142, 0.861)", "0.625 (0.357, 0.883)", "18"],
                ["0.500 (0.000, 0.858)", "0.000", "1.000 (1.000, 1.000)", "15"],
                ["nan", "nan", "nan", "nan"],
                ["0.800 (0.583, 1.000)", "0.250 (0.000, 0.571)", "0.700 (0.494, 0.892)", "27"],
                ["0.500 (0.222, 0.801)", "0.400 (0.143, 0.693)", "0.700 (0.464, 0.894)", "27"],
            ],
            index=_SCORE_INDEX,
            columns=["sensitivity", "fpr", "auroc", "n"],
        )  # fmt: skip
        pd.testing.assert_frame_equal(scores_bootstrap.to_dataframe(), expected)

    def test_style_dataframe_cell_text(self, scores_bootstrap):
        expected = """\
|  | sensitivity | fpr | auroc | n
Overall | Overall | 0.667 (0.499, 0.840) | 0.333 (0.156, 0.482) | 0.691 (0.552, 0.818) | 54
Group | C | 0.667 (0.286, 0.919) | 0.500 (0.231, 0.727) | 0.667 (0.379, 0.898) | 21
Group | A | 0.750 (0.454, 1.000) | 0.500 (0.142, 0.861) | 0.625 (0.357, 0.883) | 18
Group | B | 0.500 (0.000, 0.858) | 0.000 | 1.000 (1.000, 1.000) | 15
Group | D | nan | nan | nan | nan
site | x | 0.800 (0.583, 1.000) | 0.250 (0.000, 0.571) | 0.700 (0.494, 0.892) | 27
site | y | 0.500 (0.222, 0.801) | 0.400 (0.143, 0.693) | 0.700 (0.464, 0.894) | 27
"""
        assert _rendered(scores_bootstrap.style_dataframe()) == expected
        # Ranking changes colors only, never the cell text.
        assert _rendered(scores_bootstrap.style_dataframe(rank=True)) == expected

    def test_style_dataframe_labels_and_decimals(self, scores_no_intervals):
        expected = """\
|  | Sensitivity | FPR | AUROC | N
Overall | Overall | 0.67 | 0.33 | 0.69 | 54
Group | C | 0.67 | 0.50 | 0.67 | 21
Group | A | 0.75 | 0.50 | 0.62 | 18
Group | B | 0.50 | 0.00 | 1.00 | 15
Group | D | nan | nan | nan | nan
site | x | 0.80 | 0.25 | 0.70 | 27
site | y | 0.50 | 0.40 | 0.70 | 27
"""
        styler = scores_no_intervals.style_dataframe(n_decimals=2, metric_labels=True)
        assert _rendered(styler) == expected

    def test_empty_score(self):
        empty = ScoreEvaluation(name="score", label="Risk")
        pd.testing.assert_frame_equal(empty.to_dataframe(), pd.DataFrame())


# ---------------------------------------------------------------------------
# FeatureEvaluation
# ---------------------------------------------------------------------------


_GROUP_BOOTSTRAP_ROWS = [
    ["0.667 (0.286, 0.919)", "0.500 (0.231, 0.727)", "0.667 (0.379, 0.898)", "21"],
    ["0.750 (0.454, 1.000)", "0.500 (0.142, 0.861)", "0.625 (0.357, 0.883)", "18"],
    ["0.500 (0.000, 0.858)", "0.000", "1.000 (1.000, 1.000)", "15"],
    ["nan", "nan", "nan", "nan"],
]


class TestFeatureEvaluationGolden:
    def test_to_dataframe_categorical_order(self, scores_bootstrap):
        expected = pd.DataFrame(
            _GROUP_BOOTSTRAP_ROWS,
            index=["C", "A", "B", "D"],
            columns=["sensitivity", "fpr", "auroc", "n"],
        )
        actual = scores_bootstrap.features["group"].to_dataframe()
        pd.testing.assert_frame_equal(actual, expected)

    def test_to_dataframe_add_index(self, scores_bootstrap):
        expected = pd.DataFrame(
            _GROUP_BOOTSTRAP_ROWS,
            index=pd.MultiIndex.from_tuples(
                [("Group", "C"), ("Group", "A"), ("Group", "B"), ("Group", "D")]
            ),
            columns=["sensitivity", "fpr", "auroc", "n"],
        )
        actual = scores_bootstrap.features["group"].to_dataframe(add_index=True)
        pd.testing.assert_frame_equal(actual, expected)

    def test_to_dataframe_non_categorical_without_intervals(self, scores_no_intervals):
        expected = pd.DataFrame(
            [["0.80", "0.25", "0.70", "27"], ["0.50", "0.40", "0.70", "27"]],
            index=["x", "y"],
            columns=["Sensitivity", "FPR", "AUROC", "N"],
        )
        actual = scores_no_intervals.features["site"].to_dataframe(
            n_decimals=2, metric_labels=True
        )
        pd.testing.assert_frame_equal(actual, expected)

    def test_style_dataframe_cell_text(self, scores_bootstrap):
        expected = """\
| sensitivity | fpr | auroc | n
C | 0.667 (0.286, 0.919) | 0.500 (0.231, 0.727) | 0.667 (0.379, 0.898) | 21
A | 0.750 (0.454, 1.000) | 0.500 (0.142, 0.861) | 0.625 (0.357, 0.883) | 18
B | 0.500 (0.000, 0.858) | 0.000 | 1.000 (1.000, 1.000) | 15
D | nan | nan | nan | nan
"""
        feature = scores_bootstrap.features["group"]
        assert _rendered(feature.style_dataframe()) == expected
        assert _rendered(feature.style_dataframe(rank=True)) == expected

    def test_empty_feature(self):
        empty = FeatureEvaluation(name="group", label="Group")
        pd.testing.assert_frame_equal(empty.to_dataframe(), pd.DataFrame())
        pd.testing.assert_frame_equal(
            empty.to_dataframe(add_index=True), pd.DataFrame()
        )
        score = ScoreEvaluation(name="score", label="Risk")
        score.features["group"] = empty
        pd.testing.assert_frame_equal(score.to_dataframe(), pd.DataFrame())


# ---------------------------------------------------------------------------
# LevelEvaluation
# ---------------------------------------------------------------------------


def _hand_built_level() -> LevelEvaluation:
    """A level covering integer counts, intervals and hypothesis-test columns."""
    level = LevelEvaluation(name="North")
    level.metrics["n"] = LevelMetric(name="n", label="N", score=1234567)
    level.metrics["n_pos"] = LevelMetric(
        name="n_pos", label="Pos.", score=np.int64(4321)
    )
    level.metrics["auroc_diff"] = LevelMetric(
        name="auroc_diff",
        label="AUROC difference",
        score=0.01234,
        interval=(-0.0456, 0.0789),
        direction="higher",
        hypothesis=HypothesisTestResult(
            test="noninferiority",
            alpha=0.05,
            direction="higher",
            null_boundary=-0.05,
            one_sided_bound=-0.03,
            p_value=0.0123,
            decision="reject_null",
            decision_status="ok",
        ),
    )
    level.metrics["ppv"] = LevelMetric(
        name="ppv",
        label="PPV",
        score=nan,
        hypothesis=HypothesisTestResult(
            test="equivalence", alpha=0.05, direction="higher"
        ),
    )
    return level


class TestLevelEvaluationGolden:
    def test_to_dataframe_from_evaluation(self, scores_bootstrap):
        expected = pd.DataFrame(
            [["0.750 (0.454, 1.000)", "0.500 (0.142, 0.861)", "0.625 (0.357, 0.883)", "18"]],
            index=["A"],
            columns=["sensitivity", "fpr", "auroc", "n"],
        )  # fmt: skip
        actual = scores_bootstrap.features["group"].levels["A"].to_dataframe()
        pd.testing.assert_frame_equal(actual, expected)

    def test_to_dataframe_counts_and_test_columns(self):
        expected = pd.DataFrame(
            [
                [
                    "1,234,567",
                    "4,321",
                    "0.012 (-0.046, 0.079)",
                    "reject_null (p=0.012)",
                    "nan",
                    "undefined (not_requested)",
                ]
            ],
            index=["North"],
            columns=[
                "n",
                "n_pos",
                "auroc_diff",
                "auroc_diff test",
                "ppv",
                "ppv test",
            ],
        )
        pd.testing.assert_frame_equal(_hand_built_level().to_dataframe(), expected)

    def test_to_dataframe_labels_and_decimals(self):
        expected = pd.DataFrame(
            [
                [
                    "1,234,567",
                    "4,321",
                    "0.0123 (-0.0456, 0.0789)",
                    "reject_null (p=0.0123)",
                    "nan",
                    "undefined (not_requested)",
                ]
            ],
            index=["North"],
            columns=[
                "N",
                "Pos.",
                "AUROC difference",
                "AUROC difference test",
                "PPV",
                "PPV test",
            ],
        )
        actual = _hand_built_level().to_dataframe(n_decimals=4, metric_labels=True)
        pd.testing.assert_frame_equal(actual, expected)

    def test_hand_built_levels_in_feature_and_score(self):
        feature = FeatureEvaluation(name="region", label="Region")
        feature.levels["North"] = _hand_built_level()
        score = ScoreEvaluation(name="score", label="Risk")
        score.features["region"] = feature
        expected = pd.DataFrame(
            [
                [
                    "1,234,567",
                    "4,321",
                    "0.012 (-0.046, 0.079)",
                    "reject_null (p=0.012)",
                    "nan",
                    "undefined (not_requested)",
                ]
            ],
            index=pd.MultiIndex.from_tuples([("Region", "North")]),
            columns=[
                "n",
                "n_pos",
                "auroc_diff",
                "auroc_diff test",
                "ppv",
                "ppv test",
            ],
        )
        pd.testing.assert_frame_equal(score.to_dataframe(), expected)
        pd.testing.assert_frame_equal(feature.to_dataframe(add_index=True), expected)

    def test_style_dataframe_cell_text(self):
        expected = """\
| n | n_pos | auroc_diff | auroc_diff test | ppv | ppv test
North | 1,234,567 | 4,321 | 0.012 (-0.046, 0.079) | reject_null (p=0.012) | nan | undefined (not_requested)
"""
        level = _hand_built_level()
        assert _rendered(level.style_dataframe()) == expected
        assert _rendered(level.style_dataframe(rank=True)) == expected

    def test_empty_level(self):
        empty = LevelEvaluation(name="North")
        pd.testing.assert_frame_equal(
            empty.to_dataframe(), pd.DataFrame(index=["North"])
        )


# ---------------------------------------------------------------------------
# ErrorEvaluation
# ---------------------------------------------------------------------------

_ERROR_INDEX = pd.MultiIndex.from_tuples(
    [
        ("Overall", "Overall"),
        ("Group", "C"),
        ("Group", "A"),
        ("Group", "B"),
        ("Group", "D"),
        ("site", "x"),
        ("site", "y"),
    ],
    names=["feature", "level"],
)

# Rows: Overall, Group C/A/B/D, site x/y. Totals: 54 rows; groups TP 18,
# TN 18, FP 9, FN 9. "% group" divides by the group total.
_N = {
    "Overall": [54, 21, 18, 15, 0, 27, 27],
    "TP": [18, 6, 9, 3, 0, 12, 6],
    "TN": [18, 6, 3, 9, 0, 9, 9],
    "FP": [9, 6, 3, 0, 0, 3, 6],
    "FN": [9, 3, 3, 3, 0, 3, 6],
}
_GROUP_TOTAL = {"TP": 18, "TN": 18, "FP": 9, "FN": 9}
_ODDS_RATIO = {
    "TP": [nan, 0.7, 3.0, 0.4, nan, 2.8, 5 / 14],
    "TN": [nan, 0.7, 0.28, 5.0, nan, 1.0, 1.0],
    "FP": [nan, 4.0, 1.0, 0.0, nan, 0.4375, 16 / 7],
    "FN": [nan, 0.75, 1.0, 1.375, nan, 0.4375, 16 / 7],
}
# Analytic (auto) 95% intervals, rounded to 4 decimals.
_OR_CI = {
    "TP": (
        [nan, 0.1751, 0.7715, 0.0632, nan, 0.7482, 0.0900],
        [nan, 2.6122, 11.6145, 1.8670, nan, 11.1058, 1.3365],
    ),
    "TN": (
        [nan, 0.1751, 0.0451, 1.1758, nan, 0.2776, 0.2776],
        [nan, 2.6122, 1.2795, 21.7425, nan, 3.6026, 3.6026],
    ),
    "FP": (
        [nan, 0.7127, 0.1421, 0.0, nan, 0.0639, 0.4176],
        [nan, 27.4335, 5.5113, 1.1933, nan, 2.3947, 15.6515],
    ),
    "FN": (
        [nan, 0.1081, 0.1421, 0.1911, nan, 0.0639, 0.4176],
        [nan, 4.0987, 5.5113, 7.7187, nan, 2.3947, 15.6515],
    ),
}


def _expected_error_frame(labels: bool, intervals: bool) -> pd.DataFrame:
    or_name = "Odds Ratio" if labels else "odds_ratio"
    lower_name = "OR 95% CI Lower" if labels else "odds_ratio_ci_lower"
    upper_name = "OR 95% CI Upper" if labels else "odds_ratio_ci_upper"
    n_total = _N["Overall"]
    columns: dict[tuple[str, str], list] = {
        ("Overall", "N"): n_total,
        ("Overall", "% overall"): [n / 54 for n in n_total],
        ("Overall", "N_pos"): [27, 9, 12, 6, 0, 15, 12],
        ("Overall", "N_neg"): [27, 12, 6, 9, 0, 12, 15],
        ("Overall", "Pos %"): [27 / 54, 9 / 21, 12 / 18, 6 / 15, nan, 15 / 27, 12 / 27],
    }
    for group in ("TP", "TN", "FP", "FN"):
        counts = _N[group]
        lower, upper = _OR_CI[group] if intervals else ([nan] * 7, [nan] * 7)
        columns[(group, "N")] = counts
        columns[(group, "% overall")] = [n / 54 for n in counts]
        columns[(group, "% group")] = [n / _GROUP_TOTAL[group] for n in counts]
        columns[(group, or_name)] = _ODDS_RATIO[group]
        columns[(group, lower_name)] = lower
        columns[(group, upper_name)] = upper
    return pd.DataFrame(columns, index=_ERROR_INDEX)


class TestErrorEvaluationGolden:
    def test_to_dataframe_without_intervals(self, errors_no_intervals):
        actual = errors_no_intervals.to_wide_dataframe()
        expected = _expected_error_frame(labels=False, intervals=False)
        assert actual.columns.names == [None, None]
        assert actual.dtypes[("Overall", "N")] == np.int64
        assert actual.dtypes[("TP", "odds_ratio")] == np.float64
        pd.testing.assert_frame_equal(actual, expected)

    def test_to_dataframe_with_intervals_and_labels(self, errors_with_intervals):
        actual = errors_with_intervals.to_wide_dataframe(metric_labels=True)
        expected = _expected_error_frame(labels=True, intervals=True)
        pd.testing.assert_frame_equal(actual, expected, atol=1e-4)

    def test_to_dataframe_is_the_formatted_table(self, errors_with_intervals):
        table = errors_with_intervals.to_dataframe()
        styled = errors_with_intervals.style_dataframe()
        pd.testing.assert_frame_equal(table, styled.data)
        assert table.index.equals(_ERROR_INDEX)
        assert ("TP", "odds_ratio_ci_lower") not in table.columns
        assert table.loc[("Overall", "Overall"), ("Overall", "N")] == "54"
        assert table.loc[("Overall", "Overall"), ("TP", "odds_ratio")] == "\u2014"
        assert table.loc[("Group", "C"), ("TP", "odds_ratio")] == "0.700 (0.175, 2.612)"
        labelled = errors_with_intervals.to_dataframe(n_decimals=2, metric_labels=True)
        assert labelled.loc[("Group", "C"), ("TP", "Odds Ratio")] == "0.70 (0.18, 2.61)"

    def test_empty_error_tables(self):
        empty = ErrorEvaluation(name="score", label="Risk", threshold=0.5)
        pd.testing.assert_frame_equal(empty.to_dataframe(), pd.DataFrame())
        pd.testing.assert_frame_equal(empty.to_wide_dataframe(), pd.DataFrame())

    def test_style_dataframe_cell_text(self, errors_with_intervals):
        expected = """\
|  | Overall | Overall | Overall | Overall | Overall | TP | TP | TP | TP | TN | TN | TN | TN | FP | FP | FP | FP | FN | FN | FN | FN
|  | N | % overall | N_pos | N_neg | Pos % | N | % overall | % group | odds_ratio | N | % overall | % group | odds_ratio | N | % overall | % group | odds_ratio | N | % overall | % group | odds_ratio
feature | level |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
Overall | Overall | 54 | 1.000 | 27 | 27 | 0.500 | 18 | 0.333 | 1.000 | — | 18 | 0.333 | 1.000 | — | 9 | 0.167 | 1.000 | — | 9 | 0.167 | 1.000 | —
Group | C | 21 | 0.389 | 9 | 12 | 0.429 | 6 | 0.111 | 0.333 | 0.700 (0.175, 2.612) | 6 | 0.111 | 0.333 | 0.700 (0.175, 2.612) | 6 | 0.111 | 0.667 | 4.000 (0.713, 27.434) | 3 | 0.056 | 0.333 | 0.750 (0.108, 4.099)
Group | A | 18 | 0.333 | 12 | 6 | 0.667 | 9 | 0.167 | 0.500 | 3.000 (0.772, 11.615) | 3 | 0.056 | 0.167 | 0.280 (0.045, 1.279) | 3 | 0.056 | 0.333 | 1.000 (0.142, 5.511) | 3 | 0.056 | 0.333 | 1.000 (0.142, 5.511)
Group | B | 15 | 0.278 | 6 | 9 | 0.400 | 3 | 0.056 | 0.167 | 0.400 (0.063, 1.867) | 9 | 0.167 | 0.500 | 5.000 (1.176, 21.743) | 0 | 0.000 | 0.000 | 0.000 (0.000, 1.193) | 3 | 0.056 | 0.333 | 1.375 (0.191, 7.719)
Group | D | 0 | 0.000 | 0 | 0 | — | 0 | 0.000 | 0.000 | — | 0 | 0.000 | 0.000 | — | 0 | 0.000 | 0.000 | — | 0 | 0.000 | 0.000 | —
site | x | 27 | 0.500 | 15 | 12 | 0.556 | 12 | 0.222 | 0.667 | 2.800 (0.748, 11.106) | 9 | 0.167 | 0.500 | 1.000 (0.278, 3.603) | 3 | 0.056 | 0.333 | 0.438 (0.064, 2.395) | 3 | 0.056 | 0.333 | 0.438 (0.064, 2.395)
site | y | 27 | 0.500 | 12 | 15 | 0.444 | 6 | 0.111 | 0.333 | 0.357 (0.090, 1.336) | 9 | 0.167 | 0.500 | 1.000 (0.278, 3.603) | 6 | 0.111 | 0.667 | 2.286 (0.418, 15.651) | 6 | 0.111 | 0.667 | 2.286 (0.418, 15.651)
"""
        assert _rendered(errors_with_intervals.style_dataframe()) == expected

    def test_style_dataframe_labels_decimals_without_intervals(
        self, errors_no_intervals
    ):
        expected = """\
|  | Overall | Overall | Overall | Overall | Overall | TP | TP | TP | TP | TN | TN | TN | TN | FP | FP | FP | FP | FN | FN | FN | FN
|  | N | % overall | N_pos | N_neg | Pos % | N | % overall | % group | Odds Ratio | N | % overall | % group | Odds Ratio | N | % overall | % group | Odds Ratio | N | % overall | % group | Odds Ratio
feature | level |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
Overall | Overall | 54 | 1.00 | 27 | 27 | 0.50 | 18 | 0.33 | 1.00 | — | 18 | 0.33 | 1.00 | — | 9 | 0.17 | 1.00 | — | 9 | 0.17 | 1.00 | —
Group | C | 21 | 0.39 | 9 | 12 | 0.43 | 6 | 0.11 | 0.33 | 0.70 | 6 | 0.11 | 0.33 | 0.70 | 6 | 0.11 | 0.67 | 4.00 | 3 | 0.06 | 0.33 | 0.75
Group | A | 18 | 0.33 | 12 | 6 | 0.67 | 9 | 0.17 | 0.50 | 3.00 | 3 | 0.06 | 0.17 | 0.28 | 3 | 0.06 | 0.33 | 1.00 | 3 | 0.06 | 0.33 | 1.00
Group | B | 15 | 0.28 | 6 | 9 | 0.40 | 3 | 0.06 | 0.17 | 0.40 | 9 | 0.17 | 0.50 | 5.00 | 0 | 0.00 | 0.00 | 0.00 | 3 | 0.06 | 0.33 | 1.38
Group | D | 0 | 0.00 | 0 | 0 | — | 0 | 0.00 | 0.00 | — | 0 | 0.00 | 0.00 | — | 0 | 0.00 | 0.00 | — | 0 | 0.00 | 0.00 | —
site | x | 27 | 0.50 | 15 | 12 | 0.56 | 12 | 0.22 | 0.67 | 2.80 | 9 | 0.17 | 0.50 | 1.00 | 3 | 0.06 | 0.33 | 0.44 | 3 | 0.06 | 0.33 | 0.44
site | y | 27 | 0.50 | 12 | 15 | 0.44 | 6 | 0.11 | 0.33 | 0.36 | 9 | 0.17 | 0.50 | 1.00 | 6 | 0.11 | 0.67 | 2.29 | 6 | 0.11 | 0.67 | 2.29
"""
        styler = errors_no_intervals.style_dataframe(n_decimals=2, metric_labels=True)
        assert _rendered(styler) == expected


class _Share:
    """Custom error metric: the share of a level's rows that fall in the group."""

    name = "share"
    label = "Share"
    ci_eligible = False

    def compute(self, group_count, group_total, full_count, full_total):
        return group_count / full_count if full_count else nan


@pytest.fixture(scope="module")
def errors_custom_metric():
    return _make_auditor().evaluate_errors(
        "score", n_bootstraps=None, error_metric=_Share()
    )


class TestCustomErrorMetricGolden:
    """The wide table follows the evaluated metric, not a hard-coded odds ratio."""

    @staticmethod
    def _shares(group: str) -> list[float]:
        return [
            g / n if n else nan for g, n in zip(_N[group], _N["Overall"], strict=True)
        ]

    def test_to_dataframe(self, errors_custom_metric):
        actual = errors_custom_metric.to_wide_dataframe()
        for group in ("TP", "TN", "FP", "FN"):
            assert list(actual[group].columns) == [
                "N",
                "% overall",
                "% group",
                "share",
                "share_ci_lower",
                "share_ci_upper",
            ]
            np.testing.assert_allclose(actual[(group, "share")], self._shares(group))
            assert actual[(group, "share_ci_lower")].isna().all()

    def test_labels(self, errors_custom_metric):
        columns = list(
            errors_custom_metric.to_wide_dataframe(metric_labels=True)["TP"].columns
        )
        assert columns[3:] == ["Share", "Share 95% CI Lower", "Share 95% CI Upper"]

    def test_style_dataframe_cell_text(self, errors_custom_metric):
        rendered = _rendered(
            errors_custom_metric.style_dataframe(n_decimals=2, metric_labels=True)
        )
        lines = rendered.splitlines()
        assert lines[1].endswith("| N | % overall | % group | Share")
        assert "CI" not in rendered
        # Overall row: the metric is defined there, so it is shown, not blanked.
        assert lines[3].endswith("| 9 | 0.17 | 1.00 | 0.17")
        # Unobserved level D: NaN estimate shows as an em dash.
        assert lines[7].endswith("| 0 | 0.00 | 0.00 | —")
