"""Tests for Auditor.evaluate_errors() and related result types.

Coverage:
- evaluate_errors() returns ErrorEvaluation with all four confusion groups.
- OddsRatio formula correctness on deterministic synthetic data.
- NaN baseline for levels absent from the full dataset (full_count == 0).
- NaN when no comparator population (overall/Overall: full_total == full_count).
- Zero-in-group: a level present in the full dataset but absent from a specific
  confusion group yields OR == 0.0 (not NaN).
- Point estimates come from the original sample; resampling only adds intervals.
- Bootstrap CI bounds are present and satisfy lower <= upper.
- No CI for levels with NaN baseline, even when bootstraps are requested.
- Categorical ordering is preserved across all groups.
- to_wide_dataframe() produces the expected wide cross-group format.
- to_wide_dataframe() includes OR CI columns populated from LevelMetric.interval.
- Validation errors: missing data, missing outcome, bad score name, no threshold.
- Error metrics: OddsRatio subclasses keep the exact interval; malformed
  metrics are rejected; metadata records name, label and parameters.

The evaluations below are computed once per module and only read by tests.
"""

import math

import pandas as pd
import pytest

from model_auditor import Auditor, InferenceConfig
from model_auditor.error_metrics import OddsRatio
from model_auditor.schemas import ConditionalThreshold, ErrorEvaluation, ScoreEvaluation
from tests.helpers import auditor

GROUPS = ("tp", "tn", "fp", "fn")
GROUP_SECTIONS = ("TP", "TN", "FP", "FN")
OBSERVED = ("Female", "Male", "Other")
DECLARED_ORDER = ["Female", "Male", "Other", "Unknown"]

# ---------------------------------------------------------------------------
# Synthetic dataset
# ---------------------------------------------------------------------------

# Layout (threshold = 0.5):
#   Female: 4 TP, 1 FP, 1 FN, 2 TN  → 8 rows
#   Male:   3 TP, 1 FP, 1 FN, 3 TN  → 8 rows
#   Other:  1 TP, 0 FP, 1 FN, 2 TN  → 4 rows
#   Total:  8 TP, 2 FP, 3 FN, 7 TN  → 20 rows
#
# Canonical OR for Female in TP group:
#   a=4 (Female∩TP), b=4 (Female∩not-TP), c=4 (not-Female∩TP), d=8 (not-Female∩not-TP)
#   OR = (4*8)/(4*4) = 2.0
#
# OR for Other in FP group (zero-in-group):
#   a=0, b=4, c=2, d=14 → OR = 0/8 = 0.0


def _make_df(include_unknown: bool = False) -> pd.DataFrame:
    """Return a deterministic binary-classification DataFrame.

    Groups Female, Male, Other are always present.  If include_unknown=False,
    'Unknown' is declared as a category but never observed, giving a
    declared-but-unobserved level to test NaN baseline behaviour.
    """
    rows = []

    # Female
    rows.extend([{"gender": "Female", "score": 0.8, "label": 1}] * 4)  # TP
    rows.append({"gender": "Female", "score": 0.7, "label": 0})  # FP
    rows.append({"gender": "Female", "score": 0.3, "label": 1})  # FN
    rows.extend([{"gender": "Female", "score": 0.2, "label": 0}] * 2)  # TN

    # Male
    rows.extend([{"gender": "Male", "score": 0.9, "label": 1}] * 3)  # TP
    rows.append({"gender": "Male", "score": 0.6, "label": 0})  # FP
    rows.append({"gender": "Male", "score": 0.4, "label": 1})  # FN
    rows.extend([{"gender": "Male", "score": 0.1, "label": 0}] * 3)  # TN

    # Other
    rows.append({"gender": "Other", "score": 0.8, "label": 1})  # TP
    rows.append({"gender": "Other", "score": 0.3, "label": 1})  # FN
    rows.extend([{"gender": "Other", "score": 0.1, "label": 0}] * 2)  # TN

    if include_unknown:
        rows.extend([{"gender": "Unknown", "score": 0.8, "label": 1}] * 2)
        rows.extend([{"gender": "Unknown", "score": 0.2, "label": 0}] * 2)

    df = pd.DataFrame(rows)
    df["gender"] = pd.Categorical(df["gender"], categories=DECLARED_ORDER, ordered=True)
    return df


def _make_auditor(df: pd.DataFrame) -> Auditor:
    return auditor(df, outcome="label", scores="score", features=["gender"])


# ---------------------------------------------------------------------------
# Helpers for exact OR assertions
# ---------------------------------------------------------------------------


def _or(group_count: int, group_total: int, full_count: int, full_total: int) -> float:
    """Canonical 2x2 odds ratio matching OddsRatio.compute()."""
    if full_count == 0:
        return float("nan")
    if full_total - full_count == 0:
        return float("nan")
    a = group_count
    b = full_count - group_count
    c = group_total - group_count
    d = (full_total - full_count) - c
    numerator = a * d
    denominator = b * c
    if denominator == 0:
        if numerator == 0:
            return float("nan")
        return float("inf")
    return numerator / denominator


def _odds_ratio(result: ErrorEvaluation, group: str, level: str, feature="gender"):
    """Return the odds-ratio LevelMetric for one level of one confusion group."""
    return result.groups[group].features[feature].levels[level].metrics["odds_ratio"]


# ---------------------------------------------------------------------------
# Shared evaluations (read-only)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def plain() -> ErrorEvaluation:
    """Evaluation without resampling."""
    return _make_auditor(_make_df()).evaluate_errors(
        score_name="score", n_bootstraps=None
    )


@pytest.fixture(scope="module")
def boot() -> ErrorEvaluation:
    """Evaluation with seeded bootstrap intervals."""
    return _make_auditor(_make_df()).evaluate_errors(
        score_name="score",
        n_bootstraps=100,
        inference=InferenceConfig(random_state=0),
    )


@pytest.fixture(scope="module")
def plain_df(plain) -> pd.DataFrame:
    return plain.to_wide_dataframe()


@pytest.fixture(scope="module")
def boot_df(boot) -> pd.DataFrame:
    return boot.to_wide_dataframe()


# ---------------------------------------------------------------------------
# TestEvaluateErrorsStructure
# ---------------------------------------------------------------------------


class TestEvaluateErrorsStructure:
    """evaluate_errors() exposes deterministic, truth-checked structure."""

    def test_returns_error_evaluation(self, plain):
        assert isinstance(plain, ErrorEvaluation)
        assert set(plain.groups.keys()) == set(GROUPS)

    def test_name_label_and_threshold(self, plain):
        assert plain.name == "score"
        assert plain.label == "score"
        assert plain.threshold == 0.5

    def test_conditional_threshold_changes_confusion_group_support_counts(self):
        spec = ConditionalThreshold(
            feature="gender",
            levels={"Female": 0.75, "Male": 0.95, "Other": 0.05},
        )

        result = _make_auditor(_make_df()).evaluate_errors(
            score_name="score",
            threshold=spec,
            n_bootstraps=None,
        )

        assert result.threshold == spec
        support = result.support_data
        assert support["tp"]["gender"]["Female"]["n"] == 4
        assert support["tp"]["gender"]["Male"]["n"] == 0
        assert support["tp"]["gender"]["Other"]["n"] == 2
        assert support["tn"]["gender"]["Female"]["n"] == 3
        assert support["tn"]["gender"]["Male"]["n"] == 4
        assert support["fp"]["gender"]["Other"]["n"] == 2
        assert support["fn"]["gender"]["Male"]["n"] == 4

    @pytest.mark.parametrize(
        ("group", "level", "n"),
        [
            ("tp", "Female", 4),
            ("tp", "Male", 3),
            ("tp", "Other", 1),
            ("fn", "Female", 1),
            ("tn", "Male", 3),
        ],
    )
    def test_support_counts(self, plain, group, level, n):
        assert plain.support_data[group]["gender"][level]["n"] == n

    def test_support_data_is_derived_and_read_only(self, plain):
        support = plain.support_data
        female = support["tp"]["gender"]["Female"]
        group_n = sum(level["n"] for level in support["tp"]["gender"].values())
        assert female["pct_overall"] == female["n"] / plain.global_total_n
        assert female["pct_group"] == female["n"] / group_n
        support["tp"]["gender"]["Female"]["n"] = -1
        assert plain.support_data["tp"]["gender"]["Female"]["n"] == 4
        with pytest.raises(AttributeError):
            plain.support_data = {}
        with pytest.raises(TypeError):
            ErrorEvaluation(name="s", label="S", threshold=0.5, support_data={})
        assert ErrorEvaluation(name="s", label="S", threshold=0.5).support_data == {}

    def test_each_group_is_score_evaluation(self, plain):
        for group_eval in plain.groups.values():
            assert isinstance(group_eval, ScoreEvaluation)
            assert {"gender", "overall"}.issubset(group_eval.features.keys())


# ---------------------------------------------------------------------------
# TestOddsRatioValues
# ---------------------------------------------------------------------------


class TestOddsRatioValues:
    """OR formula correctness on deterministic data."""

    @pytest.mark.parametrize(
        ("group", "level", "counts", "expected"),
        [
            # a=4, b=4, c=4, d=8 → OR=32/16=2.0
            ("tp", "Female", (4, 8, 8, 20), 2.0),
            # a=3, b=5, c=5, d=7 → OR=21/25=0.84
            ("tp", "Male", (3, 8, 8, 20), 0.84),
            # a=1, b=3, c=7, d=9 → OR=9/21=3/7
            ("tp", "Other", (1, 8, 4, 20), 3 / 7),
            # FN total=3; Female FN=1; a=1, b=7, c=2, d=10 → OR=10/14=5/7
            ("fn", "Female", (1, 3, 8, 20), 5 / 7),
        ],
    )
    def test_level_odds_ratio(self, plain, group, level, counts, expected):
        score = _odds_ratio(plain, group, level).score
        assert abs(score - _or(*counts)) < 1e-10
        assert score == pytest.approx(expected)

    @pytest.mark.parametrize("group", GROUPS)
    def test_overall_or_is_nan(self, plain, group):
        # The overall level covers all rows: full_total - full_count == 0 → NaN.
        overall_or = _odds_ratio(plain, group, "Overall", feature="overall").score
        assert math.isnan(overall_or), (
            f"Overall OR for group '{group}' should be NaN (no comparator), got {overall_or}"
        )


# ---------------------------------------------------------------------------
# TestZeroInGroup
# ---------------------------------------------------------------------------


class TestZeroInGroup:
    """Level present in full dataset but absent from a confusion group → OR == 0.0."""

    def test_other_in_fp_is_zero_not_nan(self, plain):
        # Other has no FP rows (all Other scores are 0.3/0.1 < threshold=0.5).
        # a=0, b=4, c=2, d=14 → OR=0/8=0.0
        ratio = _odds_ratio(plain, "fp", "Other").score
        assert ratio == 0.0, f"Expected 0.0 for Other in FP, got {ratio}"
        assert not math.isnan(ratio), "Zero-in-group OR must not be NaN"


# ---------------------------------------------------------------------------
# TestNaNBaseline
# ---------------------------------------------------------------------------


class TestNaNBaseline:
    """Level absent from the full dataset (full_count == 0) → OR NaN, no CI."""

    def test_unobserved_category_nan_or(self, plain):
        # 'Unknown' is a declared category with zero rows in the full dataset.
        ratio = _odds_ratio(plain, "tp", "Unknown").score
        assert math.isnan(ratio), f"Expected NaN for unobserved 'Unknown', got {ratio}"

    @pytest.mark.parametrize("group", GROUPS)
    def test_unobserved_category_no_ci(self, boot, group):
        lm = _odds_ratio(boot, group, "Unknown")
        assert lm.interval is None, (
            f"NaN-baseline level 'Unknown' in group '{group}' must have no CI, "
            f"got {lm.interval}"
        )

    def test_unobserved_category_nan_score_with_bootstraps(self, boot):
        """Bootstrap must preserve NaN score for levels with undefined baseline."""
        assert math.isnan(_odds_ratio(boot, "tp", "Unknown").score)


# ---------------------------------------------------------------------------
# TestBootstrap
# ---------------------------------------------------------------------------


class TestBootstrap:
    """Bootstrap path: point estimates stay on the original sample; CIs populated."""

    @pytest.mark.parametrize("level", OBSERVED)
    def test_observed_levels_have_ci(self, boot, level):
        assert _odds_ratio(boot, "tp", level).interval is not None, (
            f"Observed level '{level}' must have a CI after bootstrapping"
        )

    @pytest.mark.parametrize("group", GROUPS)
    def test_ci_lower_le_upper(self, boot, group):
        for level in OBSERVED:
            lm = _odds_ratio(boot, group, level)
            if lm.interval is not None:
                lower, upper = lm.interval
                assert lower <= upper, (
                    f"CI for {level} in {group}: lower={lower} > upper={upper}"
                )

    @pytest.mark.parametrize("group", GROUPS)
    def test_point_estimate_is_unchanged_by_resampling(self, plain, boot, group):
        """The OR point estimate uses the original sample, not a bootstrap mean."""
        for level in DECLARED_ORDER:
            resampled = _odds_ratio(boot, group, level).score
            assert isinstance(resampled, float)
            assert resampled == pytest.approx(
                _odds_ratio(plain, group, level).score, rel=0, abs=0, nan_ok=True
            ), f"{level} in {group}"

    @pytest.mark.parametrize("group", GROUPS)
    def test_no_bootstraps_no_ci(self, plain, group):
        for level in OBSERVED:
            assert _odds_ratio(plain, group, level).interval is None, (
                f"No bootstraps requested; {level} in {group} should have no CI"
            )


# ---------------------------------------------------------------------------
# TestCategoricalOrdering
# ---------------------------------------------------------------------------


class TestCategoricalOrdering:
    """Declared categorical order is preserved in every group's feature evaluation."""

    @pytest.mark.parametrize("group", GROUPS)
    def test_gender_levels_follow_declared_order(self, plain, group):
        levels = plain.groups[group].features["gender"].levels
        assert "Unknown" in levels, (
            f"'Unknown' placeholder missing from group '{group}'"
        )
        keys = list(levels.keys())
        assert keys == DECLARED_ORDER, (
            f"Group '{group}': expected {DECLARED_ORDER}, got {keys}"
        )


# ---------------------------------------------------------------------------
# TestToDataframe — wide cross-group format contract
# ---------------------------------------------------------------------------


class TestToDataframe:
    """ErrorEvaluation.to_wide_dataframe() wide cross-group format contract.

    Dataset used (threshold=0.5, global_total_n=20):
      Female: 4 TP, 1 FP, 1 FN, 2 TN  → 8 rows
      Male:   3 TP, 1 FP, 1 FN, 3 TN  → 8 rows
      Other:  1 TP, 0 FP, 1 FN, 2 TN  → 4 rows
      Unknown: 0 rows (declared but unobserved)
    """

    # -- basic structure -------------------------------------------------------

    def test_frame_structure(self, plain_df):
        assert isinstance(plain_df, pd.DataFrame)
        assert plain_df.index.nlevels == 2, (
            f"Expected 2-level MultiIndex (feature, level), got {plain_df.index.nlevels}"
        )
        assert list(plain_df.index.names) == ["feature", "level"]
        assert isinstance(plain_df.columns, pd.MultiIndex)

    # -- row membership --------------------------------------------------------

    @pytest.mark.parametrize(
        "row",
        [
            ("Overall", "Overall"),
            ("gender", "Female"),
            ("gender", "Male"),
            ("gender", "Other"),
            # Declared-but-unobserved 'Unknown' category must appear as a row.
            ("gender", "Unknown"),
        ],
    )
    def test_row_present(self, plain_df, row):
        assert row in plain_df.index, f"Row {row!r} missing from index"

    # -- column section presence -----------------------------------------------

    def test_column_sections(self, plain_df):
        top_cols = set(plain_df.columns.get_level_values(0))
        # Class Balance is no longer a top-level section; its columns moved to Overall.
        assert "Class Balance" not in top_cols
        assert "Overall" in top_cols
        assert set(GROUP_SECTIONS).issubset(top_cols)

    # -- column sub-column completeness ----------------------------------------

    def test_overall_section_sub_columns(self, plain_df):
        """Overall section includes N, % overall, and the class-balance sub-columns."""
        overall_cols = set(plain_df["Overall"].columns)
        assert overall_cols == {"N", "% overall", "N_pos", "N_neg", "Pos %"}

    @pytest.mark.parametrize("group", GROUP_SECTIONS)
    def test_group_section_sub_columns_default_names(self, plain_df, group):
        group_cols = set(plain_df[group].columns)
        expected = {
            "N",
            "% overall",
            "% group",
            "odds_ratio",
            "odds_ratio_ci_lower",
            "odds_ratio_ci_upper",
        }
        assert expected.issubset(group_cols), (
            f"Group {group} missing columns; got {group_cols}"
        )

    def test_metric_labels_flag_renames_or_columns(self, plain):
        df_labels = plain.to_wide_dataframe(metric_labels=True)
        for group in GROUP_SECTIONS:
            assert "Odds Ratio" in df_labels[group].columns
            assert "OR 95% CI Lower" in df_labels[group].columns
            assert "OR 95% CI Upper" in df_labels[group].columns
            assert "odds_ratio" not in df_labels[group].columns
            assert "odds_ratio_ci_lower" not in df_labels[group].columns
            assert "odds_ratio_ci_upper" not in df_labels[group].columns

    # -- numeric types ---------------------------------------------------------

    def test_all_columns_are_numeric(self, plain_df):
        """to_wide_dataframe() must return numeric data, never preformatted strings."""
        for col in plain_df.columns:
            non_nan = plain_df[col].dropna()
            if len(non_nan) == 0:
                continue
            assert non_nan.dtype.kind in ("f", "i", "u"), (
                f"Column {col} has non-numeric dtype {plain_df[col].dtype}"
            )

    # -- overall/Overall row: OR and CI columns must be NaN -------------------

    @pytest.mark.parametrize("group", GROUP_SECTIONS)
    def test_overall_row_or_and_ci_are_nan(self, plain_df, group):
        """(Overall, Overall) row emits NaN for the group OR and its CI columns.

        The OR is undefined when all rows belong to the level (no comparator
        population exists).
        """
        overall_row = plain_df.loc[("Overall", "Overall")]
        or_val = overall_row[(group, "odds_ratio")]
        assert pd.isna(or_val), (
            f"Overall/Overall OR for {group} must be NaN, got {or_val}"
        )
        assert pd.isna(overall_row[(group, "odds_ratio_ci_lower")])
        assert pd.isna(overall_row[(group, "odds_ratio_ci_upper")])

    # -- no-bootstrap run: CI columns are NaN --------------------------------

    @pytest.mark.parametrize("group", GROUP_SECTIONS)
    def test_ci_columns_are_nan_without_bootstraps(self, plain_df, group):
        """When n_bootstraps=None, all CI bound columns must be NaN."""
        assert plain_df[(group, "odds_ratio_ci_lower")].isna().all(), (
            f"CI lower column for {group} should be all-NaN without bootstraps"
        )
        assert plain_df[(group, "odds_ratio_ci_upper")].isna().all(), (
            f"CI upper column for {group} should be all-NaN without bootstraps"
        )

    @pytest.mark.parametrize(
        ("column", "expected"),
        [
            # N_pos = TP_n(4) + FN_n(1) = 5 (now in Overall section).
            (("Overall", "N_pos"), 5),
            # N_neg = TN_n(2) + FP_n(1) = 3 (now in Overall section).
            (("Overall", "N_neg"), 3),
            # Pos % = 5 / 8 (fraction of Female rows that are positive).
            (("Overall", "Pos %"), 5 / 8),
            # % overall uses the global N denominator: TP 4/20.
            (("TP", "% overall"), 4 / 20),
            # % group uses the confusion-group total: TP 4/8.
            (("TP", "% group"), 4 / 8),
        ],
    )
    def test_female_row_values(self, plain_df, column, expected):
        value = plain_df.loc[("gender", "Female")][column]
        assert abs(value - expected) < 1e-10

    def test_neg_pct_absent(self, plain_df):
        """Neg % is redundant (= 1 - Pos %) and must not appear anywhere."""
        leaf_cols = [col[1] for col in plain_df.columns]
        assert "Neg %" not in leaf_cols

    def test_first_two_columns_are_overall(self, plain_df):
        """First two leaf columns are ('Overall', 'N') then ('Overall', '% overall')."""
        cols = list(plain_df.columns)
        assert cols[0] == ("Overall", "N"), (
            f"First column should be ('Overall', 'N'), got {cols[0]}"
        )
        assert cols[1] == ("Overall", "% overall"), (
            f"Second column should be ('Overall', '% overall'), got {cols[1]}"
        )

    # -- support counts for unobserved category --------------------------------

    @pytest.mark.parametrize("group", GROUP_SECTIONS)
    def test_unobserved_level_n_is_zero(self, plain_df, group):
        """Unobserved 'Unknown' level must have N=0 for all groups."""
        n = plain_df.loc[("gender", "Unknown")][(group, "N")]
        assert n == 0, f"Unobserved 'Unknown' should have N=0 for {group}, got {n}"

    # -- empty container -------------------------------------------------------

    def test_empty_groups_dict_returns_empty_dataframe(self):
        empty = ErrorEvaluation(name="x", label="x", threshold=0.5)
        df = empty.to_wide_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0


# ---------------------------------------------------------------------------
# TestToDataframeWithBootstrap — CI columns populated after bootstrapping
# ---------------------------------------------------------------------------


class TestToDataframeWithBootstrap:
    """CI columns in to_wide_dataframe() are populated when n_bootstraps is set."""

    @pytest.mark.parametrize("group", GROUP_SECTIONS)
    def test_ci_columns(self, boot_df, group):
        for suffix in ("odds_ratio_ci_lower", "odds_ratio_ci_upper"):
            # Present in the schema with floating-point dtype.
            assert (group, suffix) in boot_df.columns
            col = boot_df[(group, suffix)]
            assert col.dtype.kind == "f", (
                f"({group}, {suffix}) should be float dtype, got {col.dtype}"
            )

    @pytest.mark.parametrize("group", GROUP_SECTIONS)
    def test_observed_level_ci_bounds(self, boot_df, group):
        """Observed levels have non-NaN, ordered CI values after bootstrapping.

        CI bounds may be +inf (OR is unbounded when b*c==0 in a bootstrap sample)
        but must never be NaN for observed levels.
        """
        for level in OBSERVED:
            row = boot_df.loc[("gender", level)]
            lower = row[(group, "odds_ratio_ci_lower")]
            upper = row[(group, "odds_ratio_ci_upper")]
            assert not pd.isna(lower), (
                f"CI lower for {level}/{group} should not be NaN after bootstrapping"
            )
            assert not pd.isna(upper), (
                f"CI upper for {level}/{group} should not be NaN after bootstrapping"
            )
            assert lower <= upper, f"{level}/{group}: CI lower={lower} > upper={upper}"

    @pytest.mark.parametrize("row", [("gender", "Unknown"), ("Overall", "Overall")])
    @pytest.mark.parametrize("group", GROUP_SECTIONS)
    def test_undefined_or_rows_keep_nan_ci(self, boot_df, row, group):
        """Unobserved 'Unknown' and (Overall, Overall) keep NaN CIs after resampling."""
        assert pd.isna(boot_df.loc[row][(group, "odds_ratio_ci_lower")])
        assert pd.isna(boot_df.loc[row][(group, "odds_ratio_ci_upper")])


# ---------------------------------------------------------------------------
# TestValidation
# ---------------------------------------------------------------------------


class TestValidation:
    """evaluate_errors() raises descriptive errors for invalid state."""

    def test_no_data_raises(self):
        a = Auditor()
        a.add_score(name="score", threshold=0.5)
        with pytest.raises(ValueError, match="add_data"):
            a.evaluate_errors(score_name="score")

    def test_no_outcome_raises(self):
        a = Auditor()
        a.add_data(pd.DataFrame({"score": [0.5], "label": [1]}))
        a.add_score(name="score", threshold=0.5)
        with pytest.raises(ValueError, match="add_outcome"):
            a.evaluate_errors(score_name="score")

    def test_unknown_score_name_raises(self):
        a = _make_auditor(_make_df())
        with pytest.raises(ValueError, match="not found"):
            a.evaluate_errors(score_name="nonexistent")

    def test_no_threshold_raises(self):
        a = Auditor()
        df = _make_df()
        a.add_data(df)
        a.add_feature(name="gender")
        a.add_score(name="score")  # no threshold
        a.add_outcome(name="label")
        with pytest.raises(ValueError, match="[Tt]hreshold"):
            a.evaluate_errors(score_name="score")

    def test_threshold_passed_at_call_time(self):
        """Threshold can be overridden per-call even when one is set on the score."""
        a = _make_auditor(_make_df())
        result = a.evaluate_errors(score_name="score", threshold=0.6, n_bootstraps=None)
        assert result.threshold == 0.6


# ---------------------------------------------------------------------------
# TestStyleDataframe — style_dataframe() rendering and tier behaviour
# ---------------------------------------------------------------------------


def _render_html(styler: "pd.io.formats.style.Styler") -> str:
    """Render Styler to HTML, compatible with pandas < 1.4 and >= 1.4."""
    try:
        return styler.to_html()
    except AttributeError:
        return styler.render()  # type: ignore[attr-defined]


class TestStyleDataframe:
    """ErrorEvaluation.style_dataframe() rendering contract.

    Uses the canonical 20-row synthetic dataset (Female / Male / Other / Unknown,
    threshold=0.5).  OR values are deterministic; see OR derivations in the
    TestOddsRatioValues comments at the top of this file.
    """

    # -- OR column formatting ---------------------------------------------------

    def test_or_shows_inline_ci_with_bootstraps(self, boot):
        """With bootstraps, OR cells show 'value (lo, hi)' inline."""
        display_df = boot.style_dataframe(n_decimals=3).data
        for group in GROUP_SECTIONS:
            for level in OBSERVED:
                val = display_df.at[("gender", level), (group, "odds_ratio")]
                assert "(" in str(val) and "," in str(val), (
                    f"Expected inline CI for {level}/{group}, got {val!r}"
                )

    def test_or_shows_value_only_without_bootstraps(self, plain):
        """Without bootstraps, OR cells show just the numeric value (no parens)."""
        display_df = plain.style_dataframe(n_decimals=3).data
        for group in GROUP_SECTIONS:
            for level in OBSERVED:
                val = display_df.at[("gender", level), (group, "odds_ratio")]
                assert "(" not in str(val), (
                    f"Expected no CI parens for {level}/{group} without bootstraps, got {val!r}"
                )
                assert val != "—", (
                    f"{level}/{group} has a defined OR; must not show em dash"
                )

    def test_nan_or_shows_em_dash(self, plain):
        """NaN OR values (Overall/Overall row) must render as em dash."""
        display_df = plain.style_dataframe().data
        for group in GROUP_SECTIONS:
            val = display_df.at[("Overall", "Overall"), (group, "odds_ratio")]
            assert val == "—", (
                f"Expected em dash for Overall OR in {group}, got {val!r}"
            )

    def test_n_decimals_respected_in_or_cell(self, plain):
        """OR cell text uses the requested decimal precision."""
        display_df = plain.style_dataframe(n_decimals=2).data
        val = display_df.at[("gender", "Female"), ("TP", "odds_ratio")]
        assert val == "2.00", (
            f"Expected '2.00' for Female/TP OR at n_decimals=2, got {val!r}"
        )

    # -- CI columns absent from styled output -----------------------------------

    def test_ci_columns_absent_from_styled_output(self, boot):
        """CI bound columns must not appear in the Styler display DataFrame."""
        leaf_cols = [col[1] for col in boot.style_dataframe().data.columns]
        assert "odds_ratio_ci_lower" not in leaf_cols, (
            "CI lower must be hidden in styled output"
        )
        assert "odds_ratio_ci_upper" not in leaf_cols, (
            "CI upper must be hidden in styled output"
        )

    def test_ci_columns_absent_with_metric_labels(self, boot):
        """CI columns absent even when metric_labels=True swaps column names."""
        styler = boot.style_dataframe(metric_labels=True)
        leaf_cols = [col[1] for col in styler.data.columns]
        assert "OR 95% CI Lower" not in leaf_cols
        assert "OR 95% CI Upper" not in leaf_cols

    # -- OR column present in styled output ------------------------------------

    def test_or_column_present_in_styled_output(self, plain):
        """OR column is present in the Styler for every group section."""
        styler = plain.style_dataframe()
        for group in GROUP_SECTIONS:
            assert (group, "odds_ratio") in styler.data.columns, (
                f"OR column missing from styled output for group {group}"
            )

    # -- no performance colors ---------------------------------------------------

    def test_enrichment_has_no_performance_colors(self, plain):
        assert "background-color" not in _render_html(plain.style_dataframe())


# ---------------------------------------------------------------------------
# TestErrorMetricCapabilities
# ---------------------------------------------------------------------------


class _Subclassed(OddsRatio):
    name = "subclassed_or"
    label = "Subclassed OR"


class _Enrichment:
    name = "enrichment"
    label = "Enrichment"
    ci_eligible = False
    parameters = {"kind": "share"}

    def compute(self, group_count, group_total, full_count, full_total):
        return group_count / group_total if group_total else float("nan")


class TestErrorMetricCapabilities:
    """Error metrics declare their exact interval and are validated up front."""

    def test_odds_ratio_subclass_keeps_the_exact_interval(self, boot):
        result = _make_auditor(_make_df()).evaluate_errors(
            score_name="score",
            n_bootstraps=100,
            inference=InferenceConfig(random_state=0),
            error_metric=_Subclassed(),
        )
        for group in GROUPS:
            built_in = _odds_ratio(boot, group, "Female")
            sub = result.groups[group].features["gender"].levels["Female"]
            sub = sub.metrics["subclassed_or"]
            assert sub.interval_method == built_in.interval_method
            assert sub.interval_method == "conditional_exact"
            assert sub.interval == built_in.interval

    def test_metadata_records_the_error_metric(self, plain):
        assert plain.metadata["error_metric"] == "odds_ratio"
        assert plain.metadata["error_metric_details"] == {
            "name": "odds_ratio",
            "label": "Odds Ratio",
            "parameters": {},
            "exact_interval": "conditional_odds_ratio",
        }
        assert plain.groups["tp"].metadata["error_metric_details"]["name"] == (
            "odds_ratio"
        )

    def test_custom_metric_details_are_copied(self):
        metric = _Enrichment()
        result = _make_auditor(_make_df()).evaluate_errors(
            score_name="score", n_bootstraps=None, error_metric=metric
        )
        details = result.metadata["error_metric_details"]
        assert details == {
            "name": "enrichment",
            "label": "Enrichment",
            "parameters": {"kind": "share"},
            "exact_interval": None,
        }
        details["parameters"]["kind"] = "changed"
        assert metric.parameters == {"kind": "share"}

    def test_class_is_rejected_with_a_hint(self):
        with pytest.raises(ValueError, match=r"is a class; pass an instance"):
            _make_auditor(_make_df()).evaluate_errors(
                score_name="score", error_metric=OddsRatio
            )

    @pytest.mark.parametrize(
        ("attributes", "message"),
        [
            ({"name": None}, "name must be a nonempty string"),
            ({"label": 1}, "label must be a string"),
            ({"ci_eligible": None}, "ci_eligible must be True or False"),
            ({"compute": None}, "needs a callable compute"),
            ({"exact_interval": "wald"}, "exact_interval must be None or one of"),
        ],
    )
    def test_malformed_metric_is_rejected(self, attributes, message):
        metric = _Enrichment()
        for key, value in attributes.items():
            setattr(metric, key, value)
        with pytest.raises(ValueError, match=message):
            _make_auditor(_make_df()).evaluate_errors(
                score_name="score", n_bootstraps=None, error_metric=metric
            )
