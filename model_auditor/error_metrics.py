"""Error metrics for confusion-matrix group analysis.

Defines the AuditorErrorMetric protocol and OddsRatio, the default metric of
Auditor.evaluate_errors(), which measures how over- or under-represented each
feature level is within a confusion-matrix group (TP, TN, FP or FN) relative to
all other levels combined.

Example:
    >>> from model_auditor.error_metrics import OddsRatio
    >>> OddsRatio().compute(group_count=2, group_total=3, full_count=4, full_total=10)
    5.0"""

from typing import Protocol, runtime_checkable


@runtime_checkable
class AuditorErrorMetric(Protocol):
    """Protocol for error metrics used in Auditor.evaluate_errors().

    An error metric receives pre-aggregated counts from one confusion-matrix
    group and the full dataset for a specific feature level, and returns a
    scalar value representing some property of that group/level combination.

    Attributes:
        name: Unique identifier used as the dict key in result objects.
        label: Human-readable display name.
        ci_eligible: Whether intervals may be attempted.
        exact_interval: Optional analytic interval the metric supports. The only
            value is "conditional_odds_ratio", which OddsRatio and its subclasses
            declare; IID auto inference then uses the conditional exact interval
            for the 2x2 table. Without it, intervals are diagnosed bootstrap
            intervals.
        parameters: Optional mapping recorded in result metadata.
    """

    name: str
    label: str
    ci_eligible: bool

    def compute(
        self,
        group_count: int,
        group_total: int,
        full_count: int,
        full_total: int,
    ) -> float:
        """Compute the metric from pre-aggregated counts.

        Args:
            group_count: Rows in the confusion group that belong to this level.
            group_total: Total rows in the confusion group.
            full_count: Rows in the full dataset that belong to this level.
            full_total: Total rows in the full dataset.

        Returns:
            Scalar metric value (may be NaN for undefined cases).
        """
        raise NotImplementedError


class OddsRatio(AuditorErrorMetric):
    """Canonical 2x2 odds ratio: odds(level in group) / odds(non-level in group).

    Compares how likely a feature level is to fall in a confusion-matrix group
    relative to all other levels combined. Given a 2x2 contingency table:

        +-----------+------------+-------------+
        |           |  In group  | Not in group|
        +-----------+------------+-------------+
        |  Level    |     a      |      b      |
        |  Not Level|     c      |      d      |
        +-----------+------------+-------------+

    Where:
        a = group_count
        b = full_count - group_count
        c = group_total - group_count
        d = (full_total - full_count) - c

    Odds Ratio:
        OR = (a * d) / (b * c)

    Interpretation:
        - OR = 1: level has the same odds of group membership as all others.
        - OR > 1: level is over-represented in the group.
        - OR < 1: level is under-represented in the group.

    Undefined cases (return NaN):
        - full_count == 0: declared-but-unobserved level; no rows to compare.
        - full_total - full_count == 0: no comparator population (all rows are
          this level); the 2x2 table collapses and OR is undefined.
        - b * c == 0 and a * d == 0: both numerator and denominator are zero;
          the OR is indeterminate.

    Sparse-table arithmetic (denominator zero, numerator non-zero):
        - b == 0 (all level rows are in group) → OR = +inf.
        - c == 0 (no non-level rows in group) and a > 0 → OR = +inf.
        - a == 0 and b > 0 and c > 0 → OR = 0.0 (level absent from group).

    compute() does not validate that the counts form a coherent nonnegative
    table and applies no continuity correction.
    """

    name: str = "odds_ratio"
    label: str = "Odds Ratio"
    ci_eligible: bool = True
    exact_interval: str = "conditional_odds_ratio"

    def compute(
        self,
        group_count: int,
        group_total: int,
        full_count: int,
        full_total: int,
    ) -> float:
        # Declared-but-unobserved level: no 2x2 table can be formed.
        if full_count == 0:
            return float("nan")

        # No comparator population: all rows belong to this level.
        if full_total - full_count == 0:
            return float("nan")

        a = group_count  # level ∩ group
        b = full_count - group_count  # level ∩ not-group
        c = group_total - group_count  # not-level ∩ group
        d = (full_total - full_count) - c  # not-level ∩ not-group

        numerator = a * d
        denominator = b * c

        if denominator == 0:
            # 0/0 is indeterminate; anything/0 is infinite.
            if numerator == 0:
                return float("nan")
            return float("inf")

        return numerator / denominator
