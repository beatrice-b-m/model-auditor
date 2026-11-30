"""Metric input calculations for confusion matrix components.

This module defines the AuditorMetricInput protocol and provides
implementations for calculating true positives, false positives,
true negatives, and false negatives from prediction data.

Built-in transforms compute vectorized 0/1 indicators and mutate the supplied
DataFrame by adding or replacing a column. Auditor uses these on private slices.
Direct callers should pass a copy when they need to preserve their input.
Register custom inputs with Auditor.register_metric_input().
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class AuditorMetricInput(Protocol):
    """Protocol defining the interface for metric input calculators.

    Metric inputs are intermediate values computed row-wise that are
    then used by metrics for aggregation (e.g., TP, FP, TN, FN).

    Attributes:
        name: Column name to use when adding this input to a DataFrame.
        label: Human-readable display name.
        inputs: List of column names required to compute this input. Names may
            be base columns, built-in inputs, registered inputs or data columns;
            the Auditor applies inputs in dependency order.

    Notes:
        Implementations need not subclass this protocol; any object with these
        attributes and a vectorized data_transform matches it, including at
        runtime with isinstance(). Register custom inputs with
        Auditor.register_metric_input().
    """

    name: str
    label: str
    inputs: list[str]

    def data_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add this input's column to a private evaluation frame.

        Args:
            data: Frame holding every column named in ``inputs``.

        Returns:
            A DataFrame with the same rows and a ``name`` column. Implementations
            may add the column to ``data`` in place and return it; the Auditor
            passes private frames. Values must depend only on their own row, so
            resampled rows carry correct values.

        Raises:
            KeyError: A required input column is missing.
        """
        ...


class TruePositives(AuditorMetricInput):
    """Calculator for true positive indicators.

    Produces 1 for rows where both ground truth and prediction are positive,
    0 otherwise.
    """

    name: str = "tp"
    label: str = "TP"
    inputs: list[str] = ["_truth", "_binary_pred"]

    def data_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add or replace the tp indicator column using vectorized comparisons.

        Args:
            data: DataFrame with nonmissing binary _truth and _binary_pred columns.
                Binary validity is not checked here; Auditor evaluation validates it.

        Returns:
            The same DataFrame object, mutated in place with integer 0/1 column tp.
            Row order and index are preserved; copy data first to avoid mutation.

        Raises:
            KeyError: A required input column is missing."""
        data[self.name] = (
            (data["_truth"] == 1.0) & (data["_binary_pred"] == 1.0)
        ).astype(int)
        return data


class FalsePositives(AuditorMetricInput):
    """Calculator for false positive indicators.

    Produces 1 for rows where ground truth is negative but prediction is
    positive, 0 otherwise.
    """

    name: str = "fp"
    label: str = "FP"
    inputs: list[str] = ["_truth", "_binary_pred"]

    def data_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add or replace the fp indicator column using vectorized comparisons.

        Args:
            data: DataFrame with nonmissing binary _truth and _binary_pred columns.
                Binary validity is not checked here; Auditor evaluation validates it.

        Returns:
            The same DataFrame object, mutated in place with integer 0/1 column fp.
            Row order and index are preserved; copy data first to avoid mutation.

        Raises:
            KeyError: A required input column is missing."""
        data[self.name] = (
            (data["_truth"] == 0.0) & (data["_binary_pred"] == 1.0)
        ).astype(int)
        return data


class TrueNegatives(AuditorMetricInput):
    """Calculator for true negative indicators.

    Produces 1 for rows where both ground truth and prediction are negative,
    0 otherwise.
    """

    name: str = "tn"
    label: str = "TN"
    inputs: list[str] = ["_truth", "_binary_pred"]

    def data_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add or replace the tn indicator column using vectorized comparisons.

        Args:
            data: DataFrame with nonmissing binary _truth and _binary_pred columns.
                Binary validity is not checked here; Auditor evaluation validates it.

        Returns:
            The same DataFrame object, mutated in place with integer 0/1 column tn.
            Row order and index are preserved; copy data first to avoid mutation.

        Raises:
            KeyError: A required input column is missing."""
        data[self.name] = (
            (data["_truth"] == 0.0) & (data["_binary_pred"] == 0.0)
        ).astype(int)
        return data


class FalseNegatives(AuditorMetricInput):
    """Calculator for false negative indicators.

    Produces 1 for rows where ground truth is positive but prediction is
    negative, 0 otherwise.
    """

    name: str = "fn"
    label: str = "FN"
    inputs: list[str] = ["_truth", "_binary_pred"]

    def data_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add or replace the fn indicator column using vectorized comparisons.

        Args:
            data: DataFrame with nonmissing binary _truth and _binary_pred columns.
                Binary validity is not checked here; Auditor evaluation validates it.

        Returns:
            The same DataFrame object, mutated in place with integer 0/1 column fn.
            Row order and index are preserved; copy data first to avoid mutation.

        Raises:
            KeyError: A required input column is missing."""
        data[self.name] = (
            (data["_truth"] == 1.0) & (data["_binary_pred"] == 0.0)
        ).astype(int)
        return data


CONFUSION_GROUPS = ("tp", "tn", "fp", "fn")
"""Built-in confusion indicator names, in the order results report them."""

BUILTIN_INPUTS: Mapping[str, type[AuditorMetricInput]] = MappingProxyType(
    {
        cls.name: cls
        for cls in (TruePositives, TrueNegatives, FalsePositives, FalseNegatives)
    }
)
"""Built-in metric inputs by name; read-only."""


def validate_metric_input(metric_input: object) -> None:
    """Check the structure of a metric input instance.

    Args:
        metric_input: Instance to check. Name policy (reserved, built-in or
            duplicate names) is the Auditor's and is not checked here.

    Raises:
        ValueError: The name is not a nonempty string, the label is not a
            string, inputs is not a list or tuple of strings, or data_transform
            is not callable.
    """
    name = getattr(metric_input, "name", None)
    inputs = getattr(metric_input, "inputs", None)
    if not isinstance(name, str) or not name:
        raise ValueError("Metric input name must be a nonempty string.")
    if not isinstance(getattr(metric_input, "label", None), str):
        raise ValueError(f"Metric input {name!r} label must be a string.")
    if not isinstance(inputs, (list, tuple)) or not all(
        isinstance(item, str) for item in inputs
    ):
        raise ValueError(
            f"Metric input {name!r} inputs must be a list of column names."
        )
    if not callable(getattr(metric_input, "data_transform", None)):
        raise ValueError(f"Metric input {name!r} needs a callable data_transform.")
