"""Metric inputs: per-row columns that metrics aggregate.

Defines the AuditorMetricInput protocol and the built-in confusion indicators
(tp, fp, tn, fn). Built-in transforms read nonmissing binary _truth and
_binary_pred columns (binary validity is checked by Auditor evaluation, not
here) and add or replace an integer 0/1 column named after the input, mutating
and returning the supplied DataFrame with its rows and index unchanged. Auditor
uses them on private frames; direct callers should pass a copy to preserve
their input. Register custom inputs with Auditor.register_metric_input().
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class AuditorMetricInput(Protocol):
    """Protocol defining the interface for metric input calculators.

    A metric input adds one per-row column, such as tp, that metrics aggregate.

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
    """True positive indicator: 1 where truth and prediction are both positive."""

    name: str = "tp"
    label: str = "TP"
    inputs: list[str] = ["_truth", "_binary_pred"]

    def data_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        data[self.name] = (
            (data["_truth"] == 1.0) & (data["_binary_pred"] == 1.0)
        ).astype(int)
        return data


class FalsePositives(AuditorMetricInput):
    """False positive indicator: 1 where truth is negative and prediction positive."""

    name: str = "fp"
    label: str = "FP"
    inputs: list[str] = ["_truth", "_binary_pred"]

    def data_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        data[self.name] = (
            (data["_truth"] == 0.0) & (data["_binary_pred"] == 1.0)
        ).astype(int)
        return data


class TrueNegatives(AuditorMetricInput):
    """True negative indicator: 1 where truth and prediction are both negative."""

    name: str = "tn"
    label: str = "TN"
    inputs: list[str] = ["_truth", "_binary_pred"]

    def data_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        data[self.name] = (
            (data["_truth"] == 0.0) & (data["_binary_pred"] == 0.0)
        ).astype(int)
        return data


class FalseNegatives(AuditorMetricInput):
    """False negative indicator: 1 where truth is positive and prediction negative."""

    name: str = "fn"
    label: str = "FN"
    inputs: list[str] = ["_truth", "_binary_pred"]

    def data_transform(self, data: pd.DataFrame) -> pd.DataFrame:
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
