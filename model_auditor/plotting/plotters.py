"""Hierarchical plotter for visualizing stratified data.

This module provides the HierarchyPlotter class for creating hierarchical
visualizations (suitable for sunburst or treemap charts) from stratified
data.
"""

import warnings
from typing import Callable, Optional, Union

import pandas as pd

from model_auditor._evaluation import label_or_name
from model_auditor.plotting.schemas import Hierarchy, HItem, HLevel, PlotterData

Aggregator = Union[str, Callable[[pd.DataFrame], float]]


class HierarchyPlotter:
    """Compile parallel node arrays for sunburst or treemap visualizations.

    Attributes:
        features: Hierarchy configuration or None before set_features().
        data: Source DataFrame or None. set_data() retains a reference; compile()
            copies it, so caller edits before compilation are visible.
        aggregator: pandas score-Series aggregation name or callable receiving a
            whole group DataFrame and returning a scalar; default "median".
        score_column: Optional score column name. Without it, colors are None and
            compile warns.
        score_label: Color-scale title for compiled output; set_score() defaults it
            to the column name.

    Notes:
        This compiler creates no figure and does not require Plotly or Matplotlib.
        Supplied callbacks should not modify their data. Hierarchy configurations
        are shared by reference; node arrays are new on every compile().

    Example:
        >>> import pandas as pd
        >>> from model_auditor.plotting import HierarchyPlotter
        >>> plotter = HierarchyPlotter()
        >>> plotter.set_data(pd.DataFrame({"region": ["N", "S"], "risk": [0.2, 0.8]}))
        >>> plotter.set_features(["region"])
        >>> plotter.set_score("risk")
        >>> plotter.compile("All").values
        [2, 1, 1]"""

    def __init__(self) -> None:
        """Initialize the HierarchyPlotter with default settings."""
        self.features: Optional[Hierarchy] = None
        self.data: Optional[pd.DataFrame] = None
        self.aggregator: Aggregator = "median"

        self.score_column: Optional[str] = None
        self.score_label: Optional[str] = None

    def set_data(self, data: pd.DataFrame) -> None:
        """Retain the source DataFrame by reference for later compilation.

        Args:
            data: Source rows. Edits made before compile() are visible to the plotter.
                Compilation uses a pandas copy and does not add columns to this frame."""
        self.data = data

    def set_features(self, features: Union[Hierarchy, list[str]]) -> None:
        """Replace the ordered hierarchy used for compilation.

        Args:
            features: List of column names, converted to one item per level, or a
                Hierarchy object retained by reference. An empty hierarchy yields
                only the container node.

        Raises:
            ValueError: features is neither a list nor a Hierarchy."""
        # flat hierarchy
        if isinstance(features, list):
            self.features: Hierarchy = Hierarchy()
            for feature in features:
                self.features.levels.append(HLevel([HItem(name=feature)]))
        # complex/custom hierarchy
        elif isinstance(features, Hierarchy):
            self.features = features
        else:
            raise ValueError(
                "unrecognized type for features, please pass a list of strings or a predefined Hierarchy() object"
            )

    def set_aggregator(self, method: Aggregator) -> None:
        """Set the scalar statistic used for node colors; initial default is "median".

        Args:
            method: pandas Series aggregation name such as "mean", "median" or "size",
                or a callable receiving the whole group DataFrame (including all source
                columns) and returning a numeric scalar. Called for root and child nodes.
                Missing-score behavior follows pandas or the callable. Validation and
                callback exceptions occur at compile time; no copy of method is made."""
        self.aggregator = method

    def set_score(self, name: str, label: Optional[str] = None) -> None:
        """Set the score column aggregated into node colors.

        Args:
            name: Score column name.
            label: Color-scale title stored on PlotterData.color_label; None
                (default) or "" uses name."""
        self.score_column = name
        self.score_label = label_or_name(label, name)

    def compile(self, container: str) -> PlotterData:
        """Compile root-first node arrays without creating or displaying a figure.

        Args:
            container: Root label and ID; descendant IDs join it to level values with
                "$". Choose labels without ambiguous "$" paths to avoid ID collisions.

        Returns:
            New PlotterData with parallel arrays in depth-first order. Values are row
            counts; colors use the configured aggregation, or None without a score.
            color_label holds the set_score() label, or None without a score.
            pandas group ordering applies, including unobserved categorical nodes.
            Null single-feature levels are omitted; composite items stringify values
            joined by " & ", including missing components. Root counts include all rows.

        Raises:
            ValueError: Data or features have not been configured, or pandas rejects
                a query/aggregation. Callback exceptions propagate.
            KeyError: A referenced data column is absent.

        Notes:
            Emits UserWarning if no score is set. An empty hierarchy returns the root.
            Copies the source DataFrame; no source columns are changed. HItem queries
            choose whether an item applies to an entire branch, rather than filtering
            rows. This is a visualization hierarchy, not Auditor subgroup evaluation."""
        if self.features is None:
            raise ValueError("Please set features with .set_features() first")
        if self.data is None:
            raise ValueError("Please set data with .set_data() first")
        return _compile_hierarchy(
            data=self.data,
            hierarchy=self.features,
            container=container,
            score_column=self.score_column,
            aggregator=self.aggregator,
            score_label=self.score_label,
        )


def _compile_hierarchy(
    data: pd.DataFrame,
    hierarchy: Hierarchy,
    container: str,
    score_column: Optional[str],
    aggregator: Aggregator,
    score_label: Optional[str] = None,
) -> PlotterData:
    """Compile node arrays; see HierarchyPlotter.compile for the contract.

    Args:
        data: Source rows; copied, never modified.
        hierarchy: Levels to walk, root to leaf.
        container: Root label and ID.
        score_column: Column aggregated into colors, or None for no colors.
        aggregator: pandas aggregation name or whole-group callable.
        score_label: Color-scale title; defaults to score_column."""
    if score_column is None:
        warnings.warn("No score specified. Color values will not be computed.")

    def color(group: pd.DataFrame) -> Optional[float]:
        if score_column is None:
            return None
        if isinstance(aggregator, str):
            return float(group[score_column].agg(aggregator))
        return aggregator(group)

    def record(datasource: pd.DataFrame, parent_id: str, idx: int) -> None:
        if idx >= len(hierarchy.levels):
            return
        # An item applies to a branch only if its query holds for every row.
        items = [
            item
            for item in hierarchy.levels[idx].items
            if item.query is None or all(datasource.eval(item.query).tolist())
        ]
        if not items:
            return
        if len(items) == 1:
            keys: pd.Series = datasource[items[0].name]
        else:
            # A Series key, not a column, so caller columns are never shadowed.
            keys = datasource[[item.name for item in items]].apply(
                lambda row: " & ".join(map(str, row.values)), axis=1
            )

        grouped = datasource.groupby(keys, observed=False)
        counts = grouped.size()
        if score_column is None:
            colors = dict.fromkeys(counts.index)
        elif isinstance(aggregator, str):
            colors = grouped[score_column].agg(aggregator).to_dict()
        else:
            # Custom aggregators receive the whole group frame.
            colors = {key: aggregator(group) for key, group in grouped}

        for level, count in counts.to_dict().items():
            node_id = f"{parent_id}${level}"
            result.add(
                label=level,
                node_id=node_id,
                parent=parent_id,
                value=count,
                color=colors[level],
            )
            record(datasource.loc[keys == level, :], node_id, idx + 1)

    datasource = data.copy()
    result = PlotterData()
    if score_column is not None:
        result.color_label = label_or_name(score_label, score_column)
    result.add(
        label=container,
        node_id=container,
        parent="",
        value=len(datasource),
        color=color(datasource),
    )
    record(datasource, container, 0)
    return result
