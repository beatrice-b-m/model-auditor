"""Integration coverage for hierarchy compilation and custom aggregators."""

import pandas as pd
import pytest

from model_auditor.plotting import HierarchyPlotter
from model_auditor.plotting.schemas import Hierarchy, HItem, HLevel


def test_hierarchy_counts_colors_and_parent_links():
    data = pd.DataFrame(
        {
            "region": ["N", "N", "S", "S"],
            "group": ["A", "B", "A", "A"],
            "score": [0.2, 0.4, 0.6, 0.8],
        }
    )
    plotter = HierarchyPlotter()
    plotter.set_data(data)
    plotter.set_features(["region", "group"])
    plotter.set_score("score")
    plotter.set_aggregator("mean")
    result = plotter.compile("All")
    assert result.ids == ["All", "All$N", "All$N$A", "All$N$B", "All$S", "All$S$A"]
    assert result.values == [4, 2, 1, 1, 2, 2]
    assert result.parents == ["", "All", "All$N", "All$N", "All", "All$S"]
    assert result.colors == pytest.approx([0.5, 0.3, 0.2, 0.4, 0.7, 0.7])


def test_custom_aggregator_receives_whole_dataframe():
    plotter = HierarchyPlotter()
    plotter.set_data(pd.DataFrame({"group": ["A", "A", "B"], "score": [0.1, 0.2, 0.3]}))
    plotter.set_features(["group"])
    plotter.set_score("score")
    plotter.set_aggregator(lambda group: group["score"].sum() / len(group))
    assert plotter.compile("All").colors == pytest.approx([0.2, 0.15, 0.3])


def test_empty_hierarchy_returns_root():
    plotter = HierarchyPlotter()
    plotter.set_data(pd.DataFrame({"score": [0.1, 0.2]}))
    plotter.set_features([])
    plotter.set_score("score")
    plotter.set_aggregator("size")
    result = plotter.compile("All")
    assert result.ids == ["All"]
    assert result.colors == [2.0]


def test_composite_hierarchy_preserves_caller_data():
    data = pd.DataFrame({"a": ["A", "A"], "b": ["B", "C"]})
    before = data.copy(deep=True)
    plotter = HierarchyPlotter()
    plotter.set_data(data)
    plotter.set_features(Hierarchy([HLevel([HItem("a"), HItem("b")])]))
    with pytest.warns(UserWarning, match="No score"):
        result = plotter.compile("All")
    assert result.labels == ["All", "A & B", "A & C"]
    pd.testing.assert_frame_equal(data, before)


def test_composite_level_does_not_overwrite_a_caller_column_named_temp_feature():
    # A composite level used to be written into a "_temp_feature" column, which
    # replaced a caller column of that name for every deeper level.
    data = pd.DataFrame(
        {
            "a": ["A", "A", "A"],
            "b": ["B", "B", "C"],
            "_temp_feature": ["x", "y", "y"],
            "score": [1.0, 2.0, 3.0],
        }
    )
    plotter = HierarchyPlotter()
    plotter.set_data(data)
    plotter.set_features(
        Hierarchy([HLevel([HItem("a"), HItem("b")]), HLevel([HItem("_temp_feature")])])
    )
    plotter.set_score("score")
    plotter.set_aggregator(lambda group: list(group.columns) == list(data.columns))
    result = plotter.compile("All")
    assert result.ids == [
        "All",
        "All$A & B",
        "All$A & B$x",
        "All$A & B$y",
        "All$A & C",
        "All$A & C$y",
    ]
    assert result.values == [3, 2, 1, 1, 1, 1]
    # Custom aggregators see only the caller's columns.
    assert all(result.colors)


def test_composite_level_stringifies_missing_components():
    data = pd.DataFrame(
        {"a": ["A", "A", "A"], "b": ["x", None, None], "score": [1.0, 2.0, 3.0]}
    )
    plotter = HierarchyPlotter()
    plotter.set_data(data)
    plotter.set_features(Hierarchy([HLevel([HItem("a"), HItem("b")])]))
    plotter.set_score("score")
    result = plotter.compile("All")
    # Missing components stringify (as "nan" or "None", by dtype) instead of raising.
    assert result.labels[2] == "A & x"
    assert result.labels[1] in ("A & nan", "A & None")
    assert result.values == [3, 2, 1]


def test_hierarchy_types_are_exported_with_the_plotter():
    import model_auditor.plotting as plotting
    import model_auditor.plotting.schemas as schemas

    for name in ("Hierarchy", "HLevel", "HItem", "PlotterData"):
        assert getattr(plotting, name) is getattr(schemas, name)


def test_score_label_reaches_the_compiled_output():
    plotter = HierarchyPlotter()
    plotter.set_data(pd.DataFrame({"group": ["A", "B"], "score": [0.1, 0.3]}))
    plotter.set_features(["group"])
    with pytest.warns(UserWarning, match="No score"):
        assert plotter.compile("All").color_label is None
    plotter.set_score("score")
    assert plotter.compile("All").color_label == "score"
    plotter.set_score("score", label="Risk score")
    assert plotter.compile("All").color_label == "Risk score"
