"""An empty display label shows the name everywhere (R11)."""

import pandas as pd
import pytest

from model_auditor import Auditor
from model_auditor.metrics import Sensitivity
from model_auditor.plotting import HierarchyPlotter


def _auditor(label):
    a = Auditor(
        pd.DataFrame({"p": [0.9, 0.2, 0.7, 0.4], "y": [1, 0, 1, 0], "g": list("aabb")})
    )
    a.add_outcome("y")
    a.add_score("p", label=label, threshold=0.5)
    a.add_feature("g", label=label)
    a.set_metrics([Sensitivity()])
    return a


@pytest.mark.parametrize("label", [None, ""])
def test_results_use_the_name_for_a_missing_label(label):
    a = _auditor(label)
    metrics = a.evaluate_metrics("p", n_bootstraps=None)
    errors = a.evaluate_errors("p", n_bootstraps=None)
    assert metrics.label == "p" and errors.label == "p"
    assert metrics.features["g"].label == "g"
    assert errors.groups["tp"].features["g"].label == "g"


def test_score_distribution_plot_uses_the_name_for_an_empty_label():
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    fig, axes = _auditor("").plot_score_distributions("p")["g"]
    assert axes[-1].get_xlabel() == "p"
    assert fig._suptitle.get_text() == "g: p"
    plt.close(fig)


def test_hierarchy_plotter_uses_the_name_for_an_empty_label():
    plotter = HierarchyPlotter()
    plotter.set_score("risk", label="")
    assert plotter.score_label == "risk"
