"""Hierarchy compilation and optional Matplotlib rendering.

HierarchyPlotter compiles node arrays without importing plotting libraries;
Hierarchy, HLevel and HItem configure its levels and PlotterData holds its
output. For figures, use Auditor.plot_score_distributions() or
ScoreEvaluation.plot_metric_intervals(). The equivalent callable renderers live
in the distributions and intervals submodules and accept the owning object as
their first argument. They create figures without showing or closing them."""

from model_auditor.plotting.plotters import HierarchyPlotter
from model_auditor.plotting.schemas import Hierarchy, HItem, HLevel, PlotterData

__all__ = ["Hierarchy", "HierarchyPlotter", "HItem", "HLevel", "PlotterData"]
