"""User-facing documentation, examples and explicit forwarding contracts."""

import ast
import doctest
import importlib
import inspect
import pydoc
import re
import subprocess
import sys
from pathlib import Path
from typing import get_type_hints

import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from model_auditor import Auditor, InferenceConfig
from model_auditor.plotting.distributions import plot_score_distributions
from model_auditor.plotting.intervals import plot_metric_intervals
from model_auditor.schemas import ScoreEvaluation

# Deliberately enumerate supported modules; imported helpers are not new exports.
MODULES = (
    "model_auditor",
    "model_auditor.core",
    "model_auditor.schemas",
    "model_auditor.metrics",
    "model_auditor.error_metrics",
    "model_auditor.metric_inputs",
    "model_auditor.utils",
    "model_auditor.plotting",
    "model_auditor.plotting.schemas",
    "model_auditor.plotting.plotters",
    "model_auditor.plotting.distributions",
    "model_auditor.plotting.intervals",
)


def public_nodes(tree, owner):
    """Yield public classes and functions with their runtime objects."""
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and (
            not node.name.startswith("_") or node.name == "__init__"
        ):
            obj = getattr(owner, node.name)
            yield node, obj
            if isinstance(node, ast.ClassDef):
                yield from public_nodes(node, obj)


@pytest.mark.parametrize("name", MODULES)
def test_public_callables_document_parameters_and_annotations(name):
    module = importlib.import_module(name)
    tree = ast.parse(Path(module.__file__).read_text())
    for node, obj in public_nodes(tree, module):
        if isinstance(node, ast.ClassDef):
            assert ast.get_docstring(node), f"{name}.{node.name} needs a docstring"
            continue
        # inspect.getdoc follows the class hierarchy, so an override that keeps
        # the protocol's behavior may omit its docstring and inherit the parent's.
        description = inspect.getdoc(obj)
        assert description, f"{name}.{node.name} needs a docstring"
        assert node.returns is not None, f"{name}.{node.name} return annotation"
        args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        for arg in args:
            if arg.arg in {"self", "cls"}:
                continue
            assert arg.annotation is not None, f"{name}.{node.name}.{arg.arg} type"
            assert re.search(
                rf"^\s+{arg.arg}(?:\s+\([^)]*\))?:", description, re.MULTILINE
            ), f"{name}.{node.name}.{arg.arg} parameter help"


@pytest.mark.parametrize("name", MODULES)
def test_inline_examples_execute(name):
    module = importlib.import_module(name)
    failures, _ = doctest.testmod(module, optionflags=doctest.ELLIPSIS)
    assert failures == 0


@pytest.mark.parametrize(
    "method, renderer",
    [
        (Auditor.plot_score_distributions, plot_score_distributions),
        (ScoreEvaluation.plot_metric_intervals, plot_metric_intervals),
    ],
)
def test_forwarded_plot_arguments_are_discoverable(method, renderer):
    public = inspect.signature(method)
    implementation = inspect.signature(renderer)
    # First argument is self on the method and an explicit owner on the renderer.
    # Optional plotting types are imported only for checking these annotations.
    namespace = {
        "Auditor": Auditor,
        "ScoreEvaluation": ScoreEvaluation,
        "Figure": Figure,
        "Axes": Axes,
    }

    def resolved_parameters(function, signature):
        hints = get_type_hints(function, globalns={**function.__globals__, **namespace})
        return [
            p.replace(annotation=hints[p.name])
            for p in list(signature.parameters.values())[1:]
        ]

    assert resolved_parameters(method, public) == resolved_parameters(
        renderer, implementation
    )
    assert all(
        parameter.kind != inspect.Parameter.VAR_KEYWORD
        for parameter in public.parameters.values()
    )
    # The public method holds the full docstring; the renderer points to it.
    assert method.__qualname__ in inspect.getdoc(renderer)


# Field docstrings longer than one line. Later PRs trim each to one line (the
# full text belongs in the class Args or Attributes section) and remove its
# entry here; do not add new entries. LevelMetric.interval's one-liner must keep
# "pointwise bounds", which validation/typing/editor_workflows.py asserts.
_MULTILINE_FIELD_DOCSTRINGS_PENDING_TRIM = frozenset(
    {
        "model_auditor.schemas.InferenceConfig.method",
        "model_auditor.schemas.InferenceConfig.rate_interval",
        "model_auditor.schemas.InferenceConfig.resampling",
        "model_auditor.schemas.InferenceConfig.cluster",
        "model_auditor.schemas.InferenceConfig.random_state",
        "model_auditor.schemas.InferenceConfig.missing",
        "model_auditor.schemas.InferenceConfig.min_valid_fraction",
        "model_auditor.schemas.InferenceConfig.min_resamples",
        "model_auditor.schemas.HypothesisTestResult.one_sided_bound",
        "model_auditor.schemas.LevelMetric.interval",
        "model_auditor.schemas.LevelMetric.status",
        "model_auditor.schemas.LevelMetric.interval_status",
        "model_auditor.schemas.LevelMetric.interval_method",
        "model_auditor.schemas.LevelMetric.requested_resamples",
        "model_auditor.schemas.LevelMetric.direction",
        "model_auditor.schemas.LevelEvaluation.support",
        "model_auditor.schemas.FeatureEvaluation.levels",
        "model_auditor.schemas.ScoreEvaluation.features",
        "model_auditor.schemas.ScoreEvaluation.metadata",
        "model_auditor.schemas.ConditionalThreshold.levels",
        "model_auditor.schemas.ConditionalThreshold.default",
        "model_auditor.schemas.AuditorScore.threshold",
        "model_auditor.schemas.AuditorOutcome.mapping",
        "model_auditor.schemas.ErrorEvaluation.groups",
        "model_auditor.schemas.ErrorEvaluation.support_data",
        "model_auditor.schemas.CalibrationEvaluation.bins",
        "model_auditor.schemas.CalibrationEvaluation.summary",
        "model_auditor.plotting.schemas.PlotterData.labels",
        "model_auditor.plotting.schemas.PlotterData.ids",
        "model_auditor.plotting.schemas.PlotterData.colors",
        "model_auditor.plotting.schemas.HItem.query",
        "model_auditor.plotting.schemas.HLevel.items",
        "model_auditor.plotting.schemas.Hierarchy.levels",
    }
)


def documented_names(docstring):
    """Return the names listed in Google-style Args or Attributes sections."""
    names = set()
    sections = re.finditer(
        r"^(?:Args|Attributes):\n((?:[ \t]+\S.*\n|[ \t]*\n)*)", docstring + "\n", re.M
    )
    for section in sections:
        names.update(re.findall(r"^ {4}(\w+)(?: \([^)]*\))?:", section[1], re.M))
    return names


@pytest.mark.parametrize(
    "module_name", ["model_auditor.schemas", "model_auditor.plotting.schemas"]
)
def test_dataclass_fields_have_source_hover_documentation(module_name):
    module = importlib.import_module(module_name)
    tree = ast.parse(Path(module.__file__).read_text())
    multiline = set()
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef):
            continue
        listed = documented_names(ast.get_docstring(cls) or "")
        for index, field in enumerate(cls.body):
            if not isinstance(field, ast.AnnAssign):
                continue
            qualname = f"{module_name}.{cls.name}.{field.target.id}"
            assert field.target.id in listed, f"{qualname} not in class Args"
            following = cls.body[index + 1]
            assert isinstance(following, ast.Expr)
            assert isinstance(following.value, ast.Constant)
            assert isinstance(following.value.value, str)
            assert following.value.value.strip(), qualname
            if len(following.value.value.strip().splitlines()) > 1:
                multiline.add(qualname)
    pending = {
        name
        for name in _MULTILINE_FIELD_DOCSTRINGS_PENDING_TRIM
        if name.rsplit(".", 2)[0] == module_name
    }
    assert multiline <= pending, f"trim to one line: {sorted(multiline - pending)}"
    assert pending <= multiline, f"drop from allowlist: {sorted(pending - multiline)}"


def test_help_and_exports_work_without_loading_optional_renderers():
    assert "min_valid_fraction" in pydoc.render_doc(InferenceConfig)
    assert "n_bootstraps" in pydoc.render_doc(Auditor.evaluate_metrics)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, model_auditor; "
            "assert model_auditor.__all__ == ['Auditor', 'InferenceConfig']; "
            "assert not any(name.split('.')[0] in {'matplotlib', 'plotly', 'jinja2'} "
            "for name in sys.modules)",
        ],
        check=True,
    )
