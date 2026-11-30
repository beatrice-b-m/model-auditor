"""Progress flags on long analyses and set_threshold() (D11)."""

import warnings

import pytest

from model_auditor import InferenceConfig
from model_auditor.metrics import Sensitivity
from model_auditor.schemas import ConditionalThreshold
from tests.helpers import auditor
from tests.test_metric_scale import make_data

CALLS = {
    "evaluate_metrics": lambda a, **kw: a.evaluate_metrics("s", n_bootstraps=5, **kw),
    # IID auto error intervals are analytic; bootstrap makes them resample.
    "evaluate_errors": lambda a, **kw: a.evaluate_errors(
        "s", n_bootstraps=5, inference=InferenceConfig(method="bootstrap"), **kw
    ),
    "evaluate_calibration": lambda a, **kw: a.evaluate_calibration(
        "s", n_bootstraps=5, **kw
    ),
    "compare_scores": lambda a, **kw: a.compare_scores("s", "r", n_bootstraps=5, **kw),
    "compare_groups": lambda a, **kw: a.compare_groups(
        "s", "g", "a", n_bootstraps=5, **kw
    ),
}


def _auditor():
    return auditor(
        make_data(n=80), scores=["s", "r"], features=["g"], metrics=[Sensitivity()]
    )


@pytest.mark.parametrize("method", list(CALLS))
def test_progress_false_writes_nothing(method, capsys):
    CALLS[method](_auditor(), progress=False)
    captured = capsys.readouterr()
    assert captured.err == "" and captured.out == ""


@pytest.mark.parametrize("method", list(CALLS))
def test_progress_defaults_to_a_bar(method, capsys):
    CALLS[method](_auditor())
    err = capsys.readouterr().err
    assert "Features" in err or "Resamples" in err


def test_progress_does_not_change_results():
    quiet = CALLS["compare_groups"](_auditor(), progress=False)
    loud = CALLS["compare_groups"](_auditor())
    assert quiet.to_numeric_dataframe().equals(loud.to_numeric_dataframe())


def test_set_threshold_keeps_the_label():
    a = _auditor()
    a.add_score("s", label="Risk", threshold=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a.set_threshold("s", a.optimize_score_threshold("s"))
    assert a.scores["s"].label == "Risk"
    assert a.scores["s"].threshold != 0.5
    conditional = ConditionalThreshold("g", {"a": 0.4, "b": 0.5, "c": 0.6})
    a.set_threshold("s", conditional)
    assert a.scores["s"].threshold is conditional
    a.set_threshold("s", None)
    assert a.scores["s"].threshold is None and a.scores["s"].label == "Risk"


def test_set_threshold_rejects_an_unregistered_score():
    with pytest.raises(ValueError, match="Score 'missing' not found"):
        _auditor().set_threshold("missing", 0.5)
