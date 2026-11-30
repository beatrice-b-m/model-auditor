"""set_metrics() rejects malformed metrics before any evaluation runs."""

import pytest

from model_auditor import Auditor
from model_auditor.metrics import Sensitivity


class _Metric:
    name = "custom"
    label = "Custom"
    inputs = ["tp"]
    ci_eligible = True

    def data_call(self, data):
        return float(data["tp"].mean())


def test_valid_custom_metric_is_accepted():
    auditor = Auditor()
    auditor.set_metrics([_Metric(), Sensitivity()])
    assert [m.name for m in auditor.metrics] == ["custom", "sensitivity"]


def test_metric_class_is_rejected_with_a_hint():
    with pytest.raises(ValueError, match=r"is a class; pass an instance such as"):
        Auditor().set_metrics([Sensitivity])  # type: ignore[list-item]


@pytest.mark.parametrize(
    ("attributes", "message"),
    [
        ({"name": ""}, "name must be a nonempty string"),
        ({"name": 3}, "name must be a nonempty string"),
        ({"label": None}, "label must be a string"),
        ({"inputs": "tp"}, "inputs must be a list"),
        ({"inputs": [1]}, "inputs must be a list"),
        ({"ci_eligible": None}, "ci_eligible must be True or False"),
        ({"ci_eligible": "yes"}, "ci_eligible must be True or False"),
        ({"data_call": None}, "needs a callable data_call"),
        ({"scale": 0}, "scale must be a finite positive number"),
        ({"binomial_columns": "tp"}, "binomial_columns must name two columns"),
        ({"binomial_columns": ("tp",)}, "binomial_columns must name two columns"),
        ({"binomial_columns": 5}, "binomial_columns must name two columns"),
        ({"binomial_indicator": 1}, "binomial_indicator must name a column"),
    ],
)
def test_malformed_metric_fails_at_set_metrics(attributes, message):
    metric = _Metric()
    for key, value in attributes.items():
        setattr(metric, key, value)
    with pytest.raises(ValueError, match=message):
        Auditor().set_metrics([metric])


def test_missing_ci_eligible_fails_at_construction():
    class NoFlag:
        name = "noflag"
        label = "No flag"
        inputs = ["tp"]

        def data_call(self, data):
            return 0.0

    with pytest.raises(ValueError, match="ci_eligible must be True or False"):
        Auditor(metrics=[NoFlag()])  # type: ignore[list-item]


def test_rejected_metrics_leave_the_configuration_unchanged():
    auditor = Auditor(metrics=[Sensitivity()])
    bad = _Metric()
    bad.scale = -1.0
    with pytest.raises(ValueError):
        auditor.set_metrics([bad])
    assert [m.name for m in auditor.metrics] == ["sensitivity"]
