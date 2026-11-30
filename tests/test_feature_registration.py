"""add_feature() and compare_groups() reject or accept names up front (D5)."""

import pandas as pd
import pytest

from model_auditor import Auditor
from model_auditor.metrics import Sensitivity
from model_auditor.schemas import AuditorFeature
from tests.helpers import auditor


class _Flag:
    name = "flag"
    label = "Flag"
    inputs = ["_binary_pred"]

    def data_transform(self, data):
        data[self.name] = data["_binary_pred"]
        return data


def _data():
    return pd.DataFrame(
        {
            "y": [1, 0, 1, 0, 1, 0],
            "s": [0.9, 0.2, 0.8, 0.6, 0.3, 0.1],
            "site": [1, 1, 2, 2, 3, 3],
            "__reference_score": 0.0,
            "flag": 0,
        }
    )


@pytest.mark.parametrize("name", ["__reference_score", "__reference_anything", "tp"])
def test_reserved_feature_names_are_rejected(name):
    with pytest.raises(ValueError, match="is reserved for evaluation columns"):
        Auditor(_data()).add_feature(name)


def test_registered_input_name_is_rejected():
    a = Auditor(_data().drop(columns="flag"))
    a.register_metric_input(_Flag())
    a.data["flag"] = 0
    with pytest.raises(ValueError, match="matches a registered metric input"):
        a.add_feature("flag")


def test_missing_column_is_rejected_when_data_is_loaded():
    with pytest.raises(ValueError, match="Feature column 'region' not found"):
        Auditor(_data()).add_feature("region")
    with pytest.raises(ValueError, match="Feature column 'region' not found"):
        Auditor(_data(), features=[AuditorFeature("region")])


def test_feature_registered_before_data_is_checked_at_evaluation():
    a = Auditor()
    a.add_feature("region")
    a.add_data(_data())
    a.add_outcome("y")
    a.add_score("s", threshold=0.5)
    a.set_metrics([Sensitivity()])
    with pytest.raises(ValueError, match="columns not found.*region"):
        a.evaluate_metrics("s", n_bootstraps=None)


@pytest.mark.parametrize("reference", [1, "1"])
def test_compare_groups_accepts_raw_or_label_reference(reference):
    a = auditor(_data(), features=["site"], metrics=[Sensitivity()])
    result = a.compare_groups("s", "site", reference, n_bootstraps=None)
    assert result.metadata["reference_level"] == "1"
    assert list(result.features["site"].levels) == ["2", "3"]


def test_compare_groups_still_rejects_an_absent_reference():
    a = auditor(_data(), features=["site"], metrics=[Sensitivity()])
    with pytest.raises(ValueError, match="Reference must be an observed"):
        a.compare_groups("s", "site", 9, n_bootstraps=None)


@pytest.mark.parametrize("reference", [1, 1.0, "1.0"])
def test_compare_groups_matches_an_int_reference_on_a_float_column(reference):
    data = _data().assign(site=lambda df: df["site"].astype(float))
    a = auditor(data, features=["site"], metrics=[Sensitivity()])
    result = a.compare_groups("s", "site", reference, n_bootstraps=None, progress=False)
    assert result.metadata["reference_level"] == "1.0"
