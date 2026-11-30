"""add_intersection() definitions survive add_data() (decision D4)."""

import pandas as pd
import pytest

from model_auditor.metrics import Sensitivity
from tests.helpers import auditor


def _frame(sites, tiers):
    n = len(sites)
    return pd.DataFrame(
        {
            "y": [1, 0] * (n // 2),
            "s": [0.9, 0.1] * (n // 2),
            "site": sites,
            "tier": tiers,
        }
    )


def _auditor():
    a = auditor(
        _frame(["a", "a", "b", "b"], ["x", "y", "x", None]),
        features=["site"],
        metrics=[Sensitivity()],
    )
    a.add_intersection("site_tier", ["site", "tier"], label="Site x tier")
    return a


def test_add_data_rebuilds_intersections_from_the_new_rows():
    a = _auditor()
    new = _frame(["c", "c", "d", "d"], ["z", "z", None, "z"])
    a.add_data(new)
    a.add_outcome("y")
    values = a.data["site_tier"]
    assert values.iloc[[0, 1, 3]].tolist() == ['["c", "z"]', '["c", "z"]', '["d", "z"]']
    assert pd.isna(values.iloc[2])
    assert a.features["site_tier"].label == "Site x tier"
    result = a.evaluate_metrics("s", n_bootstraps=None)
    assert list(result.features["site_tier"].levels) == ['["c", "z"]', '["d", "z"]']
    assert "site_tier" not in new


def test_rebuild_replaces_a_stale_column_of_the_same_name():
    a = _auditor()
    a.add_data(a.data.assign(site="e"))
    assert set(a.data["site_tier"].dropna()) == {'["e", "x"]', '["e", "y"]'}


def test_missing_component_names_the_intersection_and_keeps_old_data():
    a = _auditor()
    before = a.data.copy()
    with pytest.raises(ValueError, match=r"intersection 'site_tier'.*\['tier'\]"):
        a.add_data(_frame(["c", "d"], ["z", "z"]).drop(columns="tier"))
    pd.testing.assert_frame_equal(a.data, before)
    assert a.outcome is not None


def test_replacing_the_feature_ends_the_rebuild():
    a = _auditor()
    a.add_feature("site_tier")
    new = _frame(["c", "d"], ["z", "z"]).drop(columns="tier")
    a.add_data(new.assign(site_tier=["p", "q"]))
    assert a.data["site_tier"].tolist() == ["p", "q"]


def test_unregistered_intersections_are_not_rebuilt():
    a = _auditor()
    del a.features["site_tier"]
    a.add_data(_frame(["c", "d"], ["z", "z"]).drop(columns="tier"))
    assert "site_tier" not in a.data
