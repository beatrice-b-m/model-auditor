"""Resampling work scales with levels, not with resamples or metrics."""

import numpy as np
import pandas as pd
import pytest

from model_auditor import InferenceConfig
from model_auditor.metrics import AUROC, FPR, Sensitivity
from tests.helpers import auditor as build_auditor

N_BOOTSTRAPS = 40


def make_auditor():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "y": rng.integers(0, 2, n),
            "new": rng.uniform(size=n),
            "ref": rng.uniform(size=n),
            "g": rng.choice(["a", "b"], n),
            "cluster": rng.integers(0, 30, n),
        }
    )
    metrics = [Sensitivity(), FPR(), AUROC()]
    return build_auditor(df, scores=["new", "ref"], features=["g"], metrics=metrics)


@pytest.fixture
def cluster_groupbys(monkeypatch):
    """Count DataFrame.groupby calls keyed on the cluster column."""
    calls = []
    original = pd.DataFrame.groupby

    def counting(self, by=None, *args, **kwargs):
        if isinstance(by, str) and by == "cluster":
            calls.append(len(self))
        return original(self, by, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "groupby", counting)
    return calls


CLUSTER = InferenceConfig(random_state=1, resampling="cluster", cluster="cluster")


def test_evaluate_metrics_groups_clusters_once_per_level(cluster_groupbys):
    make_auditor().evaluate_metrics("new", n_bootstraps=N_BOOTSTRAPS, inference=CLUSTER)
    # Overall plus two levels of g.
    assert len(cluster_groupbys) == 3


def test_compare_scores_groups_clusters_once_per_level(cluster_groupbys):
    make_auditor().compare_scores(
        "new", "ref", n_bootstraps=N_BOOTSTRAPS, inference=CLUSTER
    )
    assert len(cluster_groupbys) == 3


def test_compare_groups_groups_clusters_once_per_call(cluster_groupbys):
    make_auditor().compare_groups(
        "new", "g", "a", n_bootstraps=N_BOOTSTRAPS, inference=CLUSTER
    )
    assert len(cluster_groupbys) == 1


@pytest.fixture
def draws(monkeypatch):
    """Count resamples drawn by contrast evaluation."""
    from model_auditor import _evaluation

    calls = []
    original = _evaluation.make_index_sampler

    def counting(data, config):
        sample = original(data, config)

        def draw(rng):
            calls.append(len(data))
            return sample(rng)

        return draw

    monkeypatch.setattr(_evaluation, "make_index_sampler", counting)
    return calls


@pytest.mark.parametrize("n_metrics", [1, 3])
def test_compare_scores_draws_once_per_level_for_all_metrics(draws, n_metrics):
    auditor = make_auditor()
    auditor.set_metrics([Sensitivity(), FPR(), AUROC()][:n_metrics])
    auditor.compare_scores("new", "ref", n_bootstraps=N_BOOTSTRAPS, inference=CLUSTER)
    assert len(draws) == 3 * N_BOOTSTRAPS


@pytest.mark.parametrize("n_metrics", [1, 3])
def test_compare_groups_draws_once_per_call_for_all_levels(draws, n_metrics):
    rng = np.random.default_rng(2)
    auditor = make_auditor()
    auditor.data["g"] = rng.choice(["a", "b", "c", "d"], len(auditor.data))
    auditor.set_metrics([Sensitivity(), FPR(), AUROC()][:n_metrics])
    auditor.compare_groups(
        "new", "g", "a", n_bootstraps=N_BOOTSTRAPS, inference=CLUSTER
    )
    assert draws == [len(auditor.data)] * N_BOOTSTRAPS


@pytest.fixture
def error_draws(monkeypatch):
    """Count resamples drawn by error evaluation."""
    from model_auditor import _evaluation

    calls = []
    original = _evaluation.make_index_sampler

    def counting(data, config):
        sample = original(data, config)

        def draw(rng):
            calls.append(len(data))
            return sample(rng)

        return draw

    monkeypatch.setattr(_evaluation, "make_index_sampler", counting)
    return calls


def test_evaluate_errors_draws_once_per_feature_for_all_groups(error_draws):
    make_auditor().evaluate_errors("new", n_bootstraps=N_BOOTSTRAPS, inference=CLUSTER)
    # Only g resamples (overall has no "rest", so its OR is undefined), and
    # its draws are shared by TP, TN, FP and FN.
    assert len(error_draws) == N_BOOTSTRAPS


def test_evaluate_errors_groups_clusters_once_per_feature(cluster_groupbys):
    make_auditor().evaluate_errors("new", n_bootstraps=N_BOOTSTRAPS, inference=CLUSTER)
    assert len(cluster_groupbys) == 1


def test_evaluate_errors_shares_draws_across_features_with_same_rows(error_draws):
    auditor = make_auditor()
    rng = np.random.default_rng(3)
    auditor.data["h"] = rng.choice(["x", "y", "z"], len(auditor.data))
    auditor.add_feature("h")
    auditor.evaluate_errors("new", n_bootstraps=N_BOOTSTRAPS, inference=CLUSTER)
    assert error_draws == [len(auditor.data)] * N_BOOTSTRAPS


def test_evaluate_errors_draws_separately_for_features_with_other_rows(error_draws):
    auditor = make_auditor()
    rng = np.random.default_rng(3)
    h = rng.choice(["x", "y", "z"], len(auditor.data)).astype(object)
    h[:10] = None
    auditor.data["h"] = h
    auditor.add_feature("h")
    auditor.evaluate_errors("new", n_bootstraps=N_BOOTSTRAPS, inference=CLUSTER)
    n = len(auditor.data)
    assert sorted(error_draws) == [n - 10] * N_BOOTSTRAPS + [n] * N_BOOTSTRAPS
    error_draws.clear()
    auditor.evaluate_errors(
        "new",
        n_bootstraps=N_BOOTSTRAPS,
        inference=InferenceConfig(
            random_state=1, resampling="cluster", cluster="cluster", missing="include"
        ),
    )
    assert error_draws == [n] * N_BOOTSTRAPS
