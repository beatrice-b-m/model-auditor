"""Seeded bootstrap results must not change under resampling refactors.

Each snapshot key is its own test, so a failure names the evaluation that
changed and lists the differing leaves. To see every change at once, run
``python -m validation.bootstrap_snapshot --diff``.
"""

import json

import pytest

from validation.bootstrap_snapshot import SNAPSHOT_PATH, build_snapshot, diff_snapshot

EXPECTED = json.loads(SNAPSHOT_PATH.read_text())


@pytest.fixture(scope="module")
def actual():
    return json.loads(json.dumps(build_snapshot()))


def test_snapshot_has_the_same_keys(actual):
    assert sorted(actual) == sorted(EXPECTED)


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_seeded_results_match_snapshot(actual, key):
    assert key in actual, f"{key} is no longer produced"
    changes = diff_snapshot(EXPECTED[key], actual[key], key)
    assert not changes, "\n".join(changes[:20])


def test_diff_names_changed_leaves():
    expected = {"a": {"x": {"float": (0.5).hex()}, "y": [1, 2]}, "b": 1}
    actual = {"a": {"x": {"float": (0.25).hex()}, "y": [1, 3]}, "c": 2}
    assert diff_snapshot(expected, actual) == [
        "a/x: 0.5 -> 0.25",
        "a/y[1]: 2 -> 3",
        "b: 1 -> <missing>",
        "c: <missing> -> 2",
    ]
