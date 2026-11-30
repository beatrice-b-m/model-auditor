"""Seeded bootstrap-output snapshot guarding resampling refactors.

The snapshot records every interval, resample count, status and hypothesis field
for a fixed grid of evaluations. Performance work on the bootstrap loops must
leave it unchanged. Regenerate it only when results change on purpose:

    python -m validation.bootstrap_snapshot

Before regenerating, list the leaves that would change (exit status 1 if any):

    python -m validation.bootstrap_snapshot --diff
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import fields, is_dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from model_auditor import Auditor, InferenceConfig
from model_auditor.metrics import (
    AUROC,
    FPR,
    Precision,
    Sensitivity,
    Specificity,
    nTP,
)

SNAPSHOT_PATH = (
    Path(__file__).resolve().parent.parent
    / "tests"
    / "data"
    / "bootstrap_snapshot.json"
)
N_BOOTSTRAPS = 30
# Low enough to keep the test fast; min_resamples is lowered to match.
_BASE = {"random_state": 3, "min_resamples": 20}


def snapshot_data(n: int = 240, seed: int = 7) -> pd.DataFrame:
    """Synthetic cohort with edge cases for every resampling path.

    Level "s4" of ``site`` has only negatives (undefined sensitivity) and level
    "s3" sits in a single cluster. ``tier`` is categorical with an unobserved
    category.
    """
    rng = np.random.default_rng(seed)
    site = rng.choice(["s1", "s2", "s3", "s4"], n, p=[0.4, 0.3, 0.15, 0.15])
    y = rng.integers(0, 2, n)
    y[site == "s4"] = 0
    new = np.clip(0.35 * y + rng.uniform(size=n) * 0.7, 0, 1)
    ref = np.clip(0.3 * y + rng.uniform(size=n) * 0.7, 0, 1)
    cluster = rng.integers(0, 60, n)
    cluster[site == "s3"] = 999
    tier = pd.Categorical(
        rng.choice(["low", "high"], n), categories=["low", "mid", "high"]
    )
    return pd.DataFrame(
        {
            "y": y,
            "new": new,
            "new_copy": new.copy(),
            "ref": ref,
            "site": site,
            "tier": tier,
            "cluster": cluster,
            "cluster_str": np.char.add("c", cluster.astype(str)),
        }
    )


def snapshot_auditor() -> Auditor:
    auditor = Auditor(
        data=snapshot_data(),
        metrics=[Sensitivity(), Specificity(), FPR(), Precision(), AUROC(), nTP()],
    )
    auditor.add_outcome("y")
    for score in ("new", "new_copy", "ref"):
        auditor.add_score(score, threshold=0.5)
    auditor.add_feature("site")
    auditor.add_feature("tier")
    return auditor


def missing_auditor() -> Auditor:
    """Snapshot cohort plus features with missing values.

    ``region`` is a string feature and ``band`` a categorical one; both have
    missing rows in different places, so each feature keeps different rows.
    """
    data = snapshot_data()
    rng = np.random.default_rng(11)
    region = rng.choice(["north", "south", "east"], len(data)).astype(object)
    region[rng.uniform(size=len(data)) < 0.15] = None
    band = pd.Categorical(rng.choice(["a", "b"], len(data)), categories=["a", "b", "c"])
    band[rng.uniform(size=len(data)) < 0.1] = np.nan
    data["region"] = region
    data["band"] = band
    auditor = Auditor(data=data, metrics=[Sensitivity(), FPR()])
    auditor.add_outcome("y")
    auditor.add_score("new", threshold=0.5)
    auditor.add_feature("site")
    auditor.add_feature("region")
    auditor.add_feature("band")
    return auditor


CONFIGS = {
    "iid": InferenceConfig(**_BASE),
    "iid_bootstrap": InferenceConfig(**_BASE, method="bootstrap"),
    "stratified": InferenceConfig(**_BASE, resampling="stratified"),
    "cluster": InferenceConfig(**_BASE, resampling="cluster", cluster="cluster"),
    "cluster_str": InferenceConfig(
        **_BASE, resampling="cluster", cluster="cluster_str"
    ),
}

# Hypothesis tests and the identical-model case run on these configs only.
TESTED_CONFIGS = ("iid", "cluster")

TESTS = {
    "none": {},
    "noninferiority": {
        "test": "noninferiority",
        "test_metrics": ["sensitivity", "specificity", "fpr", "auroc"],
        "margin": 0.1,
        "alpha": 0.05,
    },
    "superiority": {
        "test": "superiority",
        "test_metrics": ["sensitivity", "fpr"],
        "alpha": 0.05,
    },
    "equivalence": {
        "test": "equivalence",
        "test_metrics": ["specificity", "precision"],
        "margin": 0.15,
        "alpha": 0.05,
    },
}


def _encode(value):
    """JSON-safe, bit-exact encoding of result values."""
    if is_dataclass(value):
        return {f.name: _encode(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {str(k): _encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return {"float": value.hex() if math.isfinite(value) else repr(value)}
    return value


def _round(encoded, digits: int = 12):
    """Replace exact float encodings with ``digits`` significant digits."""
    if isinstance(encoded, dict):
        if set(encoded) == {"float"}:
            raw = encoded["float"]
            if raw.startswith(("0x", "-0x")):
                return {"float": f"{float.fromhex(raw):.{digits}g}"}
            return encoded
        return {k: _round(v, digits) for k, v in encoded.items()}
    if isinstance(encoded, list):
        return [_round(v, digits) for v in encoded]
    return encoded


def _levels(evaluation) -> dict:
    return {
        feature_name: {
            level_name: {
                "support": _encode(level.support),
                "metrics": {
                    name: _encode(metric) for name, metric in level.metrics.items()
                },
            }
            for level_name, level in feature.levels.items()
        }
        for feature_name, feature in evaluation.features.items()
    }


def build_snapshot() -> dict:
    """Evaluate the full grid and return its encoded results."""
    auditor = snapshot_auditor()
    out: dict = {}
    for config_name, config in CONFIGS.items():
        shared = {"n_bootstraps": N_BOOTSTRAPS, "inference": config}
        out[f"evaluate_metrics/{config_name}"] = _levels(
            auditor.evaluate_metrics("new", **shared)
        )
        errors = auditor.evaluate_errors("new", **shared)
        out[f"evaluate_errors/{config_name}"] = {
            group: _levels(evaluation) for group, evaluation in errors.groups.items()
        }
        out[f"evaluate_errors_support/{config_name}"] = _encode(errors.support_data)
        tests = TESTS if config_name in TESTED_CONFIGS else {"none": TESTS["none"]}
        for test_name, test in tests.items():
            out[f"compare_scores/{config_name}/{test_name}"] = _levels(
                auditor.compare_scores("new", "ref", **shared, **test)
            )
            out[f"compare_groups/{config_name}/{test_name}"] = _levels(
                auditor.compare_groups("new", "site", "s1", **shared, **test)
            )
        if config_name in TESTED_CONFIGS:
            out[f"compare_scores_identical/{config_name}"] = _levels(
                auditor.compare_scores("new", "new_copy", **shared)
            )
        out[f"compare_groups_ratio/{config_name}"] = _levels(
            auditor.compare_groups("new", "site", "s1", contrast="ratio", **shared)
        )
    calibration = auditor.evaluate_calibration(
        "new", bins=5, n_bootstraps=N_BOOTSTRAPS, inference=CONFIGS["iid"]
    )
    # Log loss and the intercept/slope fits differ in the last bits across
    # numpy/scipy builds, and pandas versions disagree on None vs NaN in the
    # object columns of bins, so this key stores 12 significant digits and
    # None for every missing bin value.
    bins = calibration.bins.astype(object).where(calibration.bins.notna(), None)
    out["evaluate_calibration/iid"] = _round(
        {
            "summary": _levels(calibration.summary),
            "bins": _encode(bins.to_dict(orient="records")),
        }
    )
    missing = missing_auditor()
    for policy in ("exclude", "include"):
        for config_name in ("iid_bootstrap", "cluster"):
            config = replace(CONFIGS[config_name], missing=policy)
            errors = missing.evaluate_errors(
                "new", n_bootstraps=N_BOOTSTRAPS, inference=config
            )
            key = f"evaluate_errors_missing/{policy}/{config_name}"
            out[key] = {
                "groups": {
                    group: _levels(evaluation)
                    for group, evaluation in errors.groups.items()
                },
                "support": _encode(errors.support_data),
            }
    return out


def _show(value) -> str:
    """Readable form of an encoded leaf; hex floats are decoded."""
    if isinstance(value, dict) and set(value) == {"float"}:
        raw = value["float"]
        return repr(float.fromhex(raw)) if raw.startswith(("0x", "-0x")) else raw
    return json.dumps(value, sort_keys=True)


def diff_snapshot(expected, actual, path: str = "") -> list[str]:
    """List every leaf that differs between two encoded snapshots.

    Each line is ``path: expected -> actual``. A missing key shows as
    ``<missing>``. Floats are shown decoded, so a line names the exact value
    that moved.
    """
    leaf = isinstance(expected, dict) and set(expected) == {"float"}
    if isinstance(expected, dict) and isinstance(actual, dict) and not leaf:
        lines = []
        for key in sorted(expected.keys() | actual.keys()):
            child = f"{path}/{key}" if path else str(key)
            if key not in actual:
                lines.append(f"{child}: {_show(expected[key])} -> <missing>")
            elif key not in expected:
                lines.append(f"{child}: <missing> -> {_show(actual[key])}")
            else:
                lines.extend(diff_snapshot(expected[key], actual[key], child))
        return lines
    if (
        isinstance(expected, list)
        and isinstance(actual, list)
        and len(expected) == len(actual)
    ):
        lines = []
        for index, (old, new) in enumerate(zip(expected, actual)):
            lines.extend(diff_snapshot(old, new, f"{path}[{index}]"))
        return lines
    if expected != actual:
        return [f"{path}: {_show(expected)} -> {_show(actual)}"]
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Regenerate the seeded bootstrap snapshot."
    )
    parser.add_argument(
        "--diff",
        action="store_true",
        help="print the leaves that differ from the committed snapshot; write nothing",
    )
    args = parser.parse_args(argv)
    # Round-trip through JSON so tuples compare equal to the stored lists.
    actual = json.loads(json.dumps(build_snapshot()))
    if args.diff:
        expected = json.loads(SNAPSHOT_PATH.read_text())
        lines = diff_snapshot(expected, actual)
        print("\n".join(lines) if lines else "Snapshot unchanged.")
        return 1 if lines else 0
    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_PATH.write_text(json.dumps(actual, indent=0, sort_keys=True) + "\n")
    print(f"Wrote {SNAPSHOT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
