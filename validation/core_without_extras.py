"""Check that core evaluation works without the plotting and styling extras.

CI installs the package with no extras and runs:

    python validation/core_without_extras.py --require-no-extras

Without the flag, the same evaluations run in any environment (the test suite
uses that), and the optional packages are only checked for not being imported.
"""

import argparse
import importlib.util
import sys

import numpy as np
import pandas as pd

from model_auditor import Auditor, InferenceConfig
from model_auditor.metrics import AUROC, Sensitivity, Specificity, nData

OPTIONAL = ("matplotlib", "plotly", "jinja2")


def run() -> None:
    rng = np.random.default_rng(0)
    n = 200
    y = rng.integers(0, 2, n)
    data = pd.DataFrame(
        {
            "y": y,
            "new": np.clip(0.4 * y + rng.uniform(size=n) * 0.6, 0, 1),
            "ref": np.clip(0.3 * y + rng.uniform(size=n) * 0.7, 0, 1),
            "site": rng.choice(["a", "b", "c"], n),
        }
    )
    auditor = Auditor(data=data)
    auditor.add_outcome("y")
    auditor.add_score("new", threshold=0.5)
    auditor.add_score("ref", threshold=0.5)
    auditor.add_feature("site")
    auditor.set_metrics([nData(), Sensitivity(), Specificity(), AUROC()])
    inference = InferenceConfig(random_state=0)

    metrics = auditor.evaluate_metrics("new", n_bootstraps=100, inference=inference)
    errors = auditor.evaluate_errors("new", n_bootstraps=100, inference=inference)
    compared = auditor.compare_scores(
        "new", "ref", n_bootstraps=100, inference=inference
    )
    for result in (metrics, errors, compared):
        assert not result.to_numeric_dataframe().empty
    assert not metrics.to_dataframe().empty
    assert not errors.to_dataframe().empty

    loaded = [name for name in OPTIONAL if name in sys.modules]
    assert not loaded, f"core evaluation imported optional packages: {loaded}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-no-extras",
        action="store_true",
        help="fail if any optional package is installed",
    )
    args = parser.parse_args(argv)
    if args.require_no_extras:
        installed = [n for n in OPTIONAL if importlib.util.find_spec(n) is not None]
        if installed:
            parser.error(f"optional packages are installed: {installed}")
    run()
    print("Core evaluation works without optional extras.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
