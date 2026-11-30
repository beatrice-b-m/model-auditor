"""Run the no-extras check in a fresh interpreter (CI also runs it without extras)."""

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "validation" / "core_without_extras.py"


def test_core_evaluation_does_not_import_optional_packages():
    # A subprocess, because other tests in this session import the extras.
    result = subprocess.run(
        [sys.executable, str(SCRIPT)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
