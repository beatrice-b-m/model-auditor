"""Shared pytest configuration for the Model Auditor test suite."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Use the noninteractive backend without importing Matplotlib, so core-only
# installs still collect the suite. MPLBACKEND is read when Matplotlib loads.
os.environ["MPLBACKEND"] = "Agg"
if "matplotlib" in sys.modules:
    sys.modules["matplotlib"].use("Agg")


@pytest.fixture(autouse=True)
def _close_figures():
    """Close figures a test left open, if that test loaded pyplot."""
    yield
    pyplot = sys.modules.get("matplotlib.pyplot")
    if pyplot is not None:
        pyplot.close("all")


def pytest_addoption(parser) -> None:
    group = parser.getgroup("visuals")
    group.addoption(
        "--visuals",
        action="store_true",
        default=False,
        help="render the visual example collection and write artifacts",
    )
    group.addoption(
        "--visuals-dir",
        action="store",
        default="artifacts/visuals/pytest",
        help="directory for opt-in visual example artifacts",
    )


def pytest_configure(config) -> None:
    config.addinivalue_line(
        "markers",
        "visuals: renders and saves a visual example artifact (opt-in via --visuals)",
    )
