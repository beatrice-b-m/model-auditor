"""Smoke test: the opt-in coverage script runs on the public API."""

import math

from validation.coverage import SIMULATIONS, run


def test_coverage_script_runs_and_reports_every_simulation():
    summary = run(trials=1, bootstraps=100)

    assert list(summary) == list(SIMULATIONS)
    for result in summary.values():
        assert set(result) == {
            "trials",
            "coverage_all_trials",
            "monte_carlo_se",
            "interval_availability",
            "median_finite_width",
        }
        assert result["trials"] == 1
        assert 0.0 <= result["coverage_all_trials"] <= 1.0
        assert 0.0 <= result["interval_availability"] <= 1.0
        assert not math.isnan(result["monte_carlo_se"])
