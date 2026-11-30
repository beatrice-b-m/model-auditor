# Working on Model Auditor

This repository contains the Python library and its tests. User guides and API reference live in [model-auditor-docs](https://github.com/beatrice-b-m/model-auditor-docs).

## Setup and checks

Use Python 3.10 or later in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

Run from the repository root:

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
python -m pyright --project validation/typing/pyrightconfig.json
python validation/typing/editor_workflows.py
python -m build
```

Use `python -m ruff format .` to format changes. CI runs the tests on Python 3.10, 3.11, and 3.12, plus lint, formatting, and package-build checks. Matplotlib tests use the noninteractive Agg backend.

The `plotting` extra installs Matplotlib and Plotly; `styling` installs Jinja2. Core evaluation must remain usable without these extras; a CI job installs the package without them and runs `validation/core_without_extras.py --require-no-extras`. The `dev` extra includes both plus the verification tools.

Inline documentation policy is in AGENTS.md. `tests/test_inline_api_docs.py`
runs doctest examples, checks parameter help (inherited docstrings count),
dataclass field coverage and one-line field hovers, and forwarded plotting
signatures. The Pyright fixture checks public return types under Python 3.10
rules; it is not a full type audit. The Jedi script checks static signature
help, completions, hovers, and navigation; it does not launch an editor.
Plotting annotations use optional types imported under TYPE_CHECKING, so runtime
`typing.get_type_hints()` callers must supply those names.

For distribution changes, inspect both wheel and sdist for `model_auditor/py.typed`
and annotated sources. Install the wheel in a separate environment, run checks
outside the checkout, and verify `model_auditor.__file__` points to that install.

## Module boundaries

| Module | Responsibility |
| --- | --- |
| `core.py` | Public `Auditor` API, configuration, shared input preparation, orchestration |
| `_thresholds.py` | Scalar/conditional threshold validation, binary predictions and the Youden and target threshold searches |
| `_evaluation.py`, `_comparisons.py` | Subgroup aggregation, support, interval policies, shared-resample contrasts |
| `_calibration.py` | Calibration bin table and decision-curve net benefit behind the facade |
| `metrics.py`, `error_metrics.py` | Metric protocols and numerical definitions |
| `metric_inputs.py` | Metric input protocol, vectorized confusion indicators and the built-in input table |
| `schemas.py` | Configuration/result dataclasses and DataFrame exports; public presentation methods delegate |
| `_tables.py` | Formatted, styled and error tables behind the result exports; relative performance colors |
| `plotting/intervals.py`, `plotting/distributions.py` | Optional Matplotlib renderers |
| `plotting/plotters.py`, `plotting/schemas.py` | Hierarchy compilation and Plotly-compatible arrays |
| `tests/` | Metric oracles, evaluation integration, regressions, and plotting/table behavior |
| `validation/` | Development scripts outside the wheel: seeded bootstrap snapshot builder, opt-in coverage simulations, Pyright/Jedi typing checks, and `visuals/` (deterministic examples, gallery generator, manifest verifier, release asset builder) |

Keep numerical evaluation independent of rendering. Internal helpers receive data and configuration explicitly. Preserve public import paths and method signatures when reorganizing implementations; underscore-prefixed modules are internal.

## Behavior to preserve deliberately

- `add_data` copies the caller's DataFrame. Evaluations use private slices. Replacing data requires registering the outcome again.
- Predictions use `score >= threshold`. Call-time thresholds override the configured scalar or `ConditionalThreshold`. Missing conditional levels require a default; null levels also require a default.
- Evaluation rejects empty data, missing/nonbinary truth, nonfinite scores, duplicate metric names, reserved feature names, and invalid bootstrap counts instead of silently producing misleading results.
- Ambiguous string representations of distinct subgroup values are rejected. Missing-feature policy is explicit (`exclude`, `include`, or `error`); exclusions are recorded. Noncategorical evaluation levels are sorted after string conversion. Categorical levels follow declared order, including unobserved NaN placeholders. Distribution plots retain first-appearance order for noncategorical levels and omit unobserved categories.
- A metric implements `name`, `label`, `inputs`, `ci_eligible`, and `data_call(data)`. Available input columns are `_truth`, `_pred`, `_binary_pred`, and the discovered confusion indicators. Names must be unique. Metric inputs implement `name`, `label`, `inputs` and a vectorized `data_transform(data)`.
- Point estimates always use the original sample, including enrichment ORs. Undefined ratios return NaN. IID auto inference uses Wilson binomial-rate intervals (or opt-in Clopper-Pearson) and conditional exact OR intervals; other metrics/designs use diagnosed percentile resampling. Degenerate or insufficient bootstrap distributions do not receive intervals. Local random generators, confidence level, resampling unit, and missingness are configured by `InferenceConfig`. Each level draws one set of resamples shared by every metric (`compare_groups` draws one set for all levels; `evaluate_errors` draws one set for TP, TN, FP, FN and every feature that keeps the same rows), and groups clusters or strata once before drawing; seeded results must stay identical to `tests/data/bootstrap_snapshot.json` unless a change is intended.
- `to_dataframe()` returns formatted strings on every result, error tables included. `ErrorEvaluation.to_wide_dataframe()` is the numeric wide error table (MultiIndex rows and columns). `to_numeric_dataframe()` adds unrounded long-form results, support, interval diagnostics and provenance. Tables are neutral by default; optional metric ranks use explicit direction metadata within each feature. Enrichment ORs have no performance coloring.
- `split_classes=True` overlays histograms using a configured binary outcome. The default, `False`, draws one combined histogram.
- Youden selects a finite observed threshold; target optimization also considers a finite all-negative endpoint when representable. Both require both truth classes and explicitly identify tuning-data performance. Interval plots identify undrawn/undefined levels and can render point estimates outside percentile intervals.
- Hierarchy custom aggregators receive a whole group DataFrame; string aggregators operate on the score Series.

Add tests for externally observable behavior, mathematical edge cases, and regressions. Compare metric results against hand-computed values or an independent implementation. Avoid tests that merely restate private implementation steps. Use an explicit local seed for reproducibility. Tests must distinguish formula correctness from interval coverage; `validation/coverage.py` is an opt-in simulation report with Monte Carlo error, interval width and failure rates.

## Statistical scope

The core evaluates fixed binary predictions: ranking, decisions, probability accuracy/calibration, and paired model or reference-group contrasts. Inference is pointwise and conditional on supplied predictions and policies. Cluster resampling changes the sampling unit, not the row-weighted estimand. No training/refitting uncertainty, selection correction, simultaneous testing, survey weights, temporal blocks, multiclass, survival, or causal fairness claims are implied. Reject or document unsupported designs rather than silently treating them as IID.

`n_bootstraps=None` disables all intervals; positive counts request intervals, with analytic methods avoiding unnecessary resampling.

## Visual examples and release assets

`validation/visuals/` holds deterministic synthetic data, named executable
examples, and the curated documentation subset (`DOCUMENTATION_EXAMPLES`).
Each example stores its generating script. Bundles include those scripts and
the shared data and rendering modules under `sources/`, with verified hashes.
The tracked `catalog.json` declares the required files for each example; it is generated from `EXAMPLES` with `python -m validation.visuals.catalog --write`, and a test fails when it is stale.

```bash
# Browsable local gallery (ignored by Git, written to artifacts/visuals/)
python -m validation.visuals.gallery --screenshots

# Opt-in pytest capture using the same example functions
python -m pytest tests/test_visual_examples.py --visuals

# Re-hash and check a gallery or release bundle
python -m validation.visuals.manifest artifacts/visuals --require-documentation
```

Rendering tools are pinned in `validation/visuals/requirements-render.txt` and
must stay out of library runtime dependencies and core imports. The gallery
wrapper sets Matplotlib DPI/font and the browser viewport; table HTML retains
the Styler's own CSS without extra presentation rules. Add examples for
every presentation surface and put difficult cases (long labels, many levels,
missing categories, undefined intervals, wide tables, rotated annotations) in
the developer collection rather than the documentation subset. Add regression
coverage for each layout defect fixed.

The release workflow builds the wheel once, installs it in an isolated
environment that cannot import the checkout, renders and verifies the curated
examples, records provenance and output hashes, attaches the bundle to the
GitHub release, and only then publishes. Do not weaken that ordering.
Retry failed downstream jobs to reuse the successful build job's wheel artifact.
Re-running all jobs rebuilds the wheel; do not treat that as an artifact-only retry.

## Documentation and releases

Keep the README to installation, a runnable quick start, and links. Keep this guide and AGENTS.md focused on repository work; do not grow a second user manual or tutorial notebook here. Preserve API docstrings beside the implementation.

Versioning comes from Git tags through setuptools-scm. The release workflow runs validation before building and publishing to PyPI through OIDC; fetch full Git history so versions resolve correctly.

For a release, review public behavior changes against the documentation site's `docs-source.json` provenance, then synchronize the affected site pages to that release. Do not publish unreleased checkout behavior as the site's stable API. Check the exact tagged implementation before treating a documentation mismatch as unreleased behavior. Import the verified release bundle in the documentation repository with its `npm run assets:import` command, which refuses bundles whose provenance or artifact hashes disagree with `docs-source.json`.
