# Repository instructions

Model Auditor is a synchronous Python library for subgroup evaluation of binary classifiers. Read [CONTRIBUTING.md](CONTRIBUTING.md) for setup, module boundaries, statistical contracts, and release/documentation workflow.

- Install development dependencies with `python -m pip install -e '.[dev]'` in a virtual environment.
- Verify changes with `python -m ruff check .`, `python -m ruff format --check .`, and `python -m pytest -q`. Run `python -m build` for packaging changes.
- Keep the `Auditor` API in `core.py` and public dataclasses in `schemas.py`. Put numerical helpers, styling, and plotting in their existing implementation modules.
- Preserve public imports, result formats, categorical ordering, and statistical definitions unless the task explicitly changes them. Add regression coverage for behavior changes.
- Keep confusion inputs vectorized and optional plotting/styling dependencies out of core imports. Do not mutate caller-owned DataFrames.
- Use Python 3.10-compatible type hints and the repository's Ruff configuration. Prefer explicit state and small helpers over additional inheritance or framework layers.
- Keep repository documentation short and developer-focused. The separate [documentation repository](https://github.com/beatrice-b-m/model-auditor-docs) owns tutorials and reference pages and tracks a stable release; do not sync it to unreleased changes automatically.

## Inline API documentation

- Update docstrings and type annotations with every public API change. Use
  Google style (`Args`, `Returns`, `Raises`, `Attributes`, `Example`).
- Document each contract once, in the most specific place: missing values,
  units, ordering, mutation, side effects, limits, and serialization. Other
  places point to it instead of restating it.
- Dataclasses: the class `Args` or `Attributes` section holds each field's full
  text. Each field keeps a docstring of at most one line for editor hovers.
- Forwarding: the public method holds the full docstring. The implementation
  function or renderer gets a short pointer naming that method, with one-line
  `Args` entries. Keep forwarded signatures explicit so editors can see them.
- Overrides of protocol methods (such as `data_call`, `data_transform`, or
  `compute`) that behave as the protocol says have no docstring and inherit
  it. An override that behaves differently gets a full docstring of its own.
- Sibling classes built from the same pattern share one docstring template.
- Keep signatures statically discoverable, private arguments out of supported
  interfaces, optional dependencies out of core imports, and the `py.typed`
  marker. Run the documentation and typing checks listed in CONTRIBUTING.md.

## Git commits

Track all changes in reasonably scoped Git commits. Keep each commit focused on
one coherent change, use a descriptive message, and stage files selectively.
Commit completed work before handing it back to the user.
