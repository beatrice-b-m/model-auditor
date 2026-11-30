"""Generate ``catalog.json`` from the example definitions.

The documentation repository's importer reads ``catalog.json``, so it stays a
tracked file, but ``EXAMPLES`` is its only source. Regenerate after changing
an example's kind, documentation flag or files:

    python -m validation.visuals.catalog --write

``--check`` exits 1 when the tracked file is stale; a test runs the same check.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from validation.visuals.examples import EXAMPLES, Example

CATALOG_PATH = Path(__file__).resolve().parent / "catalog.json"


def render_catalog(examples: Sequence[Example] = EXAMPLES) -> str:
    """Return catalog text: schema version 1, one example per line."""
    lines = [
        f"    {json.dumps(example.slug)}: "
        + json.dumps(
            {
                "kind": example.kind,
                "documentation": example.documentation,
                "files": list(example.files),
            }
        )
        for example in examples
    ]
    body = ",\n".join(lines)
    return f'{{\n  "schema_version": 1,\n  "examples": {{\n{body}\n  }}\n}}\n'


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="rewrite catalog.json")
    mode.add_argument("--check", action="store_true", help="fail if it is stale")
    args = parser.parse_args(argv)
    text = render_catalog()
    if args.write:
        CATALOG_PATH.write_text(text, encoding="utf-8")
        print(f"Wrote {CATALOG_PATH}")
        return 0
    if CATALOG_PATH.read_text(encoding="utf-8") != text:
        print(
            f"{CATALOG_PATH} is stale; run python -m validation.visuals.catalog --write"
        )
        return 1
    print("catalog.json matches EXAMPLES.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
