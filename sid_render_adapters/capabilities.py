"""Per-renderer support matrix, generated from the adapters themselves.

Master checklist §4/§8: "every unsupported trait must be reported
explicitly (no silent passthrough)" and the matrix must be "generated from
code, not prose". So the only source of truth here is each adapter's
declared ``supported_traits`` / ``unsupported_reasons``; this module turns
them into a matrix, and a test compares the committed
``docs/support-matrix.json`` byte-for-byte with freshly generated output.

Regenerate after changing an adapter::

    python -m sid_render_adapters.capabilities --write docs/support-matrix.json

Check (CI-style, no write)::

    python -m sid_render_adapters.capabilities --check docs/support-matrix.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

from .adapters import ADAPTERS
from .contract import RenderAdapter
from .traits import CANONICAL_TRAITS, GENOME_TRAITS, REQUEST_TRAITS

MATRIX_SCHEMA = "sid-render-adapters/support-matrix/1"


def adapter_support(adapter: RenderAdapter) -> dict[str, Any]:
    """One adapter's row: which canonical traits it honours, and why not."""
    supported: list[str] = []
    unsupported: list[dict[str, str]] = []
    for trait in CANONICAL_TRAITS:
        if trait in adapter.supported_traits:
            supported.append(trait)
        else:
            unsupported.append(
                {"trait": trait, "reason": adapter.unsupported_reason(trait)}
            )
    undeclared = sorted(set(adapter.supported_traits) - set(CANONICAL_TRAITS))
    if undeclared:
        raise ValueError(
            f"{adapter.name} declares traits outside the canonical set: {undeclared}"
        )
    return {
        "adapter": adapter.name,
        "adapter_version": adapter.version,
        "tiers": sorted(tier.value for tier in adapter.supported_tiers),
        "supported_count": len(supported),
        "supported": supported,
        "unsupported": unsupported,
    }


def support_matrix() -> dict[str, Any]:
    """The whole matrix: canonical trait set + one row per registered adapter."""
    return {
        "schema": MATRIX_SCHEMA,
        "canonical_traits": {
            "genome": list(GENOME_TRAITS),
            "request": list(REQUEST_TRAITS),
            "all": list(CANONICAL_TRAITS),
        },
        "adapters": [adapter_support(adapter) for _, adapter in sorted(ADAPTERS.items())],
    }


def render_matrix_json() -> str:
    """Deterministic text for the committed matrix (sorted keys, 2-space)."""
    return json.dumps(support_matrix(), sort_keys=True, indent=2) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or check the per-renderer support matrix."
    )
    parser.add_argument("--write", metavar="PATH", help="write the matrix to PATH")
    parser.add_argument(
        "--check", metavar="PATH", help="compare PATH with freshly generated output"
    )
    args = parser.parse_args(argv)

    text = render_matrix_json()
    if args.write:
        path = pathlib.Path(args.write)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path}", file=sys.stderr)
        return 0
    if args.check:
        path = pathlib.Path(args.check)
        if not path.exists():
            print(f"missing matrix: {path}", file=sys.stderr)
            return 2
        if path.read_text(encoding="utf-8") != text:
            print(
                f"support matrix out of date: {path} differs from generated output; "
                "run with --write",
                file=sys.stderr,
            )
            return 1
        print(f"support matrix up to date: {path}", file=sys.stderr)
        return 0
    print(text, end="")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
