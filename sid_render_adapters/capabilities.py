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
from .contract import ModelInput, RenderAdapter
from .mapping import DEFAULT_PARAMETER_REASONS
from .parameters import (
    CANONICAL_PARAMETER_IDS,
    PARAMETER_GROUPS,
    parameters_in_group,
    support_numbers,
)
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
    undeclared_parameters = sorted(
        set(getattr(adapter, "supported_parameters", frozenset()))
        - set(CANONICAL_PARAMETER_IDS)
    )
    if undeclared_parameters:
        raise ValueError(
            f"{adapter.name} declares parameters outside the canonical set: "
            f"{undeclared_parameters}"
        )
    return {
        "adapter": adapter.name,
        "adapter_version": adapter.version,
        "tiers": sorted(tier.value for tier in adapter.supported_tiers),
        "supported_count": len(supported),
        "supported": supported,
        "unsupported": unsupported,
        "parameters": {
            "supported": len(
                set(getattr(adapter, "supported_parameters", frozenset()))
                & set(CANONICAL_PARAMETER_IDS)
            ),
            "total": len(CANONICAL_PARAMETER_IDS),
            "groups": {
                group: sorted(
                    set(getattr(adapter, "supported_parameters", frozenset()))
                    & set(parameters_in_group(group))
                )
                for group in PARAMETER_GROUPS
            },
            # Every unmapped canonical parameter, named with its reason, so a
            # parameter added to the registry can never disappear from the
            # matrix: it shows up here as refused.
            "unsupported": [
                {
                    "parameter": pid,
                    "reason": adapter.parameter_refusal_reason(pid),
                }
                for pid in CANONICAL_PARAMETER_IDS
                if pid not in getattr(adapter, "supported_parameters", frozenset())
            ],
        },
    }


def unsupported_by_all_adapters() -> list[dict[str, str]]:
    """Canonical parameters no current adapter maps, named with a reason.

    The matrix states these once, so a reader does not have to diff the rows to
    learn that (for example) gait needs a video lane: nothing is dropped for
    want of a renderer.
    """
    union: set[str] = set()
    for adapter in ADAPTERS.values():
        union |= set(getattr(adapter, "supported_parameters", frozenset()))
    return [
        {
            "parameter": pid,
            "reason": DEFAULT_PARAMETER_REASONS.get(
                pid, "no adapter declares a field mapping for this parameter yet"
            ),
        }
        for pid in CANONICAL_PARAMETER_IDS
        if pid not in union
    ]


def support_matrix() -> dict[str, Any]:
    """The whole matrix: canonical trait set + one row per registered adapter."""
    return {
        "schema": MATRIX_SCHEMA,
        "canonical_traits": {
            "genome": list(GENOME_TRAITS),
            "request": list(REQUEST_TRAITS),
            "all": list(CANONICAL_TRAITS),
        },
        "parameters": {
            "canonical": list(CANONICAL_PARAMETER_IDS),
            "groups": {
                group: list(parameters_in_group(group)) for group in PARAMETER_GROUPS
            },
            "support": support_numbers(ADAPTERS),
            # Parameters no adapter maps at all, so the matrix says out loud
            # what the platform cannot render yet.
            "unsupported_by_all": unsupported_by_all_adapters(),
        },
        "adapters": [adapter_support(adapter) for _, adapter in sorted(ADAPTERS.items())],
    }


def render_matrix_json() -> str:
    """Deterministic text for the committed matrix (sorted keys, 2-space)."""
    return json.dumps(support_matrix(), sort_keys=True, indent=2) + "\n"


def report_line(model_input: ModelInput) -> str:
    """One exact, greppable line stating what a render did NOT honour.

    This is the line to log with (or instead of) a render: it names the
    renderer, how many canonical traits it honoured, and every refused trait
    with the adapter's own reason. Never a count without reasons.
    """
    adapter = ADAPTERS.get(model_input.renderer)
    supported = len(adapter.supported_traits) if adapter else 0
    total = len(CANONICAL_TRAITS)
    refused = model_input.unsupported
    report = model_input.parameter_report or {}
    params = (
        f"{report.get('honoured', 0)}/{report.get('present', 0)} present"
        if report
        else "not reported"
    )
    head = (
        f"{model_input.renderer}: honoured {supported}/{total} canonical traits, "
        f"parameters {params}"
    )
    if not refused:
        return f"{head}; refused none (genome {model_input.genome_hash[:12]}...)"
    parts = ", ".join(f"{t.name} [{t.reason}]" for t in refused)
    return f"{head}; refused {len(refused)}: {parts} (genome {model_input.genome_hash[:12]}...)"


def parameter_line(model_input: ModelInput) -> str:
    """Every canonical parameter refused by this render, by name and reason.

    ``report_line`` stays compact (trait counts plus refused trait names); this
    is the parameter-level companion, so a refusal can never be only a number.
    """
    report = model_input.parameter_report or {}
    honoured = report.get("honoured", 0)
    present = report.get("present", 0)
    details = report.get("refused_details") or []
    head = f"{model_input.renderer}: parameters {honoured}/{present} honoured, refused {len(details)}"
    if not details:
        return f"{head}: none"
    parts = ", ".join(f"{d['parameter']} [{d['reason']}]" for d in details)
    return f"{head}: {parts}"


def parameter_lines(model_inputs: list[ModelInput]) -> list[str]:
    """One parameter report line per render, in the order given."""
    return [parameter_line(m) for m in model_inputs]


def report_lines(model_inputs: list[ModelInput]) -> list[str]:
    """One report line per render, in the order given."""
    return [report_line(m) for m in model_inputs]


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
