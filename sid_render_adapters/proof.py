"""Provider-independent storage proof, runnable (master checklist §4).

What this prints, for one SID and two render adapters:

- the SID identity hash before any render (``manifest_hash`` + ``genome_hash``);
- each adapter's output binding (renderer, adapter version, embedded genome hash);
- the identity hash re-derived from the store afterwards;
- a MATCH/MISMATCH verdict, and the unsupported-trait report line per render.

Exit code 0 means both routes kept the identity byte-identical; 1 means they
did not (and then nothing should be rendered in production either).

Usage::

    python -m sid_render_adapters.proof                  # built-in example genome
    python -m sid_render_adapters.proof --genome g.json  # your genome
    python -m sid_render_adapters.proof --json           # machine-readable
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Sequence

from .adapters import ADAPTERS
from .capabilities import report_line
from .contract import RenderRequest
from .genome import compute_manifest_hash, load_genome
from .identity_store import IdentityStore

EXAMPLE_GENOME: dict[str, Any] = {
    "schema_version": "sid-character-genome/1.0",
    "sid": "did:sid:proof-example",
    "age": 33,
    "face": {"eyes": {"color": "green"}, "jaw": "square"},
    "hair": {"color": "auburn", "style": "shoulder-length"},
    "skin": {"tone": "fair"},
    "body": {"build": "athletic"},
    "clothing": {"top": "linen shirt"},
    "voice": {"profile_hash": "v" * 64},
    "lineage": {"parent_sid": "did:sid:proof-parent", "template_id": "tpl_actor_01"},
}


def run_proof(
    document: dict[str, Any],
    adapters: Sequence[str] = ("flux", "zimage"),
    *,
    request: RenderRequest | None = None,
) -> dict[str, Any]:
    """Resolve one identity through several adapters and prove it is unchanged."""
    store = IdentityStore()
    if document.get("manifest_hash") != compute_manifest_hash(document):
        key = store.put_stamped(document)
    else:
        key = store.put(document)

    before = store.snapshot(key)
    routes: list[dict[str, Any]] = []
    for name in adapters:
        adapter = ADAPTERS[name]
        resolved = store.resolve(key, adapter, request)
        out = resolved.model_input
        routes.append(
            {
                "adapter": name,
                "adapter_version": resolved.adapter_version,
                "embedded_genome_hash": out.genome_hash,
                "embedded_manifest_hash": resolved.manifest_hash,
                "seed": out.seed,
                "unsupported_count": len(out.unsupported),
                "report_line": report_line(out),
            }
        )

    after = store.snapshot(key)
    derived = load_genome(after.document)
    unchanged = before.hashes() == after.hashes() and before.document == after.document
    embedded_equal = {r["embedded_genome_hash"] for r in routes} == {before.genome_hash}

    return {
        "identity_in": before.hashes(),
        "document_hash_in": compute_manifest_hash(before.document),
        "routes": routes,
        "identity_out": after.hashes(),
        "forwarded_document_hash": derived.manifest_hash,
        "verdict": "MATCH" if unchanged and embedded_equal else "MISMATCH",
        "identity_unchanged": unchanged,
        "all_adapters_embedded_the_same_hash": embedded_equal,
    }


def render_text(report: dict[str, Any]) -> str:
    lines = [
        "provider-independent storage proof (§4)",
        f"  SID identity in   : genome {report['identity_in']['genome_hash']}",
        f"                      manifest {report['identity_in']['manifest_hash']}",
    ]
    for route in report["routes"]:
        lines.append(
            f"  {route['adapter']:<7} {route['adapter_version']:<9} -> embedded "
            f"{route['embedded_genome_hash']}  seed={route['seed']}"
        )
        lines.append(f"          report: {route['report_line']}")
    lines += [
        f"  SID identity out  : genome {report['identity_out']['genome_hash']}",
        f"                      manifest {report['identity_out']['manifest_hash']}",
        f"  re-derived doc    : {report['forwarded_document_hash']}",
        f"  verdict           : {report['verdict']}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--genome", help="genome JSON file (default: built-in example)")
    parser.add_argument(
        "--adapters",
        default="flux,zimage",
        help="comma-separated adapter names (default: flux,zimage)",
    )
    parser.add_argument("--json", action="store_true", help="print JSON only")
    args = parser.parse_args(argv)

    document = (
        json.loads(pathlib.Path(args.genome).read_text(encoding="utf-8"))
        if args.genome
        else dict(EXAMPLE_GENOME)
    )
    names = [n.strip() for n in args.adapters.split(",") if n.strip()]
    report = run_proof(document, names)

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_text(report))
    return 0 if report["verdict"] == "MATCH" else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
