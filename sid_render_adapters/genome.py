"""Canonical genome consumption contract for renderer adapters.

Ownership: the canonical genome belongs to ``sid-character-engine``. This
module defines only the *consumption* side of the contract, per handoff
§11 (renderer-independent, versioned character schema) and §13 (adapters
receive the same canonical genome and translate it into their own input
format).

Design rules:

- The genome is opaque outside the small subset adapters read.
- Unknown sections and keys pass through untouched, so a landing schema
  from sid-character-engine does not break existing adapters.
- The age floor of 20 (handoff §11 note) is enforced here whenever an
  ``age`` field is present.
- The genome hash is a SHA-256 over canonical JSON (sorted keys); it is
  what adapters bind to (§13: identity does not belong to any renderer).

Settled as v1 (Bino decision): ``manifest_hash`` is the field name, and
hashes are SHA-256 over canonical JSON (sorted keys, compact separators,
``ensure_ascii=False``, UTF-8) as implemented below. sid-character-engine
codes against this contract when it lands; see
``docs/genome-contract.md``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping

CONTRACT_VERSION = "sid-render-adapters/genome-contract/1.0"
AGE_FLOOR = 20

# The minimal consumption subset an adapter may rely on. Everything else
# is passthrough.
CONSUMED_KEYS = ("schema_version", "age", "manifest_hash")

# §11 categories, accepted as passthrough sections (not interpreted here).
SECTIONS_11 = (
    "canonical_parameters",
    "geometry",
    "textures",
    "rig",
    "expressions",
    "voice",
    "rendering_adapters",
    "verification_thresholds",
)


def canonical_json_bytes(document: Mapping[str, Any]) -> bytes:
    """The v1 canonical form: sorted keys, compact separators, raw UTF-8."""
    return json.dumps(
        document, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def compute_manifest_hash(document: Mapping[str, Any]) -> str:
    """The v1 ``manifest_hash``: SHA-256 over the canonical genome manifest.

    The manifest document is hashed with the ``manifest_hash`` field itself
    excluded (a hash cannot contain itself); every other field is hashed
    exactly as in :func:`canonical_json_bytes`. Producers
    (sid-character-engine) set ``manifest_hash`` to this value; adapters
    only compare it (Tier B LoRA binding), they do not recompute it.
    """
    body = {k: v for k, v in document.items() if k != "manifest_hash"}
    return hashlib.sha256(canonical_json_bytes(body)).hexdigest()


class GenomeError(ValueError):
    """The genome document is structurally invalid for adapter consumption."""


@dataclass(frozen=True)
class CanonicalGenome:
    """A validated, renderer-independent genome document."""

    raw: Mapping[str, Any]

    @property
    def schema_version(self) -> str:
        return str(self.raw["schema_version"])

    @property
    def age(self) -> int | None:
        age = self.raw.get("age")
        return int(age) if age is not None else None

    @property
    def manifest_hash(self) -> str | None:
        value = self.raw.get("manifest_hash")
        return str(value) if value is not None else None

    @property
    def genome_hash(self) -> str:
        """SHA-256 of the canonical JSON form of the full genome document
        (key-order independent), including ``manifest_hash`` when present."""
        return hashlib.sha256(canonical_json_bytes(self.raw)).hexdigest()

    def section(self, name: str, default: Any = None) -> Any:
        """Read a §11 or genome section; absent sections return ``default``."""
        return self.raw.get(name, default)

    def describe(self, block: str) -> str:
        """Flatten one genome block (e.g. ``hair``) into prompt fragments.

        Nested dicts are flattened to their scalar values in document
        order, so the output is deterministic for a given genome.
        """
        value = self.raw.get(block)
        if value is None:
            return ""
        return ", ".join(_scalar_fragments(value))


def _scalar_fragments(value: Any) -> list[str]:
    if isinstance(value, Mapping):
        out: list[str] = []
        for key in sorted(value):
            out.extend(_scalar_fragments(value[key]))
        return out
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            out.extend(_scalar_fragments(item))
        return out
    if isinstance(value, bool):
        return []
    if value is None:
        return []
    return [str(value)]


def load_genome(data: Mapping[str, Any]) -> CanonicalGenome:
    """Validate a genome document and return the adapter-facing view.

    Raises:
        GenomeError: on structural violations (missing version, bad age,
            non-mapping input).
    """
    if not isinstance(data, Mapping):
        raise GenomeError("genome document must be a JSON object")
    if not data.get("schema_version"):
        raise GenomeError("genome document requires a non-empty 'schema_version'")

    age = data.get("age")
    if age is not None:
        if isinstance(age, bool) or not isinstance(age, int):
            raise GenomeError("'age' must be an integer")
        if age < AGE_FLOOR:
            raise GenomeError(
                f"age floor is {AGE_FLOOR}: refusing genome with age={age}"
            )

    manifest_hash = data.get("manifest_hash")
    if manifest_hash is not None and not isinstance(manifest_hash, str):
        raise GenomeError("'manifest_hash' must be a string when present")

    return CanonicalGenome(raw=dict(data))
