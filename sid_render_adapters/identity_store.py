"""Provider-independent identity storage (master checklist §4).

The claim this module makes testable: *the stored identity does not depend
on which renderer resolves it*. One canonical genome lives in the store;
every adapter gets a private deep copy; the stored document (and therefore
its ``manifest_hash`` / ``genome_hash``) is identical before and after any
number of resolutions, through any mix of adapters.

Design rules:

- The store holds JSON-only documents (a copy is made through
  ``json.dumps``/``json.loads``), keyed by the canonical ``genome_hash``.
- :meth:`IdentityStore.resolve` never hands the stored document itself to
  an adapter. It hands a deep copy, then verifies the copy the adapter ran
  on still equals the stored snapshot. An adapter that mutates identity is
  therefore *caught*, not tolerated: :class:`IdentityMutationError`.
- Adapter output never flows back into the store. No ``renderer``,
  ``adapter_version``, ``prompt``, ``seed``, ``conditioning`` or any other
  model-input field can appear in a stored document.
- Redemption is read-only; there is no ``put`` on resolve results.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any, Mapping

from .contract import ModelInput, RenderAdapter, RenderRequest
from .genome import CanonicalGenome, GenomeError, compute_manifest_hash, load_genome
from .genome import canonical_json_bytes
import hashlib


class IdentityMutationError(RuntimeError):
    """An adapter changed the identity document it was given."""


class IdentityNotFound(KeyError):
    """No genome stored under that hash."""


@dataclass(frozen=True)
class IdentitySnapshot:
    """The identity as stored: hashes only, plus an opaque document copy."""

    genome_hash: str
    manifest_hash: str | None
    document: Mapping[str, Any]

    def hashes(self) -> dict[str, str | None]:
        return {"genome_hash": self.genome_hash, "manifest_hash": self.manifest_hash}


@dataclass(frozen=True)
class ResolvedRender:
    """One adapter's translation of a stored identity, plus the proof flags."""

    adapter: str
    adapter_version: str
    genome_hash: str
    manifest_hash: str | None
    model_input: ModelInput
    identity_unchanged: bool = True


def _json_copy(document: Mapping[str, Any]) -> dict[str, Any]:
    try:
        return json.loads(json.dumps(document))
    except (TypeError, ValueError) as exc:
        raise GenomeError(f"identity document is not JSON-serializable: {exc}") from exc


def genome_hash_of(document: Mapping[str, Any]) -> str:
    """SHA-256 over canonical JSON — same definition as ``CanonicalGenome``."""
    return hashlib.sha256(canonical_json_bytes(document)).hexdigest()


class IdentityStore:
    """Render-independent home for canonical genomes."""

    def __init__(self) -> None:
        self._documents: dict[str, dict[str, Any]] = {}

    # ---- write path -------------------------------------------------

    def put(self, document: Mapping[str, Any]) -> str:
        """Store a genome document; returns its canonical ``genome_hash``."""
        copy_of_document = _json_copy(document)
        genome = load_genome(copy_of_document)  # structural rules on write
        digest = genome.genome_hash
        self._documents[digest] = copy_of_document
        return digest

    def put_stamped(self, document: Mapping[str, Any]) -> str:
        """Store a document, stamping a correct ``manifest_hash`` first.

        Stamping belongs to the producer (sid-character-engine); this helper
        exists so stores never hold a document whose manifest hash disagrees
        with its body.
        """
        copy_of_document = _json_copy(document)
        copy_of_document.pop("manifest_hash", None)
        copy_of_document["manifest_hash"] = compute_manifest_hash(copy_of_document)
        return self.put(copy_of_document)

    # ---- read path --------------------------------------------------

    def __len__(self) -> int:
        return len(self._documents)

    def hashes(self) -> list[str]:
        return sorted(self._documents)

    def snapshot(self, genome_hash: str) -> IdentitySnapshot:
        try:
            stored = self._documents[genome_hash]
        except KeyError:
            raise IdentityNotFound(
                f"no identity stored under {genome_hash!r}; stored: {self.hashes()}"
            ) from None
        document = _json_copy(stored)
        return IdentitySnapshot(
            genome_hash=genome_hash_of(document),
            manifest_hash=document.get("manifest_hash"),
            document=document,
        )

    def document(self, genome_hash: str) -> dict[str, Any]:
        """A copy of the stored document (mutating it cannot reach the store)."""
        return self.snapshot(genome_hash).document  # type: ignore[return-value]

    def resolve(
        self,
        genome_hash: str,
        adapter: RenderAdapter,
        request: RenderRequest | None = None,
    ) -> ResolvedRender:
        """Translate a stored identity through one adapter.

        The adapter receives a private copy. Afterwards:

        - the copy must equal the stored snapshot, or
          :class:`IdentityMutationError` is raised;
        - the stored document must still hash to the same values;
        - the adapter's embedded ``genome_hash`` must match the stored one.
        """
        before = self.snapshot(genome_hash)
        working = copy.deepcopy(before.document)
        genome = load_genome(working)
        model_input = adapter.build_input(genome, request or RenderRequest())

        if working != before.document:
            self._documents[genome_hash] = copy.deepcopy(before.document)
            raise IdentityMutationError(
                f"adapter {adapter.name!r} mutated the identity document before "
                "rendering; stored identity restored and the render refused"
            )

        after = self.snapshot(genome_hash)
        if after.hashes() != before.hashes():
            raise IdentityMutationError(
                f"stored identity changed during {adapter.name!r} resolution: "
                f"{before.hashes()} -> {after.hashes()}"
            )
        if model_input.genome_hash != before.genome_hash:
            raise IdentityMutationError(
                f"adapter {adapter.name!r} embedded genome_hash "
                f"{model_input.genome_hash[:16]}... but the stored identity is "
                f"{before.genome_hash[:16]}..."
            )

        return ResolvedRender(
            adapter=adapter.name,
            adapter_version=adapter.version,
            genome_hash=before.genome_hash,
            manifest_hash=before.manifest_hash,
            model_input=model_input,
        )
