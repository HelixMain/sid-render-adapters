"""Provider-independent storage proof (master checklist §4).

Claim under test: the same SID resolved through two *different* render
adapters keeps exactly the same canonical DNA hash, and no adapter field
ever leaks into the stored identity. The suite must fail if an adapter
mutates identity — proved with a deliberately mutating adapter as a
negative control.
"""

import unittest

from sid_render_adapters import (
    IdentityMutationError,
    IdentityStore,
    LoraBinding,
    RenderAdapter,
    RenderRequest,
    Tier,
    compute_manifest_hash,
    load_genome,
)
from sid_render_adapters.adapters.flux import FLUXAdapter
from sid_render_adapters.adapters.zimage import ZImageAdapter

GENOME = {
    "schema_version": "sid-character-genome/1.0",
    "age": 34,
    "face": {"eyes": {"color": "green"}, "jaw": "square"},
    "hair": {"color": "auburn", "style": "shoulder-length"},
    "skin": {"tone": "fair"},
    "body": {"build": "athletic"},
    "clothing": {"top": "linen shirt"},
    "voice": {"profile_hash": "v" * 64},
    "lineage": {"parent_sid": "sid_parent", "template_id": "tpl_actor"},
}

# Fields that belong to a render output, never to a stored identity.
ADAPTER_OUTPUT_FIELDS = (
    "renderer",
    "adapter_version",
    "prompt",
    "negative_anchors",
    "seed",
    "conditioning",
    "face_conditioning",
    "unsupported",
    "genome_hash",
)

ADAPTERS = (FLUXAdapter(), ZImageAdapter())


class MutatingAdapter(RenderAdapter):
    """Negative control: an adapter that edits the genome it was handed."""

    name = "mutating"
    version = "0.0.0"
    supported_tiers = frozenset({Tier.A})

    def build_input(self, genome, request):
        # Both a nested edit and a new section — the two ways an adapter
        # could quietly rewrite identity.
        genome.raw["face"]["eyes"]["color"] = "red"
        genome.raw["renderer"] = self.name
        return FLUXAdapter().build_input(load_genome(dict(genome.raw)), request)


class ProviderIndependentStorageTests(unittest.TestCase):
    def setUp(self):
        self.store = IdentityStore()
        self.key = self.store.put_stamped(GENOME)
        self.before = self.store.snapshot(self.key)

    def test_stored_document_is_stamped_and_hashes_canonically(self):
        doc = self.store.document(self.key)
        self.assertEqual(doc["manifest_hash"], compute_manifest_hash(doc))
        self.assertNotIn("renderer", doc)
        # genome_hash is SHA-256 over canonical JSON of the stamped document.
        self.assertEqual(len(self.key), 64)

    def test_two_different_adapters_keep_the_same_dna_hash(self):
        results = [
            self.store.resolve(self.key, adapter, RenderRequest(seed=11))
            for adapter in ADAPTERS
        ]
        self.assertEqual({r.adapter for r in results}, {"flux", "zimage"})
        self.assertEqual(
            {r.genome_hash for r in results}, {self.before.genome_hash}
        )
        self.assertEqual(
            {r.manifest_hash for r in results}, {self.before.manifest_hash}
        )
        self.assertEqual(
            {r.model_input.genome_hash for r in results}, {self.before.genome_hash}
        )

    def test_identity_hash_unchanged_after_either_resolution(self):
        for adapter in ADAPTERS:
            resolved = self.store.resolve(self.key, adapter)
            self.assertTrue(resolved.identity_unchanged)
            after = self.store.snapshot(self.key)
            self.assertEqual(after.hashes(), self.before.hashes())
            self.assertEqual(after.document, self.before.document)

    def test_adapter_fields_do_not_leak_into_stored_identity(self):
        for adapter in ADAPTERS:
            out = self.store.resolve(self.key, adapter).model_input
            # The adapter really did produce those fields ...
            for field_name in ADAPTER_OUTPUT_FIELDS:
                self.assertTrue(hasattr(out, field_name), field_name)
            # ... and none of them reached the stored document.
            stored = self.store.document(self.key)
            for field_name in ADAPTER_OUTPUT_FIELDS:
                self.assertNotIn(field_name, stored, field_name)
            self.assertEqual(stored, self.before.document)

    def test_two_adapters_do_not_contaminate_each_other(self):
        flux = self.store.resolve(self.key, FLUXAdapter(), RenderRequest(seed=3))
        zimage = self.store.resolve(self.key, ZImageAdapter(), RenderRequest(seed=3))
        self.assertNotEqual(flux.model_input.renderer, zimage.model_input.renderer)
        self.assertEqual(flux.adapter, "flux")
        self.assertEqual(zimage.adapter, "zimage")
        self.assertEqual(
            flux.adapter_version, FLUXAdapter().version
        )
        self.assertEqual(zimage.adapter_version, ZImageAdapter().version)
        # Both translated the identical stored identity.
        self.assertEqual(flux.genome_hash, zimage.genome_hash)
        self.assertEqual(
            self.store.snapshot(self.key).document, self.before.document
        )

    def test_mutating_adapter_is_caught_and_identity_restored(self):
        with self.assertRaises(IdentityMutationError):
            self.store.resolve(self.key, MutatingAdapter())
        self.assertEqual(
            self.store.snapshot(self.key).hashes(), self.before.hashes()
        )
        self.assertEqual(
            self.store.snapshot(self.key).document, self.before.document
        )
        # A healthy adapter still resolves afterwards.
        self.assertEqual(
            self.store.resolve(self.key, FLUXAdapter()).genome_hash,
            self.before.genome_hash,
        )

    def test_document_copies_cannot_reach_the_store(self):
        doc = self.store.document(self.key)
        doc["face"]["eyes"]["color"] = "red"
        doc["age"] = 99
        self.assertEqual(self.store.document(self.key), self.before.document)
        self.assertEqual(self.store.snapshot(self.key).hashes(), self.before.hashes())

    def test_tier_b_lora_binding_survives_the_store(self):
        lora = LoraBinding(
            path="character.safetensors",
            version="1",
            manifest_hash=self.before.manifest_hash,
        )
        out = self.store.resolve(
            self.key, FLUXAdapter(), RenderRequest(tier=Tier.B, lora=lora)
        )
        self.assertEqual(out.model_input.lora, lora)
        self.assertEqual(
            out.model_input.genome_hash, self.store.snapshot(self.key).genome_hash
        )

    def test_unknown_hash_is_refused(self):
        from sid_render_adapters import IdentityNotFound

        with self.assertRaises(IdentityNotFound):
            self.store.resolve("0" * 64, FLUXAdapter())


if __name__ == "__main__":
    unittest.main()
