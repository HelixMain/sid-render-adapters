"""Tests for the FLUX adapter (genome in, model input out — §13)."""

import unittest

from sid_render_adapters import (
    AdapterError,
    LoraBinding,
    RenderRequest,
    Tier,
    load_genome,
)
from sid_render_adapters.adapters.flux import FLUXAdapter

GENOME = {
    "schema_version": "sid-character-genome/0.1-draft",
    "age": 34,
    "manifest_hash": "m" * 64,
    "face": {"eyes": {"color": "green"}, "jaw": "square"},
    "hair": {"color": "auburn", "style": "shoulder-length"},
    "skin": {"tone": "fair"},
    "body": {"build": "athletic"},
    "geometry": {"format": "vrm-1.0"},
}


class FLUXAdapterTests(unittest.TestCase):
    def setUp(self):
        self.adapter = FLUXAdapter()
        self.genome = load_genome(GENOME)

    def build(self, request=None):
        return self.adapter.build_input(self.genome, request or RenderRequest())

    def test_prompt_carries_genome_traits(self):
        out = self.build()
        self.assertIn("34-year-old person", out.prompt)
        self.assertIn("auburn, shoulder-length hair", out.prompt)
        self.assertIn("fair skin", out.prompt)
        self.assertIn("square", out.prompt)

    def test_tier_a_multi_reference_conditioning(self):
        req = RenderRequest(reference_images=("ref1.png", "ref2.png"),
                            camera_angles=("three-quarter",))
        out = self.build(req)
        self.assertEqual(out.tier, Tier.A)
        self.assertEqual(out.reference_images, ("ref1.png", "ref2.png"))
        self.assertIn("three-quarter", out.prompt)
        self.assertEqual(out.conditioning["method"],
                         "multi_reference_conditioning")
        self.assertEqual(out.conditioning["num_references"], 2)
        self.assertIsNone(out.lora)

    def test_seed_honored(self):
        out = self.build(RenderRequest(seed=7))
        self.assertEqual(out.seed, 7)

    def test_seed_derived_deterministically_without_request_seed(self):
        a, b = self.build(), self.build()
        self.assertEqual(a.seed, b.seed)
        self.assertGreaterEqual(a.seed, 0)
        self.assertLess(a.seed, 2**31)
        other = FLUXAdapter().build_input(
            load_genome({**GENOME, "age": 40}), RenderRequest()
        )
        self.assertNotEqual(a.seed, other.seed)

    def test_genome_hash_embedded(self):
        self.assertEqual(self.build().genome_hash, self.genome.genome_hash)

    def test_tier_b_requires_lora(self):
        with self.assertRaises(AdapterError):
            self.build(RenderRequest(tier=Tier.B))

    def test_tier_a_rejects_lora(self):
        lora = LoraBinding(path="l.safetensors", version="1",
                           manifest_hash="m" * 64)
        with self.assertRaises(AdapterError):
            self.build(RenderRequest(tier=Tier.A, lora=lora))

    def test_tier_b_lora_must_match_manifest_hash(self):
        lora = LoraBinding(path="l.safetensors", version="1",
                           manifest_hash="x" * 64)
        with self.assertRaises(AdapterError) as ctx:
            self.build(RenderRequest(tier=Tier.B, lora=lora))
        self.assertIn("hash-bound", str(ctx.exception))

    def test_tier_b_valid_binding_accepted(self):
        lora = LoraBinding(path="l.safetensors", version="1",
                           manifest_hash="m" * 64)
        out = self.build(RenderRequest(tier=Tier.B, lora=lora))
        self.assertEqual(out.tier, Tier.B)
        self.assertEqual(out.lora, lora)
        self.assertEqual(out.conditioning["method"],
                         "lora_plus_multi_reference_conditioning")

    def test_tier_b_binding_ok_when_genome_has_no_manifest_hash(self):
        genome = load_genome({k: v for k, v in GENOME.items()
                              if k != "manifest_hash"})
        lora = LoraBinding(path="l.safetensors", version="1",
                           manifest_hash="whatever")
        out = self.adapter.build_input(
            genome, RenderRequest(tier=Tier.B, lora=lora)
        )
        self.assertEqual(out.lora, lora)

    def test_tier_b_incomplete_lora_rejected(self):
        with self.assertRaises(AdapterError):
            self.build(RenderRequest(
                tier=Tier.B,
                lora=LoraBinding(path="", version="1", manifest_hash="m" * 64),
            ))

    def test_unknown_sections_pass_through(self):
        out = self.build()
        self.assertIn("geometry", GENOME)  # untouched by adapter read path
        self.assertIn("genome_face_block", out.face_conditioning)

    def test_output_is_json_serializable(self):
        import json

        payload = self.build().to_dict()
        again = json.loads(json.dumps(payload))
        self.assertEqual(again["renderer"], "flux")
        self.assertEqual(again["tier"], "A")

    def test_invalid_num_frames_rejected(self):
        with self.assertRaises(AdapterError):
            self.build(RenderRequest(num_frames=0))


if __name__ == "__main__":
    unittest.main()
