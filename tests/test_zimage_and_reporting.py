"""Z-Image draft adapter (Tier A) + unsupported-trait reporting.

The draft lane must be honest: text-only means reference images, pose,
depth and LoRA are *reported*, never silently ignored; and the draft output
must never be mistaken for premium identity (no LoRA at all).
"""

import unittest

from sid_render_adapters import (
    AdapterError,
    LoraBinding,
    RenderRequest,
    Tier,
    UnsupportedTraitError,
    load_genome,
)
from sid_render_adapters.adapters.zimage import ZImageAdapter

GENOME = {
    "schema_version": "sid-character-genome/1.0",
    "age": 29,
    "manifest_hash": "a" * 64,
    "face": {"eyes": {"color": "hazel"}},
    "hair": {"color": "black", "style": "bob"},
    "skin": {"tone": "olive"},
    "body": {"build": "slim"},
    "clothing": {"top": "hoodie"},
    "expressions": {"neutral": "calm"},
    "voice": {"profile_hash": "v" * 64},
}


class ZImageAdapterTests(unittest.TestCase):
    def setUp(self):
        self.adapter = ZImageAdapter()
        self.genome = load_genome(GENOME)

    def test_prompt_carries_the_core_traits(self):
        out = self.adapter.build_input(self.genome, RenderRequest())
        self.assertIn("29-year-old person", out.prompt)
        self.assertIn("black, bob hair", out.prompt)
        self.assertIn("olive skin", out.prompt)
        self.assertIn("slim build", out.prompt)
        self.assertEqual(out.renderer, "zimage")

    def test_lora_is_refused_outright_not_ignored(self):
        lora = LoraBinding(path="c.safetensors", version="1", manifest_hash="a" * 64)
        with self.assertRaises(AdapterError):
            self.adapter.build_input(
                self.genome, RenderRequest(tier=Tier.B, lora=lora)
            )

    def test_request_features_it_cannot_use_are_reported(self):
        request = RenderRequest(
            reference_images=("ref1.png",),
            camera_angles=("profile",),
            pose_references=("pose.json",),
            depth_map="depth.png",
        )
        out = self.adapter.build_input(self.genome, request)
        reported = {trait.name for trait in out.unsupported}
        for expected in (
            "reference_images",
            "camera_angles",
            "pose_references",
            "depth_map",
        ):
            self.assertIn(expected, reported)
        # ... and they really were not used.
        self.assertEqual(out.reference_images, ())
        self.assertEqual(out.camera_angles, ())
        self.assertIsNone(out.depth_map)
        self.assertFalse(out.fully_supported)

    def test_genome_traits_it_cannot_use_are_reported_with_reasons(self):
        out = self.adapter.build_input(self.genome, RenderRequest())
        by_name = {trait.name: trait for trait in out.unsupported}
        for expected in ("clothing", "expressions", "voice"):
            self.assertIn(expected, by_name)
            self.assertTrue(by_name[expected].reason)
            self.assertEqual(by_name[expected].source, "genome")
        self.assertNotIn("face", by_name)

    def test_supported_traits_never_appear_as_unsupported(self):
        out = self.adapter.build_input(self.genome, RenderRequest(seed=5))
        reported = {trait.name for trait in out.unsupported}
        self.assertFalse(reported & set(self.adapter.supported_traits))

    def test_strict_mode_fails_closed(self):
        with self.assertRaises(UnsupportedTraitError) as ctx:
            self.adapter.build_input(self.genome, RenderRequest(strict=True))
        self.assertIn("clothing", str(ctx.exception))

    def test_seed_is_honoured_or_derived_deterministically(self):
        self.assertEqual(
            self.adapter.build_input(self.genome, RenderRequest(seed=42)).seed, 42
        )
        a = self.adapter.build_input(self.genome, RenderRequest())
        b = ZImageAdapter().build_input(self.genome, RenderRequest())
        self.assertEqual(a.seed, b.seed)


class FluxReportingTests(unittest.TestCase):
    """The FLUX gap from the audit: traits it ignores must now be reported."""

    def setUp(self):
        from sid_render_adapters.adapters.flux import FLUXAdapter

        self.adapter = FLUXAdapter()
        self.genome = load_genome(GENOME)

    def test_flux_reports_the_traits_it_silently_dropped_before(self):
        out = self.adapter.build_input(self.genome, RenderRequest())
        reported = {trait.name for trait in out.unsupported}
        for expected in ("clothing", "expressions", "voice"):
            self.assertIn(expected, reported)
        self.assertNotIn("clothing", out.prompt)
        # The report travels with the translation, not in a side channel.
        as_dict = out.to_dict()
        self.assertIn("unsupported", as_dict)
        self.assertTrue(any(t["trait"] == "clothing" for t in as_dict["unsupported"]))

    def test_flux_still_reports_when_everything_is_supported(self):
        genome = load_genome(
            {
                "schema_version": "sid-character-genome/1.0",
                "age": 30,
                "face": {"jaw": "sharp"},
            }
        )
        out = self.adapter.build_input(genome, RenderRequest())
        self.assertTrue(out.fully_supported)
        self.assertEqual(out.unsupported, ())


if __name__ == "__main__":
    unittest.main()
