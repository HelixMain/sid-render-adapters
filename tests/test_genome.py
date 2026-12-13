"""Tests for the genome consumption contract (§11/§13)."""

import copy
import unittest

from sid_render_adapters import (
    AGE_FLOOR,
    CONTRACT_VERSION,
    GenomeError,
    compute_manifest_hash,
    load_genome,
)

GENOME = {
    "schema_version": "sid-character-genome/0.1-draft",
    "sid": "did:sid:test",
    "age": 34,
    "manifest_hash": "m" * 64,
    "face": {"eyes": {"color": "green", "spacing": "wide"}, "jaw": "square"},
    "hair": {"color": "auburn", "style": "shoulder-length"},
    "skin": {"tone": "fair"},
    "body": {"height_cm": 178, "build": "athletic"},
    "behavior": {"temperament": "calm"},
    "voice": {"pitch": "baritone"},
    "geometry": {"format": "vrm-1.0"},
    "verification_thresholds": {"auraceface": 0.40},
    "future_section": {"unknown": "passthrough"},
}


class GenomeContractTests(unittest.TestCase):
    def test_valid_genome_loads(self):
        g = load_genome(GENOME)
        self.assertEqual(g.schema_version, "sid-character-genome/0.1-draft")
        self.assertEqual(g.age, 34)
        self.assertEqual(g.manifest_hash, "m" * 64)
        self.assertEqual(g.section("behavior"), {"temperament": "calm"})
        self.assertEqual(g.section("does_not_exist", "fallback"), "fallback")

    def test_hash_is_key_order_independent(self):
        reordered = dict(reversed(list(GENOME.items())))
        self.assertEqual(load_genome(GENOME).genome_hash,
                         load_genome(reordered).genome_hash)

    def test_contract_is_settled_v1(self):
        self.assertEqual(CONTRACT_VERSION, "sid-render-adapters/genome-contract/1.0")

    def test_compute_manifest_hash_excludes_itself_and_is_order_independent(self):
        body = {k: v for k, v in GENOME.items() if k != "manifest_hash"}
        expected = compute_manifest_hash(body)
        # self-exclusion: hashing a document that already carries a
        # manifest_hash yields the same value
        self.assertEqual(compute_manifest_hash(GENOME), expected)
        reordered = dict(reversed(list(body.items())))
        self.assertEqual(compute_manifest_hash(reordered), expected)
        self.assertEqual(len(expected), 64)
        # and a genome carrying the computed hash loads with it intact
        stamped = dict(body, manifest_hash=expected)
        self.assertEqual(load_genome(stamped).manifest_hash, expected)

    def test_missing_schema_version_rejected(self):
        bad = copy.deepcopy(GENOME)
        del bad["schema_version"]
        with self.assertRaises(GenomeError):
            load_genome(bad)

    def test_age_floor_enforced(self):
        bad = copy.deepcopy(GENOME)
        bad["age"] = AGE_FLOOR - 1
        with self.assertRaises(GenomeError) as ctx:
            load_genome(bad)
        self.assertIn("age floor", str(ctx.exception))

    def test_age_floor_boundary_allowed(self):
        ok = copy.deepcopy(GENOME)
        ok["age"] = AGE_FLOOR
        self.assertEqual(load_genome(ok).age, AGE_FLOOR)

    def test_non_integer_age_rejected(self):
        bad = copy.deepcopy(GENOME)
        bad["age"] = "34"
        with self.assertRaises(GenomeError):
            load_genome(bad)

    def test_non_mapping_rejected(self):
        with self.assertRaises(GenomeError):
            load_genome(["not", "a", "genome"])

    def test_describe_flattens_blocks_deterministically(self):
        g = load_genome(GENOME)
        self.assertEqual(g.describe("hair"), "auburn, shoulder-length")
        self.assertEqual(g.describe("missing_block"), "")


if __name__ == "__main__":
    unittest.main()
