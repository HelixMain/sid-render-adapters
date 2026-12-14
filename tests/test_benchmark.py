"""Tests for the §14 consistency benchmark harness skeleton."""

import os
import unittest

from sid_render_adapters.benchmark import (
    AuraFaceEmbedder,
    BenchmarkError,
    CostRecord,
    DeterministicStubEmbedder,
    DINOv2Embedder,
    IdentityEmbedder,
    Thresholds,
    WeightsUnavailable,
    cosine,
    evaluate_sequence,
    patterned_frame,
    solid_frame,
)


class FakeEmbedder(IdentityEmbedder):
    """Test double: returns vectors keyed by frame index."""

    name = "fake"
    real_metric = True

    def __init__(self, table):
        self.table = table

    def embed(self, frame):
        return list(self.table[frame.index])


class CosineTests(unittest.TestCase):
    def test_identical_vectors(self):
        self.assertAlmostEqual(cosine([1.0, 0.0], [1.0, 0.0]), 1.0)

    def test_orthogonal_vectors(self):
        self.assertAlmostEqual(cosine([1.0, 0.0], [0.0, 1.0]), 0.0)

    def test_dimension_mismatch(self):
        with self.assertRaises(ValueError):
            cosine([1.0], [1.0, 2.0])


class StubEmbedderTests(unittest.TestCase):
    def test_deterministic(self):
        e = DeterministicStubEmbedder()
        f = patterned_frame(0, seed=42)
        self.assertEqual(e.embed(f), e.embed(f))

    def test_identical_frames_score_identical(self):
        e = DeterministicStubEmbedder()
        a = solid_frame(0, rgb=(10, 200, 90))
        b = solid_frame(1, rgb=(10, 200, 90))
        self.assertAlmostEqual(cosine(e.embed(a), e.embed(b)), 1.0)

    def test_different_frames_score_lower(self):
        e = DeterministicStubEmbedder()
        a = patterned_frame(0, seed=1)
        b = patterned_frame(1, seed=2)
        self.assertLess(cosine(e.embed(a), e.embed(b)), 1.0)

    def test_stub_is_flagged_not_a_real_metric(self):
        self.assertFalse(DeterministicStubEmbedder().real_metric)


class WeightsGateTests(unittest.TestCase):
    def test_auraface_is_fenced_out_by_policy(self):
        with self.assertRaises(WeightsUnavailable) as ctx:
            AuraFaceEmbedder().embed(solid_frame(0))
        self.assertIn("fenced out", str(ctx.exception))

    def test_dinov2_without_weights_raises_by_name(self):
        with self.assertRaises(WeightsUnavailable) as ctx:
            DINOv2Embedder().embed(solid_frame(0))
        self.assertIn("no weights supplied", str(ctx.exception))

    def test_dinov2_with_missing_path_raises(self):
        with self.assertRaises(WeightsUnavailable):
            DINOv2Embedder("/nonexistent/weights.safetensors").embed(
                solid_frame(0)
            )

    # Real free-route run, only when the caller supplies local ONNX weights
    # (SID_DINOV2_ONNX=/path/to/dinov2-small-int8.onnx) and onnxruntime is
    # installed. Skipped by name otherwise - a skip is never a pass.
    @unittest.skipUnless(
        os.environ.get("SID_DINOV2_ONNX")
        and os.path.exists(os.environ.get("SID_DINOV2_ONNX", "")),
        "SID_DINOV2_ONNX not set to a local ONNX file (free route, caller-supplied)",
    )
    def test_dinov2_real_onnx_smoke(self):
        e = DINOv2Embedder(os.environ["SID_DINOV2_ONNX"])
        a = patterned_frame(0, seed=3)
        va, vb = e.embed(a), e.embed(a)
        self.assertEqual(len(va), 384)
        self.assertAlmostEqual(cosine(va, vb), 1.0)

    def test_real_backends_flagged_real(self):
        self.assertTrue(AuraFaceEmbedder().real_metric)
        self.assertTrue(DINOv2Embedder().real_metric)


class HarnessTests(unittest.TestCase):
    def frames(self, n=4):
        return [patterned_frame(i, seed=7) for i in range(n)]

    def test_motion_required(self):
        with self.assertRaises(BenchmarkError) as ctx:
            evaluate_sequence(
                renderer="flux",
                reference_embedding=[1.0, 0.0],
                frames=[solid_frame(0)],
                embedder=DeterministicStubEmbedder(),
            )
        self.assertIn("during motion", str(ctx.exception))

    def test_frames_must_be_ordered_unique(self):
        frames = [solid_frame(1), solid_frame(0)]
        with self.assertRaises(BenchmarkError):
            evaluate_sequence(
                renderer="flux",
                reference_embedding=[1.0, 0.0],
                frames=frames,
                embedder=DeterministicStubEmbedder(),
            )

    def test_identical_sequence_passes_and_reports_notes(self):
        stub = DeterministicStubEmbedder()
        frames = self.frames()
        ref = stub.embed(frames[0])
        report = evaluate_sequence(
            renderer="flux",
            reference_embedding=ref,
            frames=frames,
            embedder=stub,
        )
        self.assertEqual(report.num_frames, 4)
        self.assertAlmostEqual(report.mean_similarity, 1.0, places=6)
        self.assertAlmostEqual(report.min_similarity, 1.0, places=6)
        self.assertTrue(report.passes_identity)
        self.assertTrue(report.passes_hero)
        self.assertIsNone(report.passes_temporal)  # §14 defines no threshold
        self.assertAlmostEqual(report.max_drift_vs_first, 0.0, places=6)
        self.assertIsNone(report.cost_per_accepted)
        joined = " ".join(report.notes)
        self.assertIn("test stub", joined)
        self.assertIn("temporal-drift threshold", joined)

    def test_hero_frame_is_the_worst_frame(self):
        table = {
            0: [1.0, 0.0],
            1: [0.9, 0.1],
            2: [1.0, 0.0],
            3: [0.0, 1.0],  # orthogonal to reference: hero floor breach
            4: [0.95, 0.05],
        }
        report = evaluate_sequence(
            renderer="flux",
            reference_embedding=[1.0, 0.0],
            frames=[solid_frame(i) for i in range(5)],
            embedder=FakeEmbedder(table),
            thresholds=Thresholds(identity_mean=0.40, hero_floor=0.30),
        )
        self.assertEqual(report.hero_frame_index, 3)
        self.assertLess(report.min_similarity, 0.30)
        self.assertFalse(report.passes_hero)

    def test_mean_below_threshold_fails_identity(self):
        table = {i: [0.2, 0.9] for i in range(3)}  # cosine ~= 0.22 vs ref
        report = evaluate_sequence(
            renderer="sdxl",
            reference_embedding=[1.0, 0.0],
            frames=[solid_frame(i) for i in range(3)],
            embedder=FakeEmbedder(table),
        )
        self.assertFalse(report.passes_identity)
        self.assertFalse(report.passes_hero)

    def test_temporal_threshold_reports_pass_and_fail(self):
        table = {
            0: [1.0, 0.0],
            1: [0.99, 0.0],
            2: [0.98, 0.0],
        }
        frames = [solid_frame(i) for i in range(3)]
        ok = evaluate_sequence(
            renderer="flux",
            reference_embedding=[1.0, 0.0],
            frames=frames,
            embedder=FakeEmbedder(table),
            thresholds=Thresholds(temporal_drift_max=0.5),
        )
        self.assertTrue(ok.passes_temporal)
        drifting = dict(table)
        drifting[2] = [0.0, 1.0]
        bad = evaluate_sequence(
            renderer="flux",
            reference_embedding=[1.0, 0.0],
            frames=frames,
            embedder=FakeEmbedder(drifting),
            thresholds=Thresholds(temporal_drift_max=0.05),
        )
        self.assertFalse(bad.passes_temporal)
        self.assertGreater(bad.max_drift_vs_first, 0.5)

    def test_cost_per_accepted_generation(self):
        cost = CostRecord(total_cost=2.0, currency="USD",
                          attempted=4, accepted=2)
        stub = DeterministicStubEmbedder()
        frames = self.frames()
        report = evaluate_sequence(
            renderer="flux",
            reference_embedding=stub.embed(frames[0]),
            frames=frames,
            embedder=stub,
            cost=cost,
        )
        self.assertEqual(report.cost_per_accepted, 1.0)
        self.assertEqual(report.to_dict()["cost_per_accepted"], 1.0)

    def test_cost_with_zero_accepted_is_none(self):
        cost = CostRecord(total_cost=1.0, currency="USD",
                          attempted=3, accepted=0)
        self.assertIsNone(cost.cost_per_accepted)
        with self.assertRaises(ValueError):
            CostRecord(total_cost=1.0, currency="USD",
                       attempted=1, accepted=2).validate()

    def test_report_to_dict_round_trips(self):
        stub = DeterministicStubEmbedder()
        frames = self.frames()
        report = evaluate_sequence(
            renderer="flux",
            reference_embedding=stub.embed(frames[0]),
            frames=frames,
            embedder=stub,
        )
        payload = report.to_dict()
        import json

        self.assertEqual(json.loads(json.dumps(payload))["renderer"], "flux")
        self.assertEqual(len(payload["frame_scores"]), 4)


if __name__ == "__main__":
    unittest.main()
