"""Cross-renderer identity gate: same SID, numbers per route (§8).

The gate must pass two honest routes and fail a route that rewrites identity
or silently drops a trait — otherwise it is decoration, not a gate. Pixel
identity metrics stay explicitly blocked on open decision 8.
"""

import contextlib
import io
import unittest
from dataclasses import replace

from sid_render_adapters import ModelInput, RenderAdapter, RenderRequest, Tier, load_genome
from sid_render_adapters.adapters import ADAPTERS
from sid_render_adapters.benchmark.frames import Frame, patterned_frame
from sid_render_adapters.benchmark.metrics import DeterministicStubEmbedder, IdentityEmbedder
from sid_render_adapters.consistency import (
    DECISION_8_REASON,
    evaluate_consistency,
    gate_route,
    main,
    render_text,
)
from sid_render_adapters.proof import EXAMPLE_GENOME

GENOME = {
    "schema_version": "sid-character-genome/1.0",
    "age": 33,
    "manifest_hash": "0" * 64,  # replaced by put_stamped in evaluate_consistency
    "face": {"eyes": {"color": "green"}},
    "hair": {"color": "auburn"},
    "skin": {"tone": "fair"},
    "body": {"build": "athletic"},
    "clothing": {"top": "linen shirt"},
    "voice": {"profile_hash": "v" * 64},
}


class RehashingAdapter(RenderAdapter):
    """A renderer that reports a different identity than it was given."""

    name = "flux"
    version = "9.9.9"
    supported_tiers = frozenset({Tier.A})
    supported_traits = frozenset({"age", "face", "hair", "skin", "body"})

    def build_input(self, genome, request):
        base = ADAPTERS["flux"].build_input(genome, request)
        return replace(base, genome_hash="f" * 64)


class SilentDropAdapter(RenderAdapter):
    """A renderer that honours nothing and reports nothing."""

    name = "flux"
    version = "9.9.9"
    supported_tiers = frozenset({Tier.A})
    supported_traits = frozenset()

    def build_input(self, genome, request):
        base = ADAPTERS["flux"].build_input(genome, request)
        return replace(base, unsupported=(), genome_hash=genome.genome_hash)


class RealMetricTestEmbedder(IdentityEmbedder):
    """Test double that declares itself a real metric (numbers plumbing only)."""

    name = "test-real-metric"
    real_metric = True

    def embed(self, frame: Frame) -> list[float]:
        # Deterministic, frame-derived, deliberately drifting a little.
        base = [1.0, 0.0, 0.0]
        drift = (sum(frame.pixels[:8]) % 7) / 100.0
        return [base[0] - drift, base[1] + drift, base[2]]


class ConsistencyGateTests(unittest.TestCase):
    def test_two_routes_pass_with_their_numbers(self):
        report = evaluate_consistency(GENOME, ["flux", "zimage"])
        self.assertTrue(report.all_pass)
        self.assertTrue(report.same_identity)
        self.assertEqual([r.adapter for r in report.routes], ["flux", "zimage"])

        by_name = {r.adapter: r for r in report.routes}
        for name in ("flux", "zimage"):
            route = by_name[name]
            with self.subTest(adapter=name):
                self.assertTrue(route.passes)
                self.assertTrue(route.identity_bound)
                self.assertTrue(route.manifest_bound)
                self.assertEqual(route.traits_present, 7)
                self.assertEqual(route.traits_honoured, 5)
                self.assertEqual(route.traits_refused, 2)
                self.assertEqual(route.coverage, 1.0)
                self.assertEqual(route.genome_hash, report.genome_hash)
                # §4 parameter numbers: present 7, honoured 5, refused 2
                self.assertEqual(route.parameters_present, 7)
                self.assertEqual(route.parameters_honoured, 5)
                self.assertEqual(route.parameters_refused, 2)
                self.assertAlmostEqual(route.parameter_coverage, 5 / 7)

        self.assertIn("clothing", by_name["flux"].report_line)
        self.assertIn("voice", by_name["zimage"].report_line)

    def test_pixel_stage_is_blocked_on_decision_8_by_default(self):
        report = evaluate_consistency(GENOME, ["flux", "zimage"])
        self.assertEqual(report.pixel.status, "blocked")
        self.assertEqual(report.pixel.reason, DECISION_8_REASON)
        self.assertEqual(report.pixel.renderer_numbers, ())

    def test_stub_embedder_is_refused_as_evidence(self):
        report = evaluate_consistency(
            GENOME,
            ["flux", "zimage"],
            frames={"flux": [patterned_frame(0, 1), patterned_frame(1, 1)]},
            embedder=DeterministicStubEmbedder(),
            reference_embedding=[1.0, 0.0, 0.5],
        )
        self.assertEqual(report.pixel.status, "blocked")
        self.assertIn("test stub", report.pixel.reason or "")

    def test_metric_stage_produces_numbers_when_a_real_embedder_is_supplied(self):
        frames = {
            name: [patterned_frame(i, 7, drift=i) for i in range(3)]
            for name in ("flux", "zimage")
        }
        report = evaluate_consistency(
            GENOME,
            ["flux", "zimage"],
            frames=frames,
            embedder=RealMetricTestEmbedder(),
            reference_embedding=[1.0, 0.0, 0.0],
        )
        self.assertEqual(report.pixel.status, "measured")
        self.assertEqual(report.pixel.embedder, "test-real-metric")
        measured = {row["renderer"] for row in report.pixel.renderer_numbers}
        self.assertEqual(measured, {"flux", "zimage"})
        for row in report.pixel.renderer_numbers:
            self.assertIn("mean_similarity", row)
            self.assertIn("min_similarity", row)
            self.assertIsInstance(row["passes_identity"], bool)

    def test_an_adapter_that_rewrites_identity_fails_the_gate(self):
        store_genome = load_genome({**GENOME, "manifest_hash": "a" * 64})
        adapter = RehashingAdapter()
        model_input = adapter.build_input(store_genome, RenderRequest())
        route = gate_route(
            adapter,
            store_genome,
            model_input,
            "a" * 64,
            RenderRequest(),
        )
        self.assertFalse(route.passes)
        self.assertFalse(route.identity_bound)
        self.assertTrue(
            any("embedded" in failure for failure in route.failures),
            route.failures,
        )

    def test_an_adapter_that_silently_drops_traits_fails_the_gate(self):
        store_genome = load_genome({**GENOME, "manifest_hash": "a" * 64})
        adapter = SilentDropAdapter()
        model_input = adapter.build_input(store_genome, RenderRequest())
        route = gate_route(
            adapter,
            store_genome,
            model_input,
            "a" * 64,
            RenderRequest(),
        )
        self.assertFalse(route.passes)
        self.assertLess(route.coverage, 1.0)
        self.assertTrue(
            any("neither honoured nor reported" in f for f in route.failures),
            route.failures,
        )

    def test_text_report_carries_numbers_and_the_verdict(self):
        text = render_text(evaluate_consistency(GENOME, ["flux", "zimage"]))
        self.assertIn("traits present 7, honoured 5, refused 2, coverage 100%", text)
        self.assertIn("parameters present 7, honoured 5, refused 2", text)
        self.assertIn("pixel identity stage: BLOCKED", text)
        self.assertIn("VERDICT: PASS", text)

    def test_cli_exit_code_and_json(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main(["--json"])
        self.assertEqual(code, 0)
        self.assertIn('"same_identity": true', buffer.getvalue())
        self.assertIn('"status": "blocked"', buffer.getvalue())

    def test_two_different_identities_are_not_the_same_sid(self):
        a = evaluate_consistency(EXAMPLE_GENOME, ["flux", "zimage"])
        b = evaluate_consistency({**EXAMPLE_GENOME, "age": 34}, ["flux", "zimage"])
        self.assertNotEqual(a.genome_hash, b.genome_hash)
        self.assertTrue(a.same_identity and b.same_identity)


if __name__ == "__main__":
    unittest.main()
