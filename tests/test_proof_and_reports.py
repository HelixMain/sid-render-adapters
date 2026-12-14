"""Exact unsupported-trait report lines and the runnable storage proof (§4).

Item 1 of wave 2: two adapters each fed a canonical trait they cannot honour,
with the exact report line asserted verbatim. Item 2: the same SID resolved
through both adapters with the identity hash unchanged before/after.
"""

import io
import contextlib
import unittest

from sid_render_adapters import CANONICAL_TRAITS, RenderRequest, load_genome
from sid_render_adapters.adapters import ADAPTERS
from sid_render_adapters.capabilities import report_line
from sid_render_adapters.proof import EXAMPLE_GENOME, main, render_text, run_proof

# The two traits each image adapter cannot honour (the audit's silent drops).
GENOME = {
    "schema_version": "sid-character-genome/1.0",
    "age": 33,
    "face": {"eyes": {"color": "green"}},
    "hair": {"color": "auburn"},
    "skin": {"tone": "fair"},
    "body": {"build": "athletic"},
    "clothing": {"top": "linen shirt"},
    "voice": {"profile_hash": "v" * 64},
}


class UnsupportedReportLineTests(unittest.TestCase):
    def setUp(self):
        self.genome = load_genome(GENOME)
        self.prefix = self.genome.genome_hash[:12]

    def line_for(self, name, request=None):
        out = ADAPTERS[name].build_input(self.genome, request or RenderRequest())
        return report_line(out), out

    def test_flux_report_line_is_exact(self):
        line, out = self.line_for("flux")
        self.assertEqual(
            line,
            "flux: honoured 13/22 canonical traits, parameters 5/7 present; refused 2: "
            "clothing [image prompt lane has no wardrobe mapping yet], "
            "voice [still-image renderer: voice is bound elsewhere (voice DNA)] "
            f"(genome {self.prefix}...)",
        )
        self.assertEqual(
            [t.name for t in out.unsupported], ["clothing", "voice"]
        )

    def test_zimage_report_line_is_exact(self):
        line, out = self.line_for("zimage")
        self.assertEqual(
            line,
            "zimage: honoured 8/22 canonical traits, parameters 5/7 present; refused 2: "
            "clothing [draft prompt lane has no wardrobe mapping yet], "
            "voice [still-image draft: voice is bound elsewhere (voice DNA)] "
            f"(genome {self.prefix}...)",
        )
        self.assertEqual([t.name for t in out.unsupported], ["clothing", "voice"])

    def test_report_line_never_drops_a_trait_without_a_reason(self):
        out = ADAPTERS["flux"].build_input(self.genome, RenderRequest())
        line = report_line(out)
        for trait in out.unsupported:
            self.assertIn(trait.name, line)
            self.assertIn(trait.reason, line)
        # counts in the line match the output, so the line cannot drift
        self.assertIn(f"refused {len(out.unsupported)}:", line)
        self.assertIn(f"{len(ADAPTERS['flux'].supported_traits)}/{len(CANONICAL_TRAITS)}", line)

    def test_request_traits_it_cannot_use_are_named_in_the_line(self):
        line, out = self.line_for(
            "zimage",
            RenderRequest(reference_images=("ref.png",), depth_map="d.png"),
        )
        self.assertIn("reference_images", line)
        self.assertIn("depth_map", line)
        self.assertIn("[draft lane is text-only: no reference conditioning]", line)
        self.assertEqual(len(out.unsupported), 4)


class StorageProofTests(unittest.TestCase):
    def test_proof_shows_identical_identity_through_two_adapters(self):
        report = run_proof(EXAMPLE_GENOME)
        self.assertEqual(report["verdict"], "MATCH")
        self.assertTrue(report["identity_unchanged"])
        self.assertTrue(report["all_adapters_embedded_the_same_hash"])
        self.assertEqual(
            [r["adapter"] for r in report["routes"]], ["flux", "zimage"]
        )
        genome_hash = report["identity_in"]["genome_hash"]
        self.assertEqual(report["identity_out"]["genome_hash"], genome_hash)
        for route in report["routes"]:
            self.assertEqual(route["embedded_genome_hash"], genome_hash)
            self.assertEqual(
                route["embedded_manifest_hash"], report["identity_in"]["manifest_hash"]
            )
        self.assertEqual(
            report["forwarded_document_hash"], report["identity_in"]["manifest_hash"]
        )

    def test_proof_text_carries_in_out_and_verdict(self):
        text = render_text(run_proof(EXAMPLE_GENOME))
        self.assertIn("SID identity in", text)
        self.assertIn("SID identity out", text)
        self.assertIn("verdict           : MATCH", text)

    def test_proof_cli_exits_zero_on_match(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main(["--json"])
        self.assertEqual(code, 0)
        self.assertIn('"verdict": "MATCH"', buffer.getvalue())

    def test_proof_detects_a_different_identity(self):
        other = dict(EXAMPLE_GENOME)
        other["age"] = 34  # a different SID must not share the identity
        a = run_proof(EXAMPLE_GENOME)
        b = run_proof(other)
        self.assertNotEqual(
            a["identity_in"]["genome_hash"], b["identity_in"]["genome_hash"]
        )
        self.assertEqual(b["verdict"], "MATCH")  # internally consistent

    def test_proof_works_with_a_single_adapter(self):
        report = run_proof(EXAMPLE_GENOME, ["zimage"])
        self.assertEqual(report["verdict"], "MATCH")
        self.assertEqual([r["adapter"] for r in report["routes"]], ["zimage"])


if __name__ == "__main__":
    unittest.main()
