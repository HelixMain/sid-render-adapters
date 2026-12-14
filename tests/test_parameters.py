"""Canonical parameter coverage per adapter, from code (§4).

Every canonical parameter present in a genome must be either honoured by the
adapter or refused and counted. Coverage numbers come from the registry and the
adapter's declared mapping — never from prose.
"""

import contextlib
import io
import json
import pathlib
import unittest

from sid_render_adapters import (
    AdapterError,
    CANONICAL_PARAMETER_IDS,
    PARAMETER_GROUPS,
    RenderAdapter,
    RenderRequest,
    Tier,
    load_genome,
    parameters_in_group,
)
from sid_render_adapters.adapters import ADAPTERS
from sid_render_adapters.capabilities import adapter_support, report_line, support_matrix
from sid_render_adapters.parameters import (
    PARAMETER_PATHS,
    coverage_line,
    parameter_coverage,
    present_parameters,
    support_numbers,
)

MATRIX_PATH = pathlib.Path(__file__).resolve().parents[1] / "docs" / "support-matrix.json"

# One value per canonical parameter, nested where the registry says.
FULL_GENOME = {
    "schema_version": "sid-character-genome/1.0",
    "age": 31,
    "body": {"height_cm": 178, "build": "athletic"},
    "face": {"shape": "oval", "eyes": {"color": "grey", "spacing": "average"}, "nose": "straight"},
    "skin": {"tone": "medium", "markings": ["freckles"]},
    "hair": {"color": "chestnut", "style": "short", "length": "short"},
    "clothing": {"top": "coat"},
    "accessories": {"glasses": True},
    "personality": {"temperament": "calm", "energy": "medium", "humour": "dry", "formality": "neutral"},
    "voice": {"profile_hash": "v" * 64, "pitch": "low", "rate": 140, "accent": "neutral"},
    "motion": {"posture": "upright", "gait": "measured", "gesture_set": "restrained",
               "idle_motion": "subtle", "blink_rate": 15},
    "expressions": {"range": ["neutral", "warm smile"]},
}


class RegistryTests(unittest.TestCase):
    def test_registry_shape_is_complete(self):
        self.assertEqual(len(CANONICAL_PARAMETER_IDS), 28)
        self.assertEqual(PARAMETER_GROUPS, ("appearance", "personality", "voice", "animation"))
        self.assertEqual(len(set(CANONICAL_PARAMETER_IDS)), 28)
        per_group = {group: len(parameters_in_group(group)) for group in PARAMETER_GROUPS}
        self.assertEqual(
            per_group, {"appearance": 14, "personality": 4, "voice": 4, "animation": 6}
        )

    def test_every_registry_path_resolves_on_the_full_genome(self):
        present = present_parameters(FULL_GENOME)
        self.assertEqual(set(present), set(CANONICAL_PARAMETER_IDS))

    def test_present_detection_ignores_absent_parameters(self):
        genome = {"schema_version": "sid-character-genome/1.0", "age": 30}
        self.assertEqual(present_parameters(genome), ("appearance.age",))

    def test_coverage_counts_honoured_and_refused_without_gaps(self):
        supported = ADAPTERS["flux"].supported_parameters
        report = parameter_coverage(set(supported), FULL_GENOME)
        self.assertEqual(report["present"], 28)
        self.assertEqual(report["honoured"], 12)
        self.assertEqual(report["refused"], 16)
        self.assertAlmostEqual(report["coverage"], 12 / 28)
        self.assertEqual(
            sorted(report["honoured_ids"] + report["refused_ids"]),
            sorted(CANONICAL_PARAMETER_IDS),
        )
        self.assertEqual(report["groups"]["appearance"]["coverage"], 12 / 14)
        self.assertEqual(report["groups"]["personality"]["coverage"], 0.0)
        self.assertEqual(report["groups"]["voice"]["present"], 4)
        self.assertEqual(report["groups"]["animation"]["present"], 6)

    def test_coverage_is_none_when_nothing_is_present(self):
        report = parameter_coverage(set(ADAPTERS["flux"].supported_parameters), {})
        self.assertEqual(report["present"], 0)
        self.assertIsNone(report["coverage"])

    def test_every_adapter_reports_each_present_parameter(self):
        genome = load_genome(FULL_GENOME)
        for name, adapter in ADAPTERS.items():
            out = adapter.build_input(genome, RenderRequest())
            report = out.parameter_report
            with self.subTest(adapter=name):
                self.assertEqual(
                    sorted(report["honoured_ids"] + report["refused_ids"]),
                    sorted(CANONICAL_PARAMETER_IDS),
                )
                self.assertEqual(report["present"], 28)

    def test_an_adapter_declaring_unknown_parameters_is_refused(self):
        class Bogus(RenderAdapter):
            name = "bogus"
            version = "0"
            supported_tiers = frozenset({Tier.A})
            supported_traits = frozenset()
            supported_parameters = frozenset({"appearance.aura_colour"})

            def build_input(self, genome, request):  # pragma: no cover - not called
                raise AssertionError

        with self.assertRaises(AdapterError):
            Bogus().parameter_report(load_genome(FULL_GENOME))

    def test_coverage_line_is_exact_and_greppable(self):
        line = coverage_line("flux", ADAPTERS["flux"].supported_parameters, FULL_GENOME)
        self.assertEqual(
            line,
            "flux: parameters 12/28 present honoured (declared 12/28 canonical; "
            "appearance 12/14, personality 0/4, voice 0/4, animation 0/6)",
        )

    def test_support_numbers_are_per_adapter_and_group(self):
        numbers = support_numbers(ADAPTERS)
        self.assertEqual(numbers["canonical_total"], 28)
        for name in ADAPTERS:
            with self.subTest(adapter=name):
                self.assertEqual(numbers[name]["total"], 28)
                self.assertEqual(numbers[name]["groups"]["appearance"], {"supported": 12, "total": 14})
                self.assertEqual(numbers[name]["groups"]["voice"], {"supported": 0, "total": 4})


class MatrixCarriesParameterCoverageTests(unittest.TestCase):
    def test_matrix_has_the_canonical_parameter_set(self):
        matrix = support_matrix()
        self.assertEqual(matrix["parameters"]["canonical"], list(CANONICAL_PARAMETER_IDS))
        self.assertEqual(
            sorted(matrix["parameters"]["groups"]), sorted(PARAMETER_GROUPS)
        )
        for group, ids in matrix["parameters"]["groups"].items():
            self.assertEqual(ids, list(parameters_in_group(group)))

    def test_matrix_reports_parameter_support_per_adapter(self):
        matrix = support_matrix()
        for row in matrix["adapters"]:
            with self.subTest(adapter=row["adapter"]):
                self.assertEqual(row["parameters"]["total"], 28)
                self.assertEqual(row["parameters"]["supported"], 12)
                self.assertEqual(len(row["parameters"]["groups"]["appearance"]), 12)
                self.assertEqual(row["parameters"]["groups"]["voice"], [])

    def test_committed_matrix_matches_generated_parameters(self):
        committed = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
        self.assertEqual(committed["parameters"], support_matrix()["parameters"])

    def test_report_line_carries_parameter_numbers(self):
        out = ADAPTERS["flux"].build_input(load_genome(FULL_GENOME), RenderRequest())
        line = report_line(out)
        self.assertIn("parameters 12/28 present", line)


if __name__ == "__main__":
    unittest.main()
