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
from sid_render_adapters.capabilities import (
    adapter_support,
    parameter_line,
    report_line,
    support_matrix,
)
from sid_render_adapters.parameters import (
    PARAMETER_PATHS,
    coverage_line,
    parameter_coverage,
    present_parameters,
    support_numbers,
)

MATRIX_PATH = pathlib.Path(__file__).resolve().parents[1] / "docs" / "support-matrix.json"

# The still-image lanes share the appearance/personality/animation mapping this
# suite describes. The talking lane (``lipsync``) maps only the voice profile
# reference by design and is exercised in ``tests/test_lipsync.py``.
STILL_ADAPTERS = {
    name: adapter for name, adapter in ADAPTERS.items() if name in ("flux", "zimage")
}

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
        self.assertEqual(report["honoured"], 15)
        self.assertEqual(report["refused"], 13)
        self.assertAlmostEqual(report["coverage"], 15 / 28)
        self.assertEqual(
            sorted(report["honoured_ids"] + report["refused_ids"]),
            sorted(CANONICAL_PARAMETER_IDS),
        )
        self.assertEqual(report["groups"]["appearance"]["coverage"], 12 / 14)
        self.assertEqual(report["groups"]["personality"]["coverage"], 2 / 4)
        self.assertEqual(report["groups"]["voice"]["present"], 4)
        self.assertEqual(report["groups"]["animation"]["present"], 6)
        self.assertEqual(report["groups"]["animation"]["coverage"], 1 / 6)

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
            "flux: parameters 15/28 present honoured (declared 15/28 canonical; "
            "appearance 12/14, personality 2/4, voice 0/4, animation 1/6)",
        )

    def test_support_numbers_are_per_adapter_and_group(self):
        numbers = support_numbers(ADAPTERS)
        self.assertEqual(numbers["canonical_total"], 28)
        for name in STILL_ADAPTERS:
            with self.subTest(adapter=name):
                self.assertEqual(numbers[name]["total"], 28)
                self.assertEqual(numbers[name]["groups"]["appearance"], {"supported": 12, "total": 14})
                self.assertEqual(numbers[name]["groups"]["voice"], {"supported": 0, "total": 4})
                self.assertEqual(
                    numbers[name]["groups"]["personality"],
                    {"supported": 2 if name == "flux" else 1, "total": 4},
                )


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
            if row["adapter"] not in STILL_ADAPTERS:
                continue
            with self.subTest(adapter=row["adapter"]):
                self.assertEqual(row["parameters"]["total"], 28)
                expected = 15 if row["adapter"] == "flux" else 14
                self.assertEqual(row["parameters"]["supported"], expected)
                self.assertEqual(len(row["parameters"]["groups"]["appearance"]), 12)
                self.assertEqual(
                    row["parameters"]["groups"]["personality"],
                    ["personality.energy", "personality.formality"]
                    if row["adapter"] == "flux"
                    else ["personality.formality"],
                )
                self.assertEqual(row["parameters"]["groups"]["voice"], [])

    def test_committed_matrix_matches_generated_parameters(self):
        committed = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
        self.assertEqual(committed["parameters"], support_matrix()["parameters"])

    def test_report_line_carries_parameter_numbers(self):
        out = ADAPTERS["flux"].build_input(load_genome(FULL_GENOME), RenderRequest())
        line = report_line(out)
        self.assertIn("parameters 15/28 present", line)


if __name__ == "__main__":
    unittest.main()


class PersonalityMappingTests(unittest.TestCase):
    """Item 1: the next canonical group is *mapped*, not just counted."""

    def genome(self, **personality):
        return load_genome(
            {
                "schema_version": "sid-character-genome/1.0",
                "age": 30,
                "personality": personality,
            }
        )

    def test_energy_changes_the_presence_field_of_flux(self):
        prompts = {
            level: ADAPTERS["flux"]
            .build_input(self.genome(energy=level), RenderRequest())
            .prompt
            for level in ("low", "medium", "high")
        }
        self.assertIn("calm, quiet presence", prompts["low"])
        self.assertIn("relaxed, even presence", prompts["medium"])
        self.assertIn("energetic, animated presence", prompts["high"])
        self.assertEqual(len(set(prompts.values())), 3)

    def test_formality_changes_the_register_field_of_both_adapters(self):
        for name in STILL_ADAPTERS:
            with self.subTest(adapter=name):
                adapter = ADAPTERS[name]
                casual = adapter.build_input(self.genome(formality="casual"), RenderRequest())
                formal = adapter.build_input(self.genome(formality="formal"), RenderRequest())
                self.assertIn("casual styling and relaxed attire", casual.prompt)
                self.assertIn("formal attire and composed bearing", formal.prompt)
                self.assertNotEqual(casual.prompt, formal.prompt)
                self.assertIn("personality.formality", adapter.supported_parameters)

    def test_a_mapped_personality_parameter_is_counted_as_honoured(self):
        # age is mapped by both lanes, so honoured counts include it
        for name, personality_expected, total_expected in (
            ("flux", 2, 3),
            ("zimage", 1, 2),
        ):
            with self.subTest(adapter=name):
                out = ADAPTERS[name].build_input(
                    self.genome(energy="high", formality="formal"), RenderRequest()
                )
                report = out.parameter_report
                self.assertEqual(report["honoured"], total_expected)
                self.assertEqual(
                    report["groups"]["personality"]["honoured"], personality_expected
                )
                self.assertIn("personality.formality", report["honoured_ids"])
                if name == "zimage":
                    self.assertIn("personality.energy", report["refused_ids"])

    def test_a_refused_personality_parameter_never_reaches_the_prompt(self):
        out = ADAPTERS["flux"].build_input(
            self.genome(humour="bitingly dry", temperament="serene"), RenderRequest()
        )
        self.assertNotIn("bitingly dry", out.prompt)
        self.assertNotIn("serene", out.prompt)
        self.assertIn("personality.humour", out.parameter_report["refused_ids"])
        self.assertIn("personality.temperament", out.parameter_report["refused_ids"])

    def test_an_unmapped_personality_value_is_refused_not_guessed(self):
        out = ADAPTERS["flux"].build_input(
            self.genome(formality="regal"), RenderRequest()
        )
        # "regal" is not a canonical value: nothing is invented for the prompt.
        self.assertNotIn("regal", out.prompt)
        self.assertNotIn("regal attire", out.prompt)


class RefusalReportingTests(unittest.TestCase):
    """Item 2: every present, unsupported parameter is refused by name."""

    def test_every_refusal_carries_a_reason(self):
        for name, adapter in ADAPTERS.items():
            out = adapter.build_input(load_genome(FULL_GENOME), RenderRequest())
            details = out.parameter_report["refused_details"]
            with self.subTest(adapter=name):
                self.assertEqual(len(details), out.parameter_report["refused"])
                for item in details:
                    self.assertTrue(item["parameter"].startswith(item["parameter"].split(".")[0] + "."))
                    self.assertTrue(item["reason"].strip(), item)
                self.assertEqual(
                    [d["parameter"] for d in details],
                    out.parameter_report["refused_ids"],
                )

    def test_a_parameter_no_adapter_supports_is_refused_everywhere(self):
        unsupported_by_all = {
            "personality.humour",
            "voice.pitch",
            "voice.rate",
            "voice.accent",
        }
        for name, adapter in STILL_ADAPTERS.items():
            out = adapter.build_input(load_genome(FULL_GENOME), RenderRequest())
            with self.subTest(adapter=name):
                self.assertTrue(unsupported_by_all.isdisjoint(adapter.supported_parameters))
                for pid in sorted(unsupported_by_all):
                    self.assertIn(pid, out.parameter_report["refused_ids"])

    def test_parameter_line_names_each_refusal_with_its_reason(self):
        genome = load_genome(
            {
                "schema_version": "sid-character-genome/1.0",
                "age": 30,
                "personality": {"energy": "high", "humour": "dry"},
                "voice": {"profile_hash": "v" * 64},
            }
        )
        out = ADAPTERS["flux"].build_input(genome, RenderRequest())
        self.assertEqual(
            parameter_line(out),
            "flux: parameters 2/4 honoured, refused 2: "
            "personality.humour [humour is behaviour over time; a single frame "
            "has no channel for it], voice.profile_ref [audio DNA reference: "
            "bound as a voice binding, never rendered as pixels]",
        )

    def test_a_newly_registered_parameter_is_refused_not_omitted(self):
        """A registry addition shows up as refused without touching adapters."""
        from sid_render_adapters import contract as contract_module
        from sid_render_adapters import parameters as parameters_module

        original_paths = parameters_module.PARAMETER_PATHS.copy()
        original_ids = parameters_module.CANONICAL_PARAMETER_IDS
        original_contract_ids = contract_module.CANONICAL_PARAMETER_IDS
        new_id = "appearance.tattoo"
        try:
            parameters_module.PARAMETER_PATHS[new_id] = ("skin", "tattoo")
            parameters_module.CANONICAL_PARAMETER_IDS = (
                original_ids + (new_id,)
            )
            contract_module.CANONICAL_PARAMETER_IDS = (
                original_contract_ids + (new_id,)
            )
            genome = load_genome(
                {
                    "schema_version": "sid-character-genome/1.0",
                    "age": 30,
                    "skin": {"tone": "fair", "tattoo": "sleeve"},
                }
            )
            out = ADAPTERS["flux"].build_input(genome, RenderRequest())
            report = out.parameter_report
            self.assertIn(new_id, report["refused_ids"])
            self.assertIn(
                new_id, [d["parameter"] for d in report["refused_details"]]
            )
            self.assertIn(new_id, parameter_line(out))
        finally:
            parameters_module.PARAMETER_PATHS.clear()
            parameters_module.PARAMETER_PATHS.update(original_paths)
            parameters_module.CANONICAL_PARAMETER_IDS = original_ids
            contract_module.CANONICAL_PARAMETER_IDS = original_contract_ids

    def test_matrix_lists_every_unmapped_parameter_with_a_reason(self):
        matrix = support_matrix()
        for row in matrix["adapters"]:
            adapter = ADAPTERS[row["adapter"]]
            with self.subTest(adapter=row["adapter"]):
                listed = {item["parameter"] for item in row["parameters"]["unsupported"]}
                expected = set(CANONICAL_PARAMETER_IDS) - set(adapter.supported_parameters)
                self.assertEqual(listed, expected)
                for item in row["parameters"]["unsupported"]:
                    self.assertTrue(item["reason"].strip(), item)

    def test_matrix_check_refuses_a_stale_file(self):
        import tempfile

        from sid_render_adapters.capabilities import render_matrix_json

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            handle.write('{"schema": "stale"}\n')
            path = handle.name
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(
                    __import__(
                        "sid_render_adapters.capabilities", fromlist=["main"]
                    ).main(["--check", path]),
                    1,
                )
        finally:
            pathlib.Path(path).unlink()


class AnimationMappingTests(unittest.TestCase):
    """Item 2: the 0/6 animation group, mapped or refused by name."""

    FULL_MOTION = {
        "posture": "upright",
        "gait": "measured stride",
        "gesture_set": "open-handed",
        "idle_motion": "subtle sway",
        "blink_rate": 15,
    }

    def genome(self, **motion):
        return load_genome(
            {
                "schema_version": "sid-character-genome/1.0",
                "age": 30,
                "motion": motion,
                "expressions": {"range": ["neutral", "warm smile"]},
            }
        )

    def test_posture_reaches_the_prompt_of_both_still_lanes(self):
        for name in STILL_ADAPTERS:
            with self.subTest(adapter=name):
                out = ADAPTERS[name].build_input(
                    self.genome(posture="upright"), RenderRequest()
                )
                self.assertIn("upright posture", out.prompt)
                self.assertIn("animation.posture", out.parameter_report["honoured_ids"])

    def test_posture_changes_the_prompt(self):
        seated = ADAPTERS["flux"].build_input(self.genome(posture="seated"), RenderRequest())
        upright = ADAPTERS["flux"].build_input(self.genome(posture="upright"), RenderRequest())
        self.assertNotEqual(seated.prompt, upright.prompt)
        self.assertIn("seated posture", seated.prompt)

    def test_the_temporal_animation_parameters_never_reach_a_still_prompt(self):
        genome = self.genome(**self.FULL_MOTION)
        for name in ADAPTERS:
            with self.subTest(adapter=name):
                out = ADAPTERS[name].build_input(genome, RenderRequest())
                for fragment in ("measured stride", "open-handed", "subtle sway"):
                    self.assertNotIn(fragment, out.prompt)
                self.assertEqual(
                    set(out.parameter_report["refused_ids"]) & {
                        "animation.gait",
                        "animation.gesture_set",
                        "animation.idle_motion",
                        "animation.blink_rate",
                        "animation.expression_range",
                    },
                    {
                        "animation.gait",
                        "animation.gesture_set",
                        "animation.idle_motion",
                        "animation.blink_rate",
                        "animation.expression_range",
                    },
                )

    def test_every_refused_animation_parameter_carries_the_renderer_wording(self):
        genome = self.genome(**self.FULL_MOTION)
        out = ADAPTERS["flux"].build_input(genome, RenderRequest())
        details = {d["parameter"]: d["reason"] for d in out.parameter_report["refused_details"]}
        self.assertEqual(
            details["animation.gait"],
            "no current adapter has a gait channel: needs a temporal (video) lane",
        )
        self.assertEqual(
            details["animation.gesture_set"],
            "no current adapter has a gesture channel: a gesture set is a vocabulary over time",
        )
        self.assertEqual(
            details["animation.idle_motion"],
            "no current adapter has an idle-motion channel: needs a temporal (video) lane",
        )
        self.assertEqual(
            details["animation.expression_range"],
            "expression range is a sequence; a still frame renders one expression",
        )
        self.assertEqual(
            details["animation.blink_rate"],
            "blink rate is temporal; a still frame has no blink",
        )

    def test_animation_group_numbers_are_one_of_six_for_both_lanes(self):
        genome = self.genome(**self.FULL_MOTION)
        for name in STILL_ADAPTERS:
            with self.subTest(adapter=name):
                report = ADAPTERS[name].build_input(genome, RenderRequest()).parameter_report
                self.assertEqual(report["groups"]["animation"]["present"], 6)
                self.assertEqual(report["groups"]["animation"]["honoured"], 1)
                self.assertEqual(report["groups"]["animation"]["refused"], 5)
                self.assertAlmostEqual(report["groups"]["animation"]["coverage"], 1 / 6)

    def test_parameter_line_for_animation_is_exact(self):
        out = ADAPTERS["zimage"].build_input(
            self.genome(posture="upright", gait="measured stride"), RenderRequest()
        )
        self.assertEqual(
            parameter_line(out),
            "zimage: parameters 2/4 honoured, refused 2: animation.gait [no current "
            "adapter has a gait channel: needs a temporal (video) lane], "
            "animation.expression_range [expression range is a sequence; a still "
            "frame renders one expression]",
        )

    def test_the_matrix_says_which_parameters_no_adapter_can_honour(self):
        matrix = support_matrix()
        unsupported = {
            item["parameter"]: item["reason"]
            for item in matrix["parameters"]["unsupported_by_all"]
        }
        union = set()
        for adapter in ADAPTERS.values():
            union |= set(adapter.supported_parameters)
        self.assertEqual(set(unsupported), set(CANONICAL_PARAMETER_IDS) - union)
        # posture is mapped by both lanes; the five temporal ones are named here
        self.assertNotIn("animation.posture", unsupported)
        for pid in (
            "animation.gait",
            "animation.gesture_set",
            "animation.idle_motion",
            "animation.expression_range",
            "animation.blink_rate",
        ):
            self.assertIn(pid, unsupported)
            self.assertTrue(unsupported[pid].strip())
