"""Per-renderer support matrix (master checklist §4/§8).

The matrix must come from code, not prose: this suite regenerates it and
compares the committed ``docs/support-matrix.json`` byte-for-byte, so an
adapter whose support changes without regenerating fails here. It also
proves the "no silent passthrough" rule trait by trait.
"""

import contextlib
import io
import json
import pathlib
import unittest

from sid_render_adapters import (
    CANONICAL_TRAITS,
    GENOME_TRAITS,
    RenderRequest,
    load_genome,
)
from sid_render_adapters.adapters import ADAPTERS
from sid_render_adapters.capabilities import (
    adapter_support,
    main,
    render_matrix_json,
    support_matrix,
)

MATRIX_PATH = pathlib.Path(__file__).resolve().parents[1] / "docs" / "support-matrix.json"

# A genome that carries every canonical genome trait at once.
FULL_GENOME = {
    "schema_version": "sid-character-genome/1.0",
    "age": 33,
    "manifest_hash": "d" * 64,
    "canonical_parameters": {"style_hint": "editorial"},
    "face": {"eyes": {"color": "blue"}},
    "hair": {"color": "blond"},
    "skin": {"tone": "light"},
    "body": {"build": "tall"},
    "clothing": {"top": "jacket"},
    "accessories": {"glasses": True},
    "expressions": {"smile": "small"},
    "motion": {"gait": "brisk"},
    "voice": {"profile_hash": "e" * 64},
    "geometry": {"format": "vrm-1.0"},
    "textures": {"skin_map": "asset:tex"},
    "rig": {"standard": "humanoid"},
    "verification_thresholds": {"auraface": 0.4},
}

FULL_REQUEST = RenderRequest(
    seed=7,
    reference_images=("ref.png",),
    camera_angles=("front",),
    pose_references=("pose.json",),
    depth_map="depth.png",
    num_frames=2,
)


class SupportMatrixTests(unittest.TestCase):
    def test_committed_matrix_matches_code(self):
        committed = MATRIX_PATH.read_text(encoding="utf-8")
        self.assertEqual(
            committed,
            render_matrix_json(),
            "docs/support-matrix.json is stale: run "
            "`python -m sid_render_adapters.capabilities --write docs/support-matrix.json`",
        )

    def test_matrix_lists_every_registered_adapter(self):
        matrix = support_matrix()
        names = [row["adapter"] for row in matrix["adapters"]]
        self.assertEqual(names, sorted(ADAPTERS))
        self.assertEqual(matrix["canonical_traits"]["all"], list(CANONICAL_TRAITS))

    def test_every_canonical_trait_is_explicitly_supported_or_refused(self):
        for name, adapter in ADAPTERS.items():
            row = adapter_support(adapter)
            covered = row["supported"] + [u["trait"] for u in row["unsupported"]]
            with self.subTest(adapter=name):
                self.assertEqual(sorted(covered), sorted(CANONICAL_TRAITS))
                self.assertEqual(len(covered), len(set(covered)))
                for entry in row["unsupported"]:
                    self.assertTrue(entry["reason"], entry["trait"])

    def test_matrix_is_json_and_deterministic(self):
        text = render_matrix_json()
        self.assertEqual(json.loads(text), json.loads(render_matrix_json()))
        self.assertTrue(text.endswith("\n"))
        # sorted keys -> two runs cannot differ
        self.assertEqual(text, render_matrix_json())

    def test_matrix_shows_the_two_adapters_differ(self):
        rows = {name: adapter_support(a) for name, a in ADAPTERS.items()}
        self.assertNotEqual(rows["flux"]["supported"], rows["zimage"]["supported"])
        self.assertIn("lora", rows["flux"]["supported"])
        self.assertNotIn("lora", rows["zimage"]["supported"])

    def test_no_silent_passthrough_at_runtime(self):
        """Feed every trait at once; each adapter must account for all of it."""
        genome = load_genome(FULL_GENOME)
        present = set(GENOME_TRAITS) | {
            "seed",
            "reference_images",
            "camera_angles",
            "pose_references",
            "depth_map",
            "num_frames",
        }
        for name, adapter in ADAPTERS.items():
            out = adapter.build_input(genome, FULL_REQUEST)
            reported = set(adapter.supported_traits) | {
                trait.name for trait in out.unsupported
            }
            with self.subTest(adapter=name):
                self.assertTrue(present <= reported, present - reported)
                refused = {t.name for t in out.unsupported}
                self.assertIn("clothing", refused)  # the audit's silent drop
                # nothing is claimed supported and refused at the same time
                self.assertFalse(refused & set(adapter.supported_traits))

    def test_matrix_cli_check_exit_codes(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["--check", str(MATRIX_PATH)]), 0)
            self.assertEqual(main(["--check", str(MATRIX_PATH) + ".missing"]), 2)


if __name__ == "__main__":
    unittest.main()
