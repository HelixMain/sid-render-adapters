"""Lip-sync / talking-head premium-lane adapter contract.

Proves: the capability declaration states honest availability word for word,
a missing runtime/weights is a named refusal (never fake frames), registry
selection refuses disabled/unknown roles by name, swapping the registry leaves
identity hashes untouched, and no credential value is ever resolved or printed.
"""

import json
import os
import pathlib
import tempfile
import unittest
from unittest import mock

from sid_render_adapters import (
    FREE_ROUTE_REASON_TEMPLATE,
    LIPSYNC_ADAPTER_VERSION,
    LipSyncAdapter,
    LipSyncUnavailable,
    PREMIUM_LIPSYNC_ADAPTERS,
    RenderRequest,
    capability_declaration,
    compute_manifest_hash,
    free_local_route,
    load_genome,
    probe_runtime,
)
from sid_render_adapters.adapters import ADAPTERS, get_adapter
from sid_render_adapters.adapters.lipsync import FENCES
from sid_render_adapters.providers import (
    PROVIDER_REGISTRY_SCHEMA,
    AdapterDisabled,
    DispatchResult,
    ProviderDocument,
    ProviderError,
    ProviderRegistry,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]

GENOME = {
    "schema_version": "sid-character-genome/1.0",
    "age": 31,
    "face": {"eyes": {"color": "green"}},
    "hair": {"color": "auburn"},
    "voice": {"profile_hash": "v" * 64},
}
GENOME["manifest_hash"] = compute_manifest_hash(GENOME)

# The talking lane consumes the voice reference; identity/portrait traits are
# rendered by the image lane, so the dispatch fixture carries only voice here.
VOICE_ONLY_GENOME = {
    "schema_version": "sid-character-genome/1.0",
    "voice": {"profile_hash": "v" * 64},
}
VOICE_ONLY_GENOME["manifest_hash"] = compute_manifest_hash(VOICE_ONLY_GENOME)


def document(**overrides):
    doc = {
        "schema": PROVIDER_REGISTRY_SCHEMA,
        "company": "acme",
        "project": "launch",
        "adapters": {
            "flux": {"enabled": True, "credential_ref": "vault:acme/flux"},
            "zimage": {"enabled": True},
            "lipsync": {"enabled": False, "credential_ref": "vault:acme/lipsync"},
        },
        "roles": {
            "final": {"adapter": "flux"},
            "draft": {"adapter": "zimage"},
            "talking": {"adapter": "lipsync"},
        },
    }
    doc.update(overrides)
    return doc


class CapabilityDeclarationTests(unittest.TestCase):
    def test_free_local_route_is_declared_unavailable_with_exact_wording(self):
        route = free_local_route()
        probe = probe_runtime()
        expected_missing = probe.missing() + ("inference backend",)
        expected = FREE_ROUTE_REASON_TEMPLATE.format(
            missing=", ".join(expected_missing)
        )
        self.assertFalse(route.available)
        self.assertEqual(route.lane, "free_local")
        self.assertEqual(route.route, "lipsync")
        self.assertEqual(route.reason, expected)
        self.assertTrue(route.reason.strip())
        # The declaration names the free options it checked and the policy.
        self.assertIn("MuseTalk", route.reason)
        self.assertIn("EchoMimic", route.reason)
        self.assertIn("bundled or fetched", route.reason)
        self.assertIn("no placeholder frames are emitted", route.reason)
        # This host has none of the local runtime pieces.
        self.assertIn("weights", probe.missing())
        self.assertIn("torch", probe.missing())
        self.assertIn("cuda", probe.missing())

    def test_a_checkpoint_path_that_does_not_exist_is_still_reported_missing(self):
        route = free_local_route("/nonexistent/lipsync/checkpoint.onnx")
        self.assertFalse(route.available)
        self.assertFalse(route.probe.weights_present)
        self.assertIn("weights", route.probe.missing())

    def test_capability_declaration_shape_and_fences(self):
        declaration = capability_declaration()
        self.assertEqual(declaration["schema"], "sid-render/lipsync-capability/1")
        self.assertEqual(declaration["adapter"], "lipsync")
        self.assertEqual(declaration["adapter_version"], LIPSYNC_ADAPTER_VERSION)
        self.assertEqual(declaration["lane"], "premium")
        self.assertFalse(declaration["free_local_route"]["available"])
        self.assertEqual(
            declaration["free_local_route"]["reason"],
            free_local_route().reason,
        )
        self.assertIn("LipSyncUnavailable", declaration["frames_without_runtime"])
        self.assertIn("never faked", declaration["frames_without_runtime"])
        fences = " | ".join(declaration["fences"])
        for needle in ("InsightFace", "non-commercial", "GPL", "never fetched"):
            self.assertIn(needle, fences)
        self.assertEqual(declaration["fences"], list(FENCES))

    def test_premium_lipsync_providers_are_declared_off_with_references_only(self):
        self.assertTrue(PREMIUM_LIPSYNC_ADAPTERS)
        for adapter_id, entry in PREMIUM_LIPSYNC_ADAPTERS.items():
            with self.subTest(adapter=adapter_id):
                self.assertIs(entry["enabled"], False)
                self.assertIn("vault reference only", entry["credential"])
                self.assertNotIn("api_key", entry)
                self.assertNotIn("token", entry)

    def test_example_registry_declares_the_talking_lane_disabled(self):
        example = json.loads(
            (ROOT / "docs" / "provider-registry.example.json").read_text(
                encoding="utf-8"
            )
        )
        parsed = ProviderDocument.from_mapping(example)
        self.assertIs(parsed.adapters["lipsync"].enabled, False)
        self.assertEqual(parsed.adapters["lipsync"].credential_ref, "vault:acme/lipsync")
        self.assertEqual(parsed.roles["talking"].adapter_id, "lipsync")


class NamedRefusalTests(unittest.TestCase):
    def test_registered_in_the_port_and_returns_a_job_spec_not_frames(self):
        self.assertIsInstance(get_adapter("lipsync"), LipSyncAdapter)
        self.assertIs(ADAPTERS["lipsync"].__class__, LipSyncAdapter)
        out = ADAPTERS["lipsync"].build_input(
            load_genome(VOICE_ONLY_GENOME),
            RenderRequest(reference_images=("portrait.png",), num_frames=24),
        )
        self.assertIs(out.conditioning["frames_produced"], False)
        self.assertIs(out.conditioning["runtime_available"], False)
        self.assertIn("weights", out.conditioning["runtime_missing"])
        self.assertEqual(out.genome_hash, load_genome(VOICE_ONLY_GENOME).genome_hash)
        self.assertEqual(out.reference_images, ("portrait.png",))
        self.assertEqual(
            out.parameter_report["honoured_ids"], ["voice.profile_ref"]
        )

    def test_render_frames_refuses_by_name_when_weights_and_runtime_absent(self):
        adapter = ADAPTERS["lipsync"]
        genome = load_genome(VOICE_ONLY_GENOME)
        with self.assertRaises(LipSyncUnavailable) as ctx:
            adapter.render_frames(genome, RenderRequest(reference_images=("p.png",)))
        message = str(ctx.exception)
        for item in ("weights", "torch", "cuda", "inference backend"):
            self.assertIn(item, message)
        self.assertIn("No frames were produced", message)
        self.assertIn("never fetched or bundled", message)
        self.assertIn("no placeholder frames are emitted", message)
        self.assertEqual(ctx.exception.missing[-1], "inference backend")

    def test_render_frames_with_a_nonexistent_checkpoint_path_is_refused(self):
        with self.assertRaises(LipSyncUnavailable) as ctx:
            ADAPTERS["lipsync"].render_frames(
                load_genome(VOICE_ONLY_GENOME),
                weights_path="/var/lib/openbot/no-such-weights.bin",
            )
        self.assertIn("weights", ctx.exception.missing)
        self.assertIn("weights", str(ctx.exception))

    def test_face_traits_present_in_the_genome_are_reported_not_dropped(self):
        out = ADAPTERS["lipsync"].build_input(load_genome(GENOME), RenderRequest())
        refused = {trait.name: trait.reason for trait in out.unsupported}
        self.assertIn("face", refused)
        self.assertIn("hair", refused)
        self.assertTrue(all(reason.strip() for reason in refused.values()))
        self.assertIn("voice", ADAPTERS["lipsync"].supported_traits)


class RegistryLaneTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = pathlib.Path(self._tmp.name) / "registry.json"

    def write(self, data):
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def test_disabled_lipsync_is_refused_by_name(self):
        self.write(document())
        registry = ProviderRegistry(self.path)
        with self.assertRaises(AdapterDisabled) as ctx:
            registry.dispatch(VOICE_ONLY_GENOME, "talking")
        message = str(ctx.exception)
        self.assertIn("'talking'", message)
        self.assertIn("'lipsync'", message)
        self.assertIn("disabled", message)
        self.assertIn("does not fall back", message)

    def test_unknown_talking_role_is_refused_with_known_roles(self):
        self.write(document())
        registry = ProviderRegistry(self.path)
        with self.assertRaises(ProviderError) as ctx:
            registry.dispatch(VOICE_ONLY_GENOME, "vtuber")
        message = str(ctx.exception)
        self.assertIn("vtuber", message)
        self.assertIn("talking", message)

    def test_swapping_the_registry_leaves_identity_hashes_unchanged(self):
        doc_a = document()
        doc_a["adapters"]["lipsync"]["enabled"] = True
        self.write(doc_a)
        registry = ProviderRegistry(self.path)
        genome = load_genome(VOICE_ONLY_GENOME)

        before = registry.dispatch(genome, "talking")
        self.assertIsInstance(before, DispatchResult)
        self.assertEqual(before.adapter_id, "lipsync")
        self.assertEqual(before.model_input.genome_hash, genome.genome_hash)
        self.assertEqual(genome.manifest_hash, VOICE_ONLY_GENOME["manifest_hash"])

        # Swap the provider behind the same role by editing the document only.
        doc_b = document()
        doc_b["adapters"]["lipsync"] = {
            "enabled": True,
            "credential_ref": "vault:acme/lipsync-premium",
        }
        doc_b["roles"]["talking"]["credential_ref"] = "vault:acme/heygen-override"
        self.write(doc_b)
        after = registry.dispatch(genome, "talking")  # same registry object

        self.assertEqual(after.adapter_id, "lipsync")
        self.assertNotEqual(before.registry_digest, after.registry_digest)
        self.assertEqual(before.credential_ref, "vault:acme/lipsync")
        self.assertEqual(after.credential_ref, "vault:acme/heygen-override")
        # Identity and compatibility numbers are untouched by the swap.
        self.assertEqual(before.model_input.genome_hash, after.model_input.genome_hash)
        self.assertEqual(
            before.model_input.genome_hash, genome.genome_hash
        )
        self.assertEqual(genome.manifest_hash, VOICE_ONLY_GENOME["manifest_hash"])
        self.assertEqual(
            before.model_input.parameter_report, after.model_input.parameter_report
        )
        self.assertEqual(
            compute_manifest_hash(VOICE_ONLY_GENOME),
            VOICE_ONLY_GENOME["manifest_hash"],
        )

    def test_swapping_adapters_across_lanes_keeps_the_genome_hash(self):
        doc_a = document()
        doc_a["adapters"]["lipsync"]["enabled"] = True
        self.write(doc_a)
        registry = ProviderRegistry(self.path)
        genome = load_genome(VOICE_ONLY_GENOME)
        talking = registry.dispatch(genome, "talking")

        doc_b = document()
        doc_b["roles"]["talking"] = {"adapter": "zimage", "allow_partial": True}
        self.write(doc_b)
        still = registry.dispatch(genome, "talking")

        self.assertEqual(talking.adapter_id, "lipsync")
        self.assertEqual(still.adapter_id, "zimage")
        self.assertEqual(
            talking.model_input.genome_hash, still.model_input.genome_hash
        )
        self.assertEqual(talking.model_input.genome_hash, genome.genome_hash)


class CredentialDisciplineTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = pathlib.Path(self._tmp.name) / "registry.json"

    def test_no_credential_value_is_resolved_or_printed(self):
        secret_value = "env-value-for-heygen-that-must-not-appear"
        doc = document()
        doc["adapters"]["lipsync"] = {
            "enabled": True,
            "credential_ref": "env:ACME_SID_TEST_HEYGEN_TOKEN",
        }
        self.path.write_text(json.dumps(doc), encoding="utf-8")

        guarded = "ACME_SID_TEST_HEYGEN_TOKEN"

        class ExplodingEnviron(dict):
            # CUDA_VISIBLE_DEVICES is a host probe, not a credential; only a
            # read of the credential-bearing name counts as resolving a value.
            def __getitem__(self, key):
                if key == guarded:  # pragma: no cover - must not run
                    raise AssertionError(f"the registry resolved an env value: {key}")
                return dict.__getitem__(self, key)

            def get(self, key, default=None):
                if key == guarded:  # pragma: no cover - must not run
                    raise AssertionError(f"the registry resolved an env value: {key}")
                return dict.get(self, key, default)

        def exploding_getenv(key, default=None):
            if key == guarded:  # pragma: no cover - must not run
                raise AssertionError(f"os.getenv was called for {key}")
            return os.environ.get(key, default) if os.environ is not None else default

        os.environ["ACME_SID_TEST_HEYGEN_TOKEN"] = secret_value
        try:
            with mock.patch("os.environ", ExplodingEnviron()), mock.patch(
                "os.getenv", exploding_getenv
            ):
                registry = ProviderRegistry(self.path)
                result = registry.dispatch(VOICE_ONLY_GENOME, "talking")
                declaration = capability_declaration()
                path_reason = free_local_route().reason
        finally:
            del os.environ["ACME_SID_TEST_HEYGEN_TOKEN"]

        self.assertEqual(result.credential_ref, "env:ACME_SID_TEST_HEYGEN_TOKEN")
        blob = json.dumps(
            {
                "model_input": result.model_input.to_dict(),
                "declaration": declaration,
                "reason": path_reason,
                "result": repr(result),
            },
            default=str,
        )
        self.assertNotIn(secret_value, blob)
        self.assertNotIn(secret_value, str(result.model_input.to_dict()))


if __name__ == "__main__":
    unittest.main()
