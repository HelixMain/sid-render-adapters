"""Provider selection through a registry document (§8, item 1).

Proves: the adapter comes from the document, the document is read at job time
(swap without restart), the genome hashes are unchanged by the swap, and every
bad configuration is refused by name instead of falling back to another adapter.
"""

import json
import pathlib
import tempfile
import unittest

from sid_render_adapters import RenderRequest, compute_manifest_hash, load_genome
from sid_render_adapters.adapters import ADAPTERS
from sid_render_adapters.providers import (
    PROVIDER_REGISTRY_SCHEMA,
    AdapterDisabled,
    AdapterUnavailable,
    CapabilityRefusal,
    DispatchResult,
    ProviderDocument,
    ProviderError,
    ProviderRegistry,
    RegistryDocumentError,
    TenancyError,
    load_registry,
)

GENOME = {
    "schema_version": "sid-character-genome/1.0",
    "age": 31,
    "face": {"eyes": {"color": "green"}},
    "hair": {"color": "auburn"},
}
GENOME["manifest_hash"] = compute_manifest_hash(GENOME)

GENOME_WITH_CLOTHING = {
    "schema_version": "sid-character-genome/1.0",
    "age": 31,
    "face": {"eyes": {"color": "green"}},
    "clothing": {"top": "linen shirt"},
}


def document(**overrides):
    doc = {
        "schema": PROVIDER_REGISTRY_SCHEMA,
        "company": "acme",
        "project": "launch",
        "adapters": {
            "flux": {"enabled": True, "credential_ref": "vault:acme/flux"},
            "zimage": {"enabled": True},
        },
        "roles": {"final": {"adapter": "flux"}, "draft": {"adapter": "zimage"}},
    }
    doc.update(overrides)
    return doc


class RegistryFileTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = pathlib.Path(self._tmp.name) / "registry.json"

    def write(self, data):
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return self.path

    def registry(self, data=None):
        self.write(data or document())
        return ProviderRegistry(self.path)


class DocumentValidationTests(RegistryFileTestCase):
    def test_a_complete_document_is_accepted(self):
        document_obj = ProviderDocument.from_mapping(document())
        self.assertEqual(document_obj.company, "acme")
        self.assertEqual(sorted(document_obj.roles), ["draft", "final"])
        self.assertEqual(
            document_obj.adapters["flux"].credential_ref, "vault:acme/flux"
        )
        self.assertEqual(len(document_obj.digest), 64)

    def test_the_schema_is_enforced(self):
        with self.assertRaises(RegistryDocumentError):
            ProviderDocument.from_mapping(document(schema="something/else"))

    def test_company_and_project_are_required(self):
        for field in ("company", "project"):
            with self.subTest(field=field):
                doc = document()
                doc[field] = ""
                with self.assertRaises(RegistryDocumentError):
                    ProviderDocument.from_mapping(doc)

    def test_a_credential_value_is_refused(self):
        doc = document()
        doc["adapters"]["flux"]["credential_ref"] = "sk-live-abcdef123456"
        with self.assertRaises(RegistryDocumentError) as ctx:
            ProviderDocument.from_mapping(doc)
        self.assertIn("store a reference, never a value", str(ctx.exception))
        self.assertNotIn("sk-live-abcdef123456", str(ctx.exception))

    def test_a_secret_key_is_refused_by_name(self):
        for key in ("token", "api_key", "secret", "password", "credential"):
            with self.subTest(key=key):
                doc = document()
                doc["adapters"]["flux"][key] = "whatever"
                with self.assertRaises(RegistryDocumentError) as ctx:
                    ProviderDocument.from_mapping(doc)
                self.assertIn(key, str(ctx.exception))

    def test_an_unknown_key_is_refused(self):
        doc = document()
        doc["roles"]["final"]["fallback_adapter"] = "zimage"
        with self.assertRaises(RegistryDocumentError):
            ProviderDocument.from_mapping(doc)

    def test_required_parameters_must_be_canonical(self):
        doc = document()
        doc["roles"]["final"]["required_parameters"] = ["animation.gait", "face.vibes"]
        with self.assertRaises(RegistryDocumentError) as ctx:
            ProviderDocument.from_mapping(doc)
        self.assertIn("face.vibes", str(ctx.exception))

    def test_at_least_one_adapter_and_one_role_are_required(self):
        for field in ("adapters", "roles"):
            with self.subTest(field=field):
                doc = document()
                doc[field] = {}
                with self.assertRaises(RegistryDocumentError):
                    ProviderDocument.from_mapping(doc)

    def test_a_missing_file_is_a_named_error(self):
        registry = ProviderRegistry(pathlib.Path(self._tmp.name) / "absent.json")
        with self.assertRaises(RegistryDocumentError):
            registry.document()

    def test_invalid_json_is_a_named_error(self):
        self.path.write_text("{not json", encoding="utf-8")
        with self.assertRaises(RegistryDocumentError):
            ProviderRegistry(self.path).document()


class ResolutionTests(RegistryFileTestCase):
    def test_a_role_resolves_to_its_configured_adapter(self):
        registry = self.registry()
        binding, adapter = registry.resolve("final")
        self.assertEqual(binding.adapter_id, "flux")
        self.assertEqual(adapter.name, "flux")

    def test_an_unknown_role_is_refused_with_the_known_roles(self):
        registry = self.registry()
        with self.assertRaises(ProviderError) as ctx:
            registry.resolve("cinematic")
        self.assertIn("cinematic", str(ctx.exception))
        self.assertIn("final", str(ctx.exception))

    def test_an_absent_adapter_is_refused_by_name(self):
        doc = document()
        doc["roles"]["talking"] = {"adapter": "heygen"}
        registry = self.registry(doc)
        with self.assertRaises(AdapterUnavailable) as ctx:
            registry.dispatch(GENOME, "talking")
        message = str(ctx.exception)
        self.assertIn("heygen", message)
        self.assertIn("not installed", message)
        self.assertIn("does not fall back", message)

    def test_a_disabled_adapter_is_refused_by_name(self):
        doc = document()
        doc["adapters"]["flux"]["enabled"] = False
        registry = self.registry(doc)
        with self.assertRaises(AdapterDisabled) as ctx:
            registry.dispatch(GENOME, "final")
        self.assertIn("disabled", str(ctx.exception))
        self.assertIn("does not fall back", str(ctx.exception))

    def test_another_company_is_refused(self):
        registry = self.registry()
        with self.assertRaises(TenancyError):
            registry.dispatch(GENOME, "final", company="other-co")

    def test_the_matching_company_is_accepted(self):
        result = self.registry().dispatch(GENOME, "final", company="acme")
        self.assertEqual(result.adapter_id, "flux")


class SwapWithoutRestartTests(RegistryFileTestCase):
    def test_the_same_genome_renders_through_two_adapters_by_config_only(self):
        registry = self.registry()
        genome = load_genome(GENOME)
        before = registry.dispatch(genome, "final")

        swapped = document()
        swapped["roles"]["final"]["adapter"] = "zimage"
        self.write(swapped)

        after = registry.dispatch(genome, "final")  # same registry object

        self.assertEqual(before.adapter_id, "flux")
        self.assertEqual(after.adapter_id, "zimage")
        self.assertNotEqual(before.registry_digest, after.registry_digest)
        # identity is untouched by the swap
        self.assertEqual(
            before.model_input.genome_hash, after.model_input.genome_hash
        )
        self.assertEqual(before.model_input.genome_hash, genome.genome_hash)
        self.assertEqual(genome.manifest_hash, GENOME["manifest_hash"])

    def test_the_document_is_read_at_job_time_not_at_construction(self):
        registry = self.registry()
        self.assertEqual(registry.document().roles["final"].adapter_id, "flux")
        swapped = document()
        swapped["roles"]["final"]["adapter"] = "zimage"
        self.write(swapped)
        self.assertEqual(registry.document().roles["final"].adapter_id, "zimage")

    def test_a_broken_edit_fails_the_job_loudly(self):
        registry = self.registry()
        self.assertEqual(registry.dispatch(GENOME, "final").adapter_id, "flux")
        self.path.write_text("{broken", encoding="utf-8")
        with self.assertRaises(RegistryDocumentError):
            registry.dispatch(GENOME, "final")

    def test_roles_can_select_different_adapters_from_one_document(self):
        registry = self.registry()
        final = registry.dispatch(GENOME, "final", request=RenderRequest())
        draft = registry.dispatch(GENOME, "draft")
        self.assertEqual(final.adapter_id, "flux")
        self.assertEqual(draft.adapter_id, "zimage")
        self.assertEqual(final.registry_digest, draft.registry_digest)


class CapabilityRefusalTests(RegistryFileTestCase):
    def test_a_declared_trait_the_adapter_cannot_honour_is_refused(self):
        registry = self.registry()
        with self.assertRaises(CapabilityRefusal) as ctx:
            registry.dispatch(GENOME_WITH_CLOTHING, "final")
        message = str(ctx.exception)
        self.assertIn("role 'final'", message)
        self.assertIn("'flux'", message)
        self.assertIn("clothing", message)
        self.assertIn("no other adapter is tried", message)
        self.assertEqual(ctx.exception.genome_traits, ("clothing",))
        self.assertEqual(ctx.exception.adapter_id, "flux")

    def test_refusal_does_not_fall_back_to_the_other_adapter(self):
        registry = self.registry()
        with self.assertRaises(CapabilityRefusal) as ctx:
            registry.dispatch(GENOME_WITH_CLOTHING, "draft")
        self.assertEqual(ctx.exception.adapter_id, "zimage")
        self.assertNotIn("flux", ctx.exception.adapter_id)

    def test_partial_rendering_needs_an_explicit_role_opt_in(self):
        doc = document()
        doc["roles"]["final"]["allow_partial"] = True
        registry = self.registry(doc)
        result = registry.dispatch(GENOME_WITH_CLOTHING, "final")
        self.assertEqual(result.unsupported, ("clothing",))
        self.assertTrue(result.allow_partial)
        line = result.summary_line()
        self.assertIn("partial", line)
        self.assertIn("clothing", line)

    def test_a_role_requirement_the_adapter_lacks_is_refused(self):
        doc = document()
        doc["roles"]["draft"]["required_traits"] = ["camera_angles"]
        registry = self.registry(doc)
        with self.assertRaises(CapabilityRefusal) as ctx:
            registry.dispatch(GENOME, "draft")
        self.assertEqual(ctx.exception.missing_traits, ("camera_angles",))
        self.assertIn("camera_angles", str(ctx.exception))

    def test_a_role_requirement_satisfied_by_the_adapter_passes(self):
        doc = document()
        doc["roles"]["final"]["required_traits"] = ["camera_angles"]
        doc["roles"]["final"]["required_parameters"] = ["personality.energy"]
        registry = self.registry(doc)
        self.assertEqual(registry.dispatch(GENOME, "final").adapter_id, "flux")

    def test_a_parameter_requirement_the_adapter_lacks_is_refused(self):
        doc = document()
        doc["roles"]["final"]["required_parameters"] = ["animation.gait"]
        registry = self.registry(doc)
        with self.assertRaises(CapabilityRefusal) as ctx:
            registry.dispatch(GENOME, "final")
        self.assertEqual(ctx.exception.missing_parameters, ("animation.gait",))


class CredentialReferenceTests(RegistryFileTestCase):
    def test_dispatch_reports_the_credential_reference_never_a_value(self):
        result = self.registry().dispatch(GENOME, "final")
        self.assertEqual(result.credential_ref, "vault:acme/flux")
        self.assertIsInstance(result, DispatchResult)
        self.assertNotIn("sk-", json.dumps(result.model_input.to_dict()))

    def test_a_role_credential_overrides_the_adapter_entry(self):
        doc = document()
        doc["roles"]["final"]["credential_ref"] = "env:ACME_FLUX_TOKEN"
        result = self.registry(doc).dispatch(GENOME, "final")
        self.assertEqual(result.credential_ref, "env:ACME_FLUX_TOKEN")

    def test_every_allowed_scheme_is_accepted_and_others_refused(self):
        for scheme in ("vault:", "env:", "kms:", "file:"):
            with self.subTest(scheme=scheme):
                doc = document()
                doc["adapters"]["flux"]["credential_ref"] = f"{scheme}acme-ref"
                ProviderDocument.from_mapping(doc)
        doc = document()
        doc["adapters"]["flux"]["credential_ref"] = "plaintext-thing"
        with self.assertRaises(RegistryDocumentError):
            ProviderDocument.from_mapping(doc)

    def test_load_registry_helper_constructs_a_registry(self):
        self.write(document())
        registry = load_registry(self.path)
        self.assertIsInstance(registry, ProviderRegistry)
        self.assertEqual(registry.document().project, "launch")

    def test_custom_adapter_map_is_honoured(self):
        registry = ProviderRegistry(self.path, adapters={"zimage": ADAPTERS["zimage"]})
        self.write(document())
        with self.assertRaises(AdapterUnavailable) as ctx:
            registry.dispatch(GENOME, "final")
        self.assertEqual(ctx.exception.adapter_id, "flux")


if __name__ == "__main__":
    unittest.main()


class CredentialDisciplineTests(RegistryFileTestCase):
    """Item 2: references only, refused by name, never resolved at load."""

    LITERAL_VALUES = (
        "sk-live-51H8xQ2eZvKYlo2C",
        "AKIAIOSFODNN7EXAMPLE",
        "ghp_0123456789abcdefghijklmnopqrstuvwxyz",
        "correct-horse-battery-staple",
        "Bearer abcdef0123456789",
    )

    def test_a_literal_key_under_a_secret_field_is_refused_by_name(self):
        for key in ("api_key", "token", "secret", "password", "credential"):
            for value in self.LITERAL_VALUES:
                with self.subTest(key=key, value=value[:12]):
                    doc = document()
                    doc["adapters"]["flux"][key] = value
                    with self.assertRaises(RegistryDocumentError) as ctx:
                        ProviderDocument.from_mapping(doc)
                    message = str(ctx.exception)
                    self.assertIn(key, message)
                    self.assertIn("credential_ref", message)
                    self.assertNotIn(value, message)  # never echo the value

    def test_a_literal_key_as_credential_ref_is_refused(self):
        for value in self.LITERAL_VALUES:
            with self.subTest(value=value[:12]):
                doc = document()
                doc["adapters"]["flux"]["credential_ref"] = value
                with self.assertRaises(RegistryDocumentError) as ctx:
                    ProviderDocument.from_mapping(doc)
                self.assertIn("reference", str(ctx.exception))

    def test_a_role_cannot_smuggle_a_value_either(self):
        doc = document()
        doc["roles"]["final"]["api_key"] = "sk-live-51H8xQ2eZvKYlo2C"
        with self.assertRaises(RegistryDocumentError) as ctx:
            ProviderDocument.from_mapping(doc)
        self.assertIn("api_key", str(ctx.exception))

    def test_a_credential_reference_is_never_resolved_at_load(self):
        import os
        from unittest import mock

        doc = document()
        doc["adapters"]["flux"]["credential_ref"] = "env:ACME_SID_TEST_PROVIDER_TOKEN"
        self.write(doc)

        class ExplodingEnviron(dict):
            def __getitem__(self, key):  # pragma: no cover - must not run
                raise AssertionError(f"the registry resolved an environment value: {key}")

            def get(self, key, default=None):  # pragma: no cover - must not run
                raise AssertionError(f"the registry resolved an environment value: {key}")

        def exploding_getenv(key, default=None):  # pragma: no cover - must not run
            raise AssertionError(f"os.getenv was called for {key}")

        os.environ["ACME_SID_TEST_PROVIDER_TOKEN"] = "env-value-that-must-not-appear"
        try:
            with mock.patch("os.environ", ExplodingEnviron()), mock.patch(
                "os.getenv", exploding_getenv
            ):
                registry = ProviderRegistry(self.path)
                result = registry.dispatch(GENOME, "final")
        finally:
            del os.environ["ACME_SID_TEST_PROVIDER_TOKEN"]

        self.assertEqual(result.credential_ref, "env:ACME_SID_TEST_PROVIDER_TOKEN")
        self.assertNotIn("env-value-that-must-not-appear", json.dumps(result.model_input.to_dict()))
        self.assertNotIn("env-value-that-must-not-appear", repr(result))

    def test_a_file_reference_is_not_read_at_load(self):
        import io
        from unittest import mock

        doc = document()
        doc["adapters"]["flux"]["credential_ref"] = "file:/etc/hostname"
        self.write(doc)

        opened: list[str] = []
        real_open = io.open

        def recording_open(file, *args, **kwargs):
            opened.append(str(file))
            return real_open(file, *args, **kwargs)

        with mock.patch("io.open", recording_open):
            result = ProviderRegistry(self.path).dispatch(GENOME, "final")

        self.assertEqual(result.credential_ref, "file:/etc/hostname")
        self.assertNotIn("/etc/hostname", opened)
        self.assertEqual(opened, [str(self.path)])

    def test_every_credential_scheme_is_returned_verbatim(self):
        for scheme in ("vault:", "env:", "kms:", "file:"):
            with self.subTest(scheme=scheme):
                doc = document()
                reference = f"{scheme}acme/flux-key"
                doc["adapters"]["flux"]["credential_ref"] = reference
                result = self.registry(doc).dispatch(GENOME, "final")
                self.assertEqual(result.credential_ref, reference)
