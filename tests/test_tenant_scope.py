"""Cross-tenant credential references in a provider registry (§13).

A registry document belongs to one company. Before this test the credential
reference was free-form, so a document for `acme` could name
`vault:globex/flux` and dispatch it as its own — a cross-tenant reference with
no refusal. The rule now: a reference that *declares* a namespace must declare
the document's company. References with no declared namespace stay legal, so
host paths and bare names keep working.

Also pins the literal-key rule end to end: the key is named, its value never
appears in the refusal.
"""

import json
import pathlib
import tempfile
import unittest

from sid_render_adapters import compute_manifest_hash
from sid_render_adapters.providers import (
    PROVIDER_REGISTRY_SCHEMA,
    ProviderDocument,
    ProviderRegistry,
    RegistryDocumentError,
    TenancyError,
)

GENOME = {
    "schema_version": "sid-character-genome/1.0",
    "age": 31,
    "face": {"eyes": {"color": "green"}},
    "hair": {"color": "auburn"},
}
GENOME["manifest_hash"] = compute_manifest_hash(GENOME)


def document(adapter_ref=None, role_ref=None):
    doc = {
        "schema": PROVIDER_REGISTRY_SCHEMA,
        "company": "acme",
        "project": "launch",
        "adapters": {
            "flux": {"enabled": True},
            "zimage": {"enabled": True},
        },
        "roles": {"final": {"adapter": "flux"}, "draft": {"adapter": "zimage"}},
    }
    if adapter_ref is not None:
        doc["adapters"]["flux"]["credential_ref"] = adapter_ref
    if role_ref is not None:
        doc["roles"]["final"]["credential_ref"] = role_ref
    return doc


class TenantScopeTests(unittest.TestCase):
    def test_another_tenants_vault_namespace_is_refused(self):
        with self.assertRaises(TenancyError) as ctx:
            ProviderDocument.from_mapping(document(adapter_ref="vault:globex/flux"))
        message = str(ctx.exception)
        self.assertIn("globex", message)
        self.assertIn("acme", message)
        self.assertIn("cross-tenant", message)

    def test_another_tenants_env_prefix_is_refused(self):
        with self.assertRaises(TenancyError):
            ProviderDocument.from_mapping(document(adapter_ref="env:GLOBEX_FLUX_TOKEN"))

    def test_a_role_level_reference_is_checked_too(self):
        with self.assertRaises(TenancyError):
            ProviderDocument.from_mapping(document(role_ref="kms:globex/flux"))

    def test_the_declaring_company_namespace_is_accepted(self):
        for ref in (
            "vault:acme/flux",
            "env:ACME_FLUX_TOKEN",
            "kms:acme/flux",
            "file:acme/flux.key",
        ):
            with self.subTest(ref=ref):
                doc = ProviderDocument.from_mapping(document(adapter_ref=ref))
                self.assertEqual(doc.adapters["flux"].credential_ref, ref)

    def test_unscoped_references_stay_legal(self):
        # No declared namespace segment: a host path, a bare name.
        for ref in ("file:/etc/hostname", "env:acmeref", "vault:acmeref"):
            with self.subTest(ref=ref):
                doc = ProviderDocument.from_mapping(document(adapter_ref=ref))
                self.assertEqual(doc.adapters["flux"].credential_ref, ref)

    def test_a_literal_key_refusal_names_the_key_and_never_the_value(self):
        secret = "sk-live-0123456789abcdefghijklmnop"
        with self.assertRaises(RegistryDocumentError) as ctx:
            ProviderDocument.from_mapping(document(adapter_ref=secret))
        message = str(ctx.exception)
        self.assertIn("credential_ref", message)
        self.assertNotIn(secret, message)
        self.assertNotIn("0123456789abcdefghijklmnop", message)


class DispatchRefusalTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = pathlib.Path(self._tmp.name) / "registry.json"

    def write(self, data):
        self.path.write_text(json.dumps(data), encoding="utf-8")
        return self.path

    def test_a_cross_tenant_document_fails_the_job_before_an_adapter_runs(self):
        self.write(document(adapter_ref="vault:globex/flux"))
        registry = ProviderRegistry(self.path)
        with self.assertRaises(TenancyError):
            registry.dispatch(GENOME, "final")

    def test_an_edited_cross_tenant_reference_fails_loudly_not_silently(self):
        self.write(document(adapter_ref="vault:acme/flux"))
        registry = ProviderRegistry(self.path)
        first = registry.dispatch(GENOME, "final")
        self.assertEqual(first.credential_ref, "vault:acme/flux")

        self.write(document(adapter_ref="vault:globex/flux"))
        with self.assertRaises(TenancyError):
            registry.dispatch(GENOME, "final")


if __name__ == "__main__":
    unittest.main()
