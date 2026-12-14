"""Dispatch decision log (§13).

No HTTP surface exists here, so the log is a JSONL file and the listing is
``python3 -m sid_render_adapters.audit <path>``. What the tests prove: one entry
per decision, the company/role labels, a monotonic sequence across restarts,
fail-closed behaviour when the log cannot be written, and no credential value
inside a record.
"""

import json
import pathlib
import tempfile
import unittest

from sid_render_adapters import compute_manifest_hash
from sid_render_adapters.audit import AuditError, AuditLog
from sid_render_adapters.providers import (
    PROVIDER_REGISTRY_SCHEMA,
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


def read_log(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class AuditTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = pathlib.Path(self._tmp.name)
        self.file = self.dir / "decisions.jsonl"
        self.path = self.dir / "registry.json"

    def write(self, data):
        self.path.write_text(json.dumps(data), encoding="utf-8")

    def registry(self, data, audit=None):
        self.write(data)
        return ProviderRegistry(self.path, audit=audit or AuditLog(self.file))

    def test_an_allowed_dispatch_records_one_entry_with_the_company(self):
        registry = self.registry(document())
        registry.dispatch(GENOME, "final")
        entries = read_log(self.file)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["decision"], "allow")
        self.assertEqual(entries[0]["code"], "dispatch.allowed")
        self.assertEqual(entries[0]["tenant"], "acme")
        self.assertEqual(entries[0]["actor"], "final")
        self.assertEqual(entries[0]["seq"], 1)

    def test_a_cross_tenant_dispatch_leaves_exactly_one_refusal(self):
        registry = self.registry(document(adapters={"flux": {"enabled": True, "credential_ref": "vault:globex/flux"}}))
        with self.assertRaises(TenancyError):
            registry.dispatch(GENOME, "final")
        entries = read_log(self.file)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["decision"], "refuse")
        self.assertEqual(entries[0]["code"], "tenancy.refused")
        text = self.file.read_text(encoding="utf-8")
        self.assertNotIn("vault:globex", text, "a credential reference reached the log")

    def test_a_registry_refusal_is_named_too(self):
        registry = self.registry(document(company=""))
        with self.assertRaises(RegistryDocumentError):
            registry.dispatch(GENOME, "final")
        self.assertEqual(read_log(self.file)[0]["code"], "registry.refused")

    def test_an_unwritable_log_refuses_the_dispatch(self):
        self.write(document())
        registry = ProviderRegistry(
            self.path, audit=AuditLog(self.dir / "missing-dir" / "a.jsonl")
        )
        with self.assertRaises(AuditError):
            registry.dispatch(GENOME, "final")

    def test_sequence_numbers_continue_across_a_restart(self):
        self.registry(document()).dispatch(GENOME, "final")
        self.registry(document()).dispatch(GENOME, "draft")
        self.assertEqual([e["seq"] for e in read_log(self.file)], [1, 2])

    def test_a_credential_shaped_record_is_refused(self):
        audit = AuditLog(self.file)
        with self.assertRaises(AuditError):
            audit.append({"decision": "refuse", "code": "probe", "note": "authorization: Bearer abcdef0123456"})
        self.assertFalse(self.file.exists())


if __name__ == "__main__":
    unittest.main()
