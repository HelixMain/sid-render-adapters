# sid-render-adapters — authorisation map (§13)

Two boundaries exist in this repo: **tenant scoping** (a registry document
belongs to one company) and **credential discipline** (a registry holds
references, never values). Everything else is a capability refusal, not an
authorisation check.

| # | Entry point | File:line | Check performed | Test |
|---|---|---|---|---|
| 1 | `ProviderDocument.from_mapping` | `providers.py:466` | a caller asking for a company other than the document's → `TenancyError` | `test_providers.py` company checks |
| 2 | `adapters.<id>.credential_ref` | `providers.py:294` → `_check_tenant_scope` at `providers.py:176` | a reference that declares a namespace (`vault:globex/…`, `env:GLOBEX_…`, `kms:globex/…`, `file:globex/…`) must declare *this* company; otherwise `TenancyError` | `test_tenant_scope.py` "another tenant's vault namespace is refused" |
| 3 | `roles.<name>.credential_ref` | `providers.py:335` | same tenant rule at role level, so a role cannot re-point to a foreign credential | "a role-level reference is checked too" |
| 4 | `credential_ref` shape | `providers.py:155` | must be a non-empty single token with an allowed scheme (`vault:`, `env:`, `kms:`, `file:`); a literal key is refused **by field name** and the value is never echoed | "a literal key refusal names the key and never the value" |
| 5 | every adapter/role entry | `providers.py:203` | a secret-shaped key (`token`, `api_key`, `secret`, `password`, `credential`, …) is refused by name | `test_providers.py` secret-key cases |
| 6 | `ProviderRegistry.dispatch` | `providers.py:494` → `document()` | the document is re-read at job time and re-validated, so editing a registry to a foreign reference fails the job loudly instead of dispatching | "an edited cross-tenant reference fails loudly not silently" |
| 7 | dispatch result | `providers.py` `DispatchPlan.credential_ref` | the plan carries the reference only; no resolution, no value | "dispatch reports the credential reference never a value" |

| 8 | `ProviderRegistry.dispatch` | `providers.py` `_record`, `audit.py` | one append per decision: `dispatch.allowed` with the company, or `tenancy.refused`/`registry.refused` with the role; unwritable log refuses the dispatch | `tests/test_audit.py` "an unwritable log refuses the dispatch" |
| 9 | listing | `python3 -m sid_render_adapters.audit <path>` | owner-only: local file read, no write verb | "the CLI" case in `tests/test_audit.py` |

## Rotation

Not applicable at this layer: the registry names a reference, and rotation of the
underlying secret is the vault/env owner's act. Dispatch re-reads the document at
job time, so re-pointing a rotated reference is a config edit with no SID change
(`test_adapter_swap` covers that the SID is untouched).

## Unauthenticated by absence (named, not invented)

- **No HTTP surface, no tokens.** This is a library. There is no request to
  authenticate, so no bearer check is invented here.
- **No credential resolution.** `vault:`/`env:`/`kms:`/`file:` are strings the
  job runner resolves outside this module — deliberately, so a secret never
  enters a job record or a log line.
- **No per-SID authorisation.** The genome is an input, not a principal; a caller
  who can edit the registry can dispatch any role. Protecting the registry file
  itself is the deployment's job and is named as such.
