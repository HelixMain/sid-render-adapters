# Provider selection through a registry document (§8)

**Module:** `sid_render_adapters/providers.py`.
**Schema:** `sid-render/provider-registry/1`.
**Example:** [`provider-registry.example.json`](provider-registry.example.json).

Render dispatch used to pick an adapter directly in code. It now picks the
adapter from a small JSON document — one per company/project — which is
**re-read at job time**, so swapping a provider is a config edit, not a deploy.

```json
{
  "schema": "sid-render/provider-registry/1",
  "company": "acme",
  "project": "launch",
  "adapters": {
    "flux":   {"enabled": true, "credential_ref": "vault:acme/flux"},
    "zimage": {"enabled": true}
  },
  "roles": {
    "final": {"adapter": "flux", "required_traits": ["camera_angles"]},
    "draft": {"adapter": "zimage"}
  }
}
```

| Field | Meaning |
|---|---|
| `adapters.<id>.enabled` | `false` disables the adapter for every role (dispatch refuses, by name) |
| `adapters.<id>.credential_ref` | **reference only**, allowed schemes `vault:`, `env:`, `kms:`, `file:` |
| `roles.<name>.adapter` | which adapter this role uses |
| `roles.<name>.required_traits` | capabilities the role needs; dispatch refuses if the adapter lacks one |
| `roles.<name>.required_parameters` | canonical parameters the role needs; same refusal |
| `roles.<name>.allow_partial` | explicit opt-in: accept a render that refuses some genome trait (the report is still returned) |
| `roles.<name>.credential_ref` | overrides the adapter-level reference for this role |

## Rules

1. **Credential references, never values.** A credential must start with an
   allowed scheme. Keys that imply a value (`token`, `api_key`, `secret`,
   `password`, `credential`, `bearer`, `private_key`) are rejected, and unknown
   keys are rejected too, so a typo cannot smuggle a value in. This module never
   resolves a reference; it hands the reference on.
2. **Named refusal, never a silent fallback.**
   - role names an adapter that is not installed → `AdapterUnavailable`
   - adapter disabled in the document → `AdapterDisabled`
   - role requirement missing → `CapabilityRefusal` (missing traits/parameters)
   - genome carries a trait the adapter cannot honour → `CapabilityRefusal`
     naming the traits, unless the role sets `allow_partial: true`
   Every message names the role, the adapter and what is missing, and states
   that no other adapter is tried.
3. **Read at job time.** `ProviderRegistry.document()` stats the file and
   re-reads it when the modification time or size changed. The same registry
   object picks up an edited document on the next job; a broken edit fails that
   job loudly instead of silently using the old config.
4. **Tenancy.** A document declares one `company`; dispatching with a different
   company raises `TenancyError`.
5. **Identity is not the registry's business.** Dispatch returns the adapter's
   model input, whose `genome_hash` is the same for every adapter. Swapping the
   adapter changes the renderer, never the character.

## Premium talking lane

`lipsync` is a registered adapter (`sid_render_adapters/adapters/lipsync.py`)
but a premium lane: the example registry keeps it `enabled: false` with
`vault:acme/lipsync`, so a `talking` role pointing at it is refused by name
(`AdapterDisabled`) until an operator enables it. Swapping or re-credentialing
that entry leaves `genome_hash`/`manifest_hash` and the parameter report
unchanged — only the registry digest moves.

## Proof: swap without restart, hashes unchanged

```python
from sid_render_adapters import ProviderRegistry, load_genome

registry = ProviderRegistry("registry.json")
genome = load_genome(genome_document)

before = registry.dispatch(genome, "final")     # -> flux
# edit registry.json: roles.final.adapter = "zimage"
after = registry.dispatch(genome, "final")      # same object -> zimage

assert before.model_input.genome_hash == after.model_input.genome_hash
assert before.registry_digest != after.registry_digest
```

`DispatchResult.summary_line()` records what was in force:

```
role final -> flux 0.1.0a1 (registry e0ca093d0277): nothing refused
```

## Tests

```sh
cd sid-render-adapters
python3 -m unittest tests.test_providers -v
```

31 tests: document validation (schema, tenancy, credential values/keys,
canonical `required_parameters`), resolution (unknown role, absent adapter,
disabled adapter, other company), the swap proof with unchanged genome hashes,
capability refusals (declared trait, role requirement, no fallback), the
explicit `allow_partial` opt-in, and credential-reference reporting.
