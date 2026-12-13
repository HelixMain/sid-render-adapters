# Genome consumption contract — SETTLED v1

**Status: settled v1** (confirmed by Bino). This is the contract
`sid-character-engine` codes against when its schema lands; it is no
longer provisional. The earlier reconciliation checklist is resolved:
items 3–4 below are now decisions; item 1 (section-name mapping) and
item 2 (where `age` lives) remain mechanical mappings at landing time,
with the age floor of 20 enforced wherever `age` appears.

**Owner of the canonical genome:** `sid-character-engine`.
**This document:** what a *render adapter* may read from it, per handoff
§11 (renderer-independent, versioned schema) and §13 (adapters receive the
same canonical genome). Contract version string:
`sid-render-adapters/genome-contract/1.0` (`CONTRACT_VERSION`).

## Settled decisions

1. **`manifest_hash` is the field name** (handoff §33), kept as-is. When
   present, a Tier B LoRA binding must match it exactly.
2. **`manifest_hash` computation (producer side):** SHA-256 over the
   canonical genome manifest, where canonical means the same form the
   adapters have always used for `genome_hash` — JSON with sorted keys,
   compact separators `(",", ":")`, `ensure_ascii=False`, encoded UTF-8 —
   with the `manifest_hash` field itself excluded from the hashed body
   (a hash cannot contain itself). Helper: `compute_manifest_hash()`.
3. **`genome_hash` (adapter side, unchanged):** SHA-256 over the canonical
   JSON of the *full* genome document including `manifest_hash` when
   present. It is embedded in every `ModelInput` and binds seeds, LoRAs
   and benchmark reports. Key-order independent.
4. Adapters **compare** `manifest_hash`; they do not recompute or reject a
   genome over it (the producer owns its correctness). The one hard
   structural rule enforced on load is the age floor (≥20 when present).

## What adapters read

| Field | Required | Use |
|---|---|---|
| `schema_version` | yes | contract negotiation, rejected if absent |
| `age` | no | prompt subject; must be an integer ≥ 20 when present |
| `manifest_hash` | no | Tier B LoRA must match when present; SHA-256 as settled above |
| `face`, `hair`, `skin`, `body` | no | prompt / face-conditioning fragments |
| any other key/section | — | passed through untouched, never interpreted |

Unknown sections are deliberately opaque: a landing schema must not break
existing adapters. The genome hash embedded in every `ModelInput` is the
binding point for seeds, LoRAs and benchmark reports.

## For sid-character-engine (when it lands)

- Emit `schema_version` (non-empty), top-level `age` (int ≥ 20) if present,
  and `manifest_hash` = `compute_manifest_hash(genome_without_manifest_hash)`.
- Map your section names onto `CONSUMED_KEYS` / `SECTIONS_11` in
  `sid_render_adapters/genome.py`; unknown sections pass through, so an
  unmapped section degrades to passthrough, never to a breakage.
