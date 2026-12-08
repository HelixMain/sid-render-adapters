# Genome consumption contract (provisional)

**Owner of the canonical genome:** `sid-character-engine`.
**This document:** what a *render adapter* may read from it, per handoff
§11 (renderer-independent, versioned schema) and §13 (adapters receive the
same canonical genome).

`sid-character-engine`'s schema has not landed yet (verified 2026-12-07:
no repository, no schema files). This contract is therefore defined
against the handoff and marked provisional. Reconciliation checklist when
their schema lands:

1. Map their section names onto `CONSUMED_KEYS` / `SECTIONS_11` in
   `sid_render_adapters/genome.py`.
2. Confirm where `age` lives (top-level here; theirs may nest it). The
   age floor of 20 is enforced wherever it appears.
3. Confirm the manifest hash field name (`manifest_hash`, §33) used for
   Tier B LoRA hash-binding.
4. Confirm the genome hash definition matches theirs (here: SHA-256 over
   canonical JSON, sorted keys) so adapters and manifest bind to the same
   bytes.

## What adapters read

| Field | Required | Use |
|---|---|---|
| `schema_version` | yes | contract negotiation, rejected if absent |
| `age` | no | prompt subject; must be an integer ≥ 20 when present |
| `manifest_hash` | no | Tier B LoRA must match when present |
| `face`, `hair`, `skin`, `body` | no | prompt / face-conditioning fragments |
| any other key/section | — | passed through untouched, never interpreted |

Unknown sections are deliberately opaque: a landing schema must not break
existing adapters. The genome hash embedded in every `ModelInput` is the
binding point for seeds, LoRAs and benchmark reports.
