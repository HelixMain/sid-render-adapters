# sid-render-adapters

Renderer translation layers for SID characters: **canonical genome in,
model input out** (handoff §13), plus the **BuseyCard consistency
benchmark** harness (§14).

The identity belongs to no one renderer. An adapter is a rendering aid,
never the authoritative identity (§11). MIT licensed, like `sid`.

**Status:** local workspace build only. GitHub is read-only until Bino
approves a push; no repository exists under `cryptonomicsed-byte` yet.

## Contract

- `sid_render_adapters.genome` — consumption contract for the canonical
  genome owned by `sid-character-engine` (versioned, renderer-independent,
  age floor 20, SHA-256 genome hash, unknown sections pass through).
- `sid_render_adapters.contract` — `RenderAdapter` interface,
  `RenderRequest`, `ModelInput`, `Tier`, `LoraBinding`.
- `sid_render_adapters.adapters.flux` — FLUX adapter:
  - **Tier A** — no training: multi-reference conditioning from the
    genome plus reference images, camera angles, pose refs, depth map,
    prompt, seed, negative anchors.
  - **Tier B** — character-specific LoRA, versioned and hash-bound to the
    character manifest (`manifest_hash` checked against the genome).

The genome consumption contract is **settled as v1**:
`manifest_hash` is the field name, computed as SHA-256 over the canonical
genome manifest (canonical JSON, `manifest_hash` itself excluded) — see
[docs/genome-contract.md](docs/genome-contract.md), which
`sid-character-engine` codes against when it lands.

## Benchmark (§14)

`sid_render_adapters.benchmark` scores an ordered frame sequence — video
identity is judged **during motion**, not from stills:

| Measure | Target (calibration, not guarantee) |
|---|---|
| AuraFace identity similarity, mean | ≥ 0.40 |
| Hero frame (worst frame) | ≥ 0.30 |
| DINOv2 similarity | ≥ 0.70 |
| Temporal drift | report-only — §14 defines no number yet |
| Cost per accepted generation | measured, no threshold |

Metric backends are seams: `AuraFaceEmbedder` and `DINOv2Embedder` raise
`WeightsUnavailable` unless weights are supplied through an approved path.
**Open decision 8 gates model-weight downloads for commercial use; this
repository contains no weight-fetching code and no weights.**
`DeterministicStubEmbedder` exists only so the harness runs offline in
tests and is never benchmark evidence.

## Run the tests

```bash
python3 -m unittest discover -s tests -v
```

Standard library only — no third-party dependencies, no network access.

## Boundaries

- An adapter never becomes the authoritative identity.
- Research-only or noncommercial weights stay out of commercial lanes
  (handoff §12); licensing at code and weight level is open decision 8.
- No secrets, no minting, no publishing; GitHub stays read-only until
  Bino approves the push.
