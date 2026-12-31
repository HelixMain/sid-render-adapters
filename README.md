# sid-render-adapters

> **NostLink** — part of the NostLink ecosystem. Read [NOSTLINK.md](NOSTLINK.md) (the binding eco manual) and [AGENTS.md](AGENTS.md) before building anything here. Brand palette: ink `#0B2E35` · coral `#FF5A3C` · amber `#FFC24B` · paper `#F7F3EA`.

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
- `sid_render_adapters.adapters.lipsync` — talking-head (lip-sync) adapter
  for the premium lane: audio-driven job spec bound to the same genome hash.
  Its free/local route is declared **unavailable by name** on this host (no
  weights, no torch, no CUDA, no bundled inference backend) and
  `render_frames()` refuses with `LipSyncUnavailable` instead of faking
  frames; hosted providers stay registry-only with `enabled: false` and vault
  references. See [docs/licence-posture.md](docs/licence-posture.md).

## Parameter coverage and field mapping

Every canonical parameter (28: appearance 14, personality 4, voice 4, animation 6)
is either mapped to a model-input field or refused by name. The mappings live in
`sid_render_adapters/mapping.py` (`prompt.presence` for energy, `prompt.register`
for formality, `prompt.posture` for posture, `prompt.appearance`/`prompt.subject`
for the genome's own blocks), so a test can render two genomes that differ in one
parameter and assert the mapped field changed. The five temporal animation
parameters (gait, gesture set, idle motion, expression range, blink rate) need a
video lane and are listed under `parameters.unsupported_by_all` in the matrix. `capabilities.parameter_line()` states every refusal by
name with its reason; `docs/support-matrix.json` lists every unmapped parameter
per adapter and is byte-checked against the code.

## Provider selection

`sid_render_adapters.providers` picks the adapter from a per-company/project
registry document (`docs/provider-registry.example.json`) that is re-read at job
time, so a provider swap is a config edit with no restart. The document holds
credential **references** only, and dispatch refuses by name when the adapter is
absent, disabled, or cannot honour a required or declared capability — it never
falls back to another adapter. See [docs/provider-registry.md](docs/provider-registry.md).

## Video delivery to Agent-Voice

`sid_render_adapters.delivery` serves a rendered clip on loopback under a
per-clip, short-lived bearer token and hands it over as a frame source with the
exact `next_frame(width, height, pts, fps)` method Agent-Voice's avatar track
calls. Frames are raw RGB24; the same clip is also stored as MP4/H.264 and
content-addressed. Auth, lifetime, failure codes and the zero-diff integration
(`AGENT_VOICE_AVATAR_SOURCE="sid_render_adapters.delivery:source_from_env"`) are
in [docs/video-delivery.md](docs/video-delivery.md).

## Provider independence and unsupported traits

- `sid_render_adapters.identity_store.IdentityStore` — the one canonical
  genome lives in the store; every adapter resolves it from a private
  copy. If an adapter mutates the identity document it is caught
  (`IdentityMutationError`) and the stored identity is restored, so the
  same SID keeps the same `manifest_hash`/`genome_hash` through any
  renderer.
- Every adapter declares `supported_traits`; anything present that it
  cannot honour is returned in `ModelInput.unsupported` with a reason
  (never dropped silently). `RenderRequest(strict=True)` fails closed
  instead.
- `sid_render_adapters.capabilities` generates the per-renderer support
  matrix in [docs/support-matrix.json](docs/support-matrix.json) from the
  adapters themselves:
  `python -m sid_render_adapters.capabilities --check docs/support-matrix.json`.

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

Standard library only for the core — no third-party dependencies, no network access. The one numpy consumer (`AvatarFrameSource.next_frame`) is opt-in via the `[video]` extra (`pip install '.[video]'`); without it that single test skips by name.

Checked 2026-12-28T14:14:28Z with `python3 -m unittest discover -s tests` (same suite, without `-v`): 43 ran, 43 passed, 0 failed, exit 0.

## Staging E2E

Build a FLUX model input from a local genome, build it again, and keep the JSON fields. No weights are loaded and no network call is made. Embodiment fields are not added.

```sh
cd /opt/helixmain/repos/sid-render-adapters
date -u +%Y-%m-%dT%H:%M:%SZ
python3 - <<'PY'
import json
from sid_render_adapters.adapters.flux import build_flux_input
from sid_render_adapters.contract import RenderRequest

genome = {
    "schema_version": "sid-character-genome/1.0",
    "age": 34,
    "face": {"jaw": "square"},
}
request = RenderRequest(reference_images=("ref-a",), num_frames=2)
first = build_flux_input(genome, request)
second = build_flux_input(genome, request)
payload = first.to_dict()
again = json.loads(json.dumps(payload))
forbidden = ("head_params_hash", "body_params_hash", "expression_map", "consent_ref")
present = [name for name in forbidden if name in payload]
ok = (
    first.to_dict() == second.to_dict()
    and again["renderer"] == "flux"
    and again["tier"] == "A"
    and again["genome_hash"] == payload["genome_hash"]
    and again["conditioning"]["method"] == "multi_reference_conditioning"
    and again["conditioning"]["num_references"] == 1
    and not present
)
print(json.dumps({
    "ok": ok,
    "renderer": again["renderer"],
    "tier": again["tier"],
    "method": again["conditioning"]["method"],
    "num_references": again["conditioning"]["num_references"],
    "genome_hash_stable": first.genome_hash == second.genome_hash,
    "json_fields_kept": again["genome_hash"] == payload["genome_hash"],
    "embodiment_fields_present": present,
    "weights_loaded": False,
    "liveNetwork": False,
}))
raise SystemExit(0 if ok else 1)
PY
```

Result at `2026-12-28T14:14:49Z`, exit 0:

```json
{"ok": true, "renderer": "flux", "tier": "A", "method": "multi_reference_conditioning", "num_references": 1, "genome_hash_stable": true, "json_fields_kept": true, "embodiment_fields_present": [], "weights_loaded": false, "liveNetwork": false}
```

`to_dict()` keeps tuples. `json.dumps` turns those tuples into lists, so a raw dict is not equal to the parsed JSON. The check above follows the suite: renderer, tier, genome hash, and conditioning survive the JSON round-trip.

- **TBD-owner:** model weights and a live render. Reason: open decision 8. This repo does not fetch weights.

## Boundaries

- An adapter never becomes the authoritative identity.
- Research-only or noncommercial weights stay out of commercial lanes
  (handoff §12); licensing at code and weight level is open decision 8.
- No secrets, no minting, no publishing; GitHub stays read-only until
  Bino approves the push.
