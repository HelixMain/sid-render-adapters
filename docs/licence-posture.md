# Licence posture + route decision (2026-12-14, Bino decision)

Licences are **not** a blocker for SID development, tests, or the
commercial-candidate build. Distribution licence paperwork is Bino's to
file and does not block this work. Items previously marked
blocked-on-licence are unblocked below; what remains unavailable says
so by name with the exact stop.

## Free/local default route (what runs here)

| Capability | Free route | Evidence |
|---|---|---|
| Still-image render translation | FLUX.2 Klein adapter (`adapters/flux.py`, Apache base) + Z-Image draft adapter | `python -m sid_render_adapters.proof` exit 0, verdict MATCH: both routes embed genome `584d642e…` + manifest `71207c4a…`, refused traits named (clothing, voice) |
| Pixel identity QC | DINOv2-small ONNX (Apache-2.0 weights), caller-supplied `weights_path`, optional `onnxruntime` | Real run 2026-12-14 on synthetic frames: 384-d CLS, mean similarity 0.859018 (target ≥0.70), min/hero 0.577055 — synthetic-frame smoke only, not identity evidence for real renders. Suite: env-gated test `SID_DINOV2_ONNX`, skipped by name without weights |
| Avatar frames | `sid-character-engine` frame source via the `[video]` numpy extra | suite green with numpy at §14 |

## Fenced out (by policy, named)

- **AuraFace / InsightFace-adjacent identity stacks**: `AuraFaceEmbedder`
  raises `WeightsUnavailable` ("fenced out by licence posture") always.
  No InsightFace-contaminated tool is used anywhere in this repo.
- **NC weights and GPL tools** (e.g. ComfyUI): not bundled, not required;
  if ever used, service-only and unmodified, behind the registry.

## Premium route (registry-selected override, off by default)

Premium adapters (video/talking lanes such as Wan 2.2 / Seedance,
image lanes such as Nano Banana, premium identity embedders) are
declared in the provider registry as `enabled: false` with
vault credential references only (never keys in code/docs/logs).
Selecting a premium/absent adapter at dispatch is refused by name
(`AdapterUnavailable` / `AdapterDisabled`, §13). Declared in
`docs/provider-registry.example.json` (`seedance20`, `nanobanana`,
both `enabled: false`).

## Voice/avatar sync (talking lane)

Still-image adapters refuse the `voice` trait by name ("voice is bound
elsewhere (voice DNA)") — never silently dropped, never faked. The
talking lane now has a real adapter module: `adapters/lipsync.py`
(`lipsync` in `ADAPTERS`), behind the same `RenderAdapter` port.

- **Free/local route — declared unavailable by name on this host.**
  `free_local_route()` and `capability_declaration()` state the exact
  missing items: no MuseTalk/EchoMimic checkpoint, `torch` not installed,
  no CUDA device, and no lip-sync inference backend ships in this repo.
  Weights are never fetched or bundled. `LipSyncAdapter.render_frames()`
  raises `LipSyncUnavailable` naming what is missing; it never returns
  placeholder frames or a stubbed pass.
- **Job spec is not a frame.** `build_input()` emits the audio-driven
  talking-head job specification with `frames_produced: false`, the
  runtime probe result and the embedded `genome_hash`.
- **Premium route stays registry-only, off by default.** `heygen`,
  `liveavatar` and `higgsfield` are declared in `PREMIUM_LIPSYNC_ADAPTERS`
  with `enabled: false` and vault credential references only; the example
  registry keeps `lipsync` `enabled: false` with `vault:acme/lipsync`.
  Dispatch to a disabled adapter is refused by name (`AdapterDisabled`).
- **Honest limit:** real talking frames need weights, a GPU host with
  torch and an inference backend (or a premium provider with live
  credentials). None of those exist here, so no frames are produced and
  no QC numbers are claimed for this lane.

## Previously blocked-on-licence items, now

- Pixel stage behind the identity consistency gate: **done as a route**
  (DINOv2Embedder runs caller-supplied ONNX; blocked only when no
  weights/embedder are supplied, with the exact reason). Real-render
  numbers still require real rendered frames — synthetic smoke above
  is not that evidence.
- AuraFace numbers: **fenced, will not be produced on the free route.**
