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

## Voice/avatar sync

Still-image adapters refuse the `voice` trait by name ("voice is bound
elsewhere (voice DNA)") — never silently dropped, never faked.
Lip-sync/talking-avatar is a premium registry-only lane (no adapter
module in `ADAPTERS` yet); until one lands, dispatch to it is refused
by name and the item is reported as *declared-unsupported*, not done.

## Previously blocked-on-licence items, now

- Pixel stage behind the identity consistency gate: **done as a route**
  (DINOv2Embedder runs caller-supplied ONNX; blocked only when no
  weights/embedder are supplied, with the exact reason). Real-render
  numbers still require real rendered frames — synthetic smoke above
  is not that evidence.
- AuraFace numbers: **fenced, will not be produced on the free route.**
