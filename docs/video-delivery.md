# Video delivery contract — SID render → Agent-Voice door

**Contract:** `sid-render/delivery/1` (`CONTRACT_VERSION`).
**Producer:** this repo (`sid_render_adapters.delivery`).
**Consumer:** Agent-Voice's avatar video track — unchanged on their side.

## What is handed over

One clip, as a frame source with the exact method Agent-Voice already calls:

```python
next_frame(width: int, height: int, pts: int, fps: int) -> ndarray  # (H, W, 3) uint8 RGB
```

| Property | Value |
|---|---|
| Pixel format | raw RGB24, no alpha, no colour conversion, no imaging library |
| Array shape | `(height, width, 3)`, dtype `uint8` (their track's contract) |
| Frame selection | `index = int(pts * fps / 1000) % frame_count` (loops, so a live track never runs dry mid-session) |
| Resampling | nearest-neighbour when the track asks for a different size; the manifest always states the native size |
| Stored rendition | MP4/H.264 (ffmpeg `libx264`, `yuv420p`, fragmented MP4), content-addressed with `sha256:` |
| Frame count | explicit in the manifest, so a short clip is never mistaken for a stalled stream |

## Transport: loopback HTTP

| Route | Auth | Returns |
|---|---|---|
| `GET /clips/{id}/manifest` | bearer | JSON: contract version, `available`, sizes, fps, frame count, durations, content addresses, `expires_at`/`expires_in` |
| `GET /clips/{id}/frames` | bearer | concatenated frames, each `4-byte big-endian length + RGB24 bytes` |
| `GET /clips/{id}/clip.mp4` | bearer | the encoded clip (`video/mp4`) |

Bind address is loopback (`127.0.0.1`) unless the caller chooses otherwise.

## Authentication

- One **per-clip bearer token**, generated at session creation (`secrets.token_urlsafe(24)`).
- Compared in constant time (`hmac.compare_digest`); missing/wrong token → `401`.
- The token is never logged, never written to disk, and never echoed in a response.
- Handing the token over is the caller's job (in-process call or an environment
  variable at start-up). Names only: `SID_CLIP_URL`, `SID_CLIP_TOKEN`.

## Lifetime

- Every session carries `expires_at` (default **300 s**). After that every route
  answers `410` with code `clip_expired`.
- `ClipRegistry.revoke(clip_id)` ends a session early (`404` afterwards), e.g.
  when a consent is withdrawn or a caller hangs up.
- Tokens die with the session: there is no long-lived media credential.

## Failure behaviour (no silent empty output)

| Situation | Answer |
|---|---|
| Renderer cannot render | manifest `available: false` + `unavailable_reason`; media routes `409 renderer_unavailable` |
| Session with no clip | `409 no_frames` |
| No MP4 rendition (ffmpeg absent) | manifest `mp4.codec: null`; `/clip.mp4` → `404 no_mp4` |
| Expired session | `410 clip_expired` |
| Unknown clip | `404 unknown_clip` |
| Bad token | `401 unauthorized` |

A failed render therefore has no frames to fetch **and says why** — it can never
look like a successful empty clip.

## Agent-Voice integration

Their side already supports an external source through
`register_avatar_source(source)` or `AGENT_VOICE_AVATAR_SOURCE="module.path:attribute"`.
This repo supplies exactly such an attribute:

```sh
pip install -e ../sid-render-adapters          # or the [video] extra for numpy
export SID_CLIP_URL="http://127.0.0.1:8790/clips/<clip_id>"
export SID_CLIP_TOKEN="<per-clip token>"
export AGENT_VOICE_VIDEO=avatar
export AGENT_VOICE_AVATAR_SOURCE="sid_render_adapters.delivery:source_from_env"
```

**Diff required on the Agent-Voice side: none.** `source_from_env()` returns an
`HttpFrameSource`, whose `next_frame(width, height, pts, fps)` already matches
their track. Two notes for their owner, in case they change direction:

1. If they prefer to avoid installing this package, they can construct the
   source themselves:
   `HttpFrameSource(base_url=..., token=...)` — same method, no SID import needed
   beyond this one module.
2. This contract delivers a **finished clip** (finite frames, looping). A live
   incremental stream (frames arriving while the renderer still runs) is a
   separate future contract; today the manifest's `frame_count` is exact and the
   loop is explicit, so nothing pretends to be live when it is not.

## Provenance and storage tie-in

The same clip is a render job output in `sid-asset-gateway`
(`RenderJobQueue.succeed`), which stores the MP4 content-addressed, records the
render provenance (renderer, adapter version, genome hash, unsupported traits)
and yields the manifest entry for the SID-associated asset manifest. Delivery
does not store anything itself: it serves bytes that were already accepted by
the job lifecycle.

## Proof

`tests/test_delivery.py` starts the real server on an ephemeral port and:

- publishes 12 frames (64×48, 12 fps) plus an ffmpeg-encoded MP4;
- pulls frames back and compares them byte-for-byte with the source;
- checks `next_frame_bytes` output size and pixel origin, and the numpy shape
  contract when numpy is installed;
- encodes the MP4, verifies the `ftyp` box, the `sha256:` content address, and
  that ffprobe reports `h264`, 64×48, 12 frames;
- proves `401` without a token, `404` for an unknown clip, `410` after expiry,
  `409` for an unavailable renderer, and `404 no_mp4` when ffmpeg is absent.

```sh
cd sid-render-adapters
python3 -m unittest tests.test_delivery -v
```
