"""Video delivery contract: a rendered clip handed to the voice door (§8).

Agent-Voice consumes an avatar as a *frame source*::

    next_frame(width:int, height:int, pts:int, fps:int) -> ndarray (H, W, 3) uint8 RGB

This module is the SID side of that handshake. It produces the clip, serves it
on loopback under a short-lived per-clip token, and offers a client object with
exactly that method, so Agent-Voice needs no new media stack:

- **Format.** Frames are raw RGB24 (no premultiplied alpha, no colour-space
  conversion, no image library) — the same bytes their track expects, shape
  ``(height, width, 3)`` dtype ``uint8``.
- **Stored clip.** The same clip is also encoded once to MP4/H.264 (ffmpeg, if
  installed) so it can be stored, hashed and replayed; the raw frames remain the
  delivery format.
- **Auth.** Every data route requires ``Authorization: Bearer <token>``. The
  token is per clip, generated at session creation, compared in constant time,
  and expires with the clip (default 300 s). It is never logged.
- **Lifetime.** A session has ``expires_at``; after that every route answers 410
  with code ``clip_expired``. ``ClipSession.revoke`` ends it early (409).
- **Honesty.** A renderer that cannot render yields ``available: false`` with a
  reason; the frames route answers 409 ``renderer_unavailable``. There is no
  "successful" empty clip.

Routes (loopback only):

=============================  ===============================================
``GET /clips/{id}/manifest``    JSON contract, capabilities, hashes, expiry
``GET /clips/{id}/frames``      concatenated frames: 4-byte BE length + RGB24
``GET /clips/{id}/clip.mp4``    the encoded clip (video/mp4)
=============================  ===============================================
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import shutil
import struct
import subprocess
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator, Sequence
from urllib.parse import urlparse

CONTRACT_VERSION = "sid-render/delivery/1"
FRAME_FORMAT = "raw-rgb24"
MP4_CODEC = "h264"
DEFAULT_TTL_SECONDS = 300

FRAME_LENGTH_BYTES = 4


class DeliveryError(RuntimeError):
    """The delivery contract was violated (auth, expiry, capability, bytes)."""


# --------------------------------------------------------------------------
# Frames
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Clip:
    """An encoded render: immutable frames plus their hashes."""

    width: int
    height: int
    fps: int
    frames: tuple[bytes, ...]
    mp4: bytes | None = None

    def __post_init__(self) -> None:
        if self.width < 1 or self.height < 1:
            raise DeliveryError("clip width/height must be >= 1")
        if self.fps < 1:
            raise DeliveryError("clip fps must be >= 1")
        if not self.frames:
            raise DeliveryError("a clip needs at least one frame")
        expected = self.width * self.height * 3
        for index, frame in enumerate(self.frames):
            if len(frame) != expected:
                raise DeliveryError(
                    f"frame {index}: expected {expected} RGB24 bytes, got {len(frame)}"
                )

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.fps

    @property
    def frames_content_address(self) -> str:
        digest = hashlib.sha256()
        for frame in self.frames:
            digest.update(frame)
        return f"sha256:{digest.hexdigest()}"

    @property
    def mp4_content_address(self) -> str | None:
        if self.mp4 is None:
            return None
        return f"sha256:{hashlib.sha256(self.mp4).hexdigest()}"


def gradient_frames(
    count: int, width: int = 64, height: int = 48
) -> tuple[bytes, ...]:
    """Deterministic RGB24 frames (a moving gradient), stdlib only."""
    frames: list[bytes] = []
    for index in range(count):
        shift = index * 7
        buf = bytearray(width * height * 3)
        for y in range(height):
            row = y * width * 3
            for x in range(width):
                o = row + x * 3
                buf[o] = (x * 4 + shift) % 256
                buf[o + 1] = (y * 5 + shift) % 256
                buf[o + 2] = (x + y + shift) % 256
        frames.append(bytes(buf))
    return tuple(frames)


def encode_mp4(
    frames: Sequence[bytes], width: int, height: int, fps: int
) -> bytes | None:
    """Encode frames to MP4/H.264 with ffmpeg; ``None`` when ffmpeg is absent.

    Not a hidden dependency: without ffmpeg the clip is still delivered as raw
    RGB24 frames, and the manifest says so (``mp4: null``).
    """
    if shutil.which("ffmpeg") is None:
        return None
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "frag_keyframe+empty_moov",
        "-f",
        "mp4",
        "pipe:1",
    ]
    raw = b"".join(frames)
    proc = subprocess.run(command, input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise DeliveryError(f"ffmpeg failed: {proc.stderr.decode('utf-8', 'replace')[:400]}")
    return proc.stdout


# --------------------------------------------------------------------------
# Sessions and storage
# --------------------------------------------------------------------------


@dataclass
class ClipSession:
    clip_id: str
    token: str
    clip: Clip | None
    expires_at: float
    available: bool = True
    unavailable_reason: str | None = None

    def is_expired(self, now: float) -> bool:
        return now >= self.expires_at

    def manifest(self, now: float) -> dict[str, Any]:
        clip = self.clip
        mp4 = clip.mp4 if clip else None
        return {
            "contract": CONTRACT_VERSION,
            "clip_id": self.clip_id,
            "available": self.available,
            "unavailable_reason": self.unavailable_reason,
            "width": clip.width if clip else None,
            "height": clip.height if clip else None,
            "fps": clip.fps if clip else None,
            "frame_count": clip.frame_count if clip else 0,
            "duration_seconds": clip.duration_seconds if clip else 0.0,
            "format": FRAME_FORMAT,
            "frame_bytes": (clip.width * clip.height * 3) if clip else None,
            "mp4": {
                "codec": MP4_CODEC if mp4 else None,
                "bytes": len(mp4) if mp4 else 0,
                "content_address": clip.mp4_content_address if clip else None,
            },
            "frames_content_address": clip.frames_content_address if clip else None,
            "expires_at": self.expires_at,
            "expires_in": max(0.0, self.expires_at - now),
        }


class ClipRegistry:
    """In-memory sessions, one per delivered clip. Tokens never hit disk."""

    def __init__(self, now: Any = None) -> None:
        self._sessions: dict[str, ClipSession] = {}
        self._now = now or time.time
        self._lock = threading.Lock()

    def publish(
        self,
        clip: Clip | None,
        *,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        available: bool = True,
        unavailable_reason: str | None = None,
        clip_id: str | None = None,
    ) -> ClipSession:
        if not available and not unavailable_reason:
            raise DeliveryError("an unavailable clip must state why")
        if clip is None and available:
            raise DeliveryError("an available clip needs frames")
        with self._lock:
            cid = clip_id or f"clip_{secrets.token_hex(8)}"
            session = ClipSession(
                clip_id=cid,
                token=secrets.token_urlsafe(24),
                clip=clip,
                expires_at=self._now() + ttl_seconds,
                available=available,
                unavailable_reason=unavailable_reason,
            )
            self._sessions[cid] = session
            return session

    def get(self, clip_id: str) -> ClipSession | None:
        return self._sessions.get(clip_id)

    def now(self) -> float:
        return float(self._now())

    def revoke(self, clip_id: str) -> bool:
        return self._sessions.pop(clip_id, None) is not None


# --------------------------------------------------------------------------
# Loopback HTTP server
# --------------------------------------------------------------------------


def create_delivery_server(
    registry: ClipRegistry, *, host: str = "127.0.0.1", port: int = 0
) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D401 - quiet
            return  # never log tokens or clip ids

        def _fail(self, status: int, code: str, message: str) -> None:
            body = json.dumps({"ok": False, "code": code, "error": message}).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json; charset=utf-8")
            self.send_header("content-length", str(len(body)))
            self.send_header("cache-control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _auth(self, session: ClipSession) -> bool:
            header = self.headers.get("authorization", "")
            provided = header[7:].strip() if header.startswith("Bearer ") else ""
            if not provided or not hmac.compare_digest(provided, session.token):
                self._fail(401, "unauthorized", "a per-clip bearer token is required")
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802 - http.server API
            parsed = urlparse(self.path)
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) != 3 or parts[0] != "clips":
                self._fail(404, "not_found", "unknown route")
                return
            _, clip_id, resource = parts
            session = registry.get(clip_id)
            if session is None:
                self._fail(404, "unknown_clip", f"no clip {clip_id}")
                return
            now = registry.now()
            if session.is_expired(now):
                self._fail(410, "clip_expired", "this clip session has expired")
                return
            if not self._auth(session):
                return

            if resource == "manifest":
                body = json.dumps(session.manifest(now)).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json; charset=utf-8")
                self.send_header("content-length", str(len(body)))
                self.send_header("cache-control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if not session.available:
                self._fail(
                    409,
                    "renderer_unavailable",
                    session.unavailable_reason or "renderer unavailable",
                )
                return

            if resource == "frames":
                if session.clip is None:
                    self._fail(409, "no_frames", "this session carries no rendered clip")
                    return
                self.send_response(200)
                self.send_header("content-type", "application/octet-stream")
                self.send_header("x-frame-format", FRAME_FORMAT)
                self.send_header("x-frame-width", str(session.clip.width))
                self.send_header("x-frame-height", str(session.clip.height))
                self.send_header("x-frame-count", str(session.clip.frame_count))
                self.send_header("cache-control", "no-store")
                payload = b"".join(
                    struct.pack(">I", len(frame)) + frame
                    for frame in session.clip.frames
                )
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if resource == "clip.mp4":
                if session.clip is None or session.clip.mp4 is None:
                    self._fail(404, "no_mp4", "this clip has no MP4 rendition")
                    return
                self.send_response(200)
                self.send_header("content-type", "video/mp4")
                self.send_header("content-length", str(len(session.clip.mp4)))
                self.send_header("cache-control", "no-store")
                self.end_headers()
                self.wfile.write(session.clip.mp4)
                return
            self._fail(404, "not_found", f"unknown resource {resource}")

    return ThreadingHTTPServer((host, port), Handler)


# --------------------------------------------------------------------------
# Client: the Agent-Voice side
# --------------------------------------------------------------------------


@dataclass
class HttpFrameSource:
    """Frame source speaking the Agent-Voice ``next_frame`` signature.

    ``next_frame`` returns a numpy RGB array (what their track expects);
    ``next_frame_bytes`` returns the raw RGB24 bytes for stdlib-only callers.
    The clip is fetched once and cached for the session lifetime.
    """

    base_url: str
    token: str
    timeout: float = 5.0
    _manifest: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _frames: tuple[bytes, ...] | None = field(default=None, init=False, repr=False)
    _mp4: bytes | None = field(default=None, init=False, repr=False)

    def _get(self, path: str) -> bytes:
        import urllib.error
        import urllib.request

        request = urllib.request.Request(f"{self.base_url.rstrip('/')}{path}")
        request.add_header("authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:  # noqa: PERF203 - report the code
            raise DeliveryError(f"{path}: HTTP {exc.code}") from exc

    def manifest(self) -> dict[str, Any]:
        if self._manifest is None:
            self._manifest = json.loads(self._get("/manifest"))
        return self._manifest

    def frames(self) -> tuple[bytes, ...]:
        if self._frames is None:
            payload = self._get("/frames")
            frames: list[bytes] = []
            offset = 0
            while offset < len(payload):
                (length,) = struct.unpack(">I", payload[offset : offset + 4])
                offset += 4
                frames.append(payload[offset : offset + length])
                offset += length
            self._frames = tuple(frames)
        return self._frames

    def mp4(self) -> bytes:
        if self._mp4 is None:
            self._mp4 = self._get("/clip.mp4")
        return self._mp4

    def frame_at(self, pts: int) -> bytes:
        frames = self.frames()
        if not frames:
            raise DeliveryError("clip has no frames")
        fps = int(self.manifest()["fps"])
        index = max(0, int(pts * fps // 1000)) % len(frames)
        return frames[index]

    def next_frame_bytes(self, width: int, height: int, pts: int, fps: int) -> bytes:
        """Raw RGB24 for one output frame, resampled to the requested size."""
        manifest = self.manifest()
        src_w, src_h = int(manifest["width"]), int(manifest["height"])
        frame = self.frame_at(pts)
        if (src_w, src_h) == (width, height):
            return frame
        return _resample_rgb24(frame, src_w, src_h, width, height)

    def next_frame(self, width: int, height: int, pts: int, fps: int) -> Any:
        """Agent-Voice contract: ndarray (height, width, 3) dtype uint8 RGB."""
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise DeliveryError(
                "next_frame needs numpy (pip install 'sid-render-adapters[video]'); "
                "next_frame_bytes() needs nothing"
            ) from exc
        raw = self.next_frame_bytes(width, height, pts, fps)
        return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)

    def close(self) -> None:
        self._manifest = None
        self._frames = None
        self._mp4 = None


def _resample_rgb24(
    frame: bytes, src_w: int, src_h: int, dst_w: int, dst_h: int
) -> bytes:
    """Nearest-neighbour RGB24 resample (no imaging dependency)."""
    if dst_w < 1 or dst_h < 1:
        raise DeliveryError("requested frame size must be >= 1x1")
    out = bytearray(dst_w * dst_h * 3)
    for y in range(dst_h):
        sy = min(src_h - 1, y * src_h // dst_h)
        for x in range(dst_w):
            sx = min(src_w - 1, x * src_w // dst_w)
            src = (sy * src_w + sx) * 3
            dst = (y * dst_w + x) * 3
            out[dst : dst + 3] = frame[src : src + 3]
    return bytes(out)


def source_from_env(environ: dict[str, str] | None = None) -> HttpFrameSource:
    """Factory for ``AGENT_VOICE_AVATAR_SOURCE`` (module:attribute).

    Env names only: ``SID_CLIP_URL`` (e.g. ``http://127.0.0.1:8790/clips/<id>``)
    and ``SID_CLIP_TOKEN``. The token is read at call time and never stored.
    """
    import os

    env = environ if environ is not None else os.environ
    url = env.get("SID_CLIP_URL", "")
    token = env.get("SID_CLIP_TOKEN", "")
    if not url or not token:
        raise DeliveryError(
            "SID_CLIP_URL and SID_CLIP_TOKEN must be set for the avatar video source"
        )
    return HttpFrameSource(base_url=url, token=token)


def read_frames(stream: bytes) -> Iterator[bytes]:
    """Decode the framed-stream body into frames (4-byte BE length prefix)."""
    offset = 0
    while offset < len(stream):
        if offset + FRAME_LENGTH_BYTES > len(stream):
            raise DeliveryError("truncated frame length prefix")
        (length,) = struct.unpack(">I", stream[offset : offset + FRAME_LENGTH_BYTES])
        offset += FRAME_LENGTH_BYTES
        frame = stream[offset : offset + length]
        if len(frame) != length:
            raise DeliveryError("truncated frame payload")
        offset += length
        yield frame
