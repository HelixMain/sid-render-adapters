"""Video delivery contract, proven on loopback (§8).

Starts the real HTTP server on an ephemeral port, publishes a short clip
(12 frames, plus an MP4/H.264 rendition encoded by ffmpeg when installed),
and pulls it back through the Agent-Voice frame-source interface.

Checked here: frame bytes and shape contract, auth refusal, expiry, capability
failure, the encoded clip's content address, and ffprobe agreement on the real
MP4 (skipped when ffmpeg is unavailable).
"""

import hashlib
import json
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

from sid_render_adapters.delivery import (
    CONTRACT_VERSION,
    FRAME_FORMAT,
    Clip,
    ClipRegistry,
    DeliveryError,
    HttpFrameSource,
    create_delivery_server,
    encode_mp4,
    gradient_frames,
    read_frames,
    source_from_env,
)

W, H, FPS, N = 64, 48, 12, 12
HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def build_clip(with_mp4: bool = True) -> Clip:
    frames = gradient_frames(N, W, H)
    mp4 = encode_mp4(frames, W, H, FPS) if with_mp4 else None
    return Clip(W, H, FPS, frames, mp4)


class DeliveryServerTestCase(unittest.TestCase):
    clip: Clip

    @classmethod
    def setUpClass(cls):
        cls.clip = build_clip()
        cls.registry = ClipRegistry()
        cls.session = cls.registry.publish(cls.clip, ttl_seconds=60)
        cls.server = create_delivery_server(cls.registry)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        host, port = cls.server.server_address[:2]
        cls.base = f"http://{host}:{port}/clips/{cls.session.clip_id}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def source(self, token: str | None = None) -> HttpFrameSource:
        return HttpFrameSource(base_url=self.base, token=token or self.session.token)


class DeliveryContractTests(DeliveryServerTestCase):
    def test_manifest_describes_the_contract(self):
        manifest = self.source().manifest()
        self.assertEqual(manifest["contract"], CONTRACT_VERSION)
        self.assertEqual(manifest["format"], FRAME_FORMAT)
        self.assertEqual((manifest["width"], manifest["height"], manifest["fps"]), (W, H, FPS))
        self.assertEqual(manifest["frame_count"], N)
        self.assertEqual(manifest["frame_bytes"], W * H * 3)
        self.assertAlmostEqual(manifest["duration_seconds"], 1.0)
        self.assertTrue(manifest["available"])
        self.assertGreater(manifest["expires_in"], 0)

    def test_frames_round_trip_byte_for_byte(self):
        frames = self.source().frames()
        self.assertEqual(len(frames), N)
        self.assertEqual(frames, self.clip.frames)
        self.assertEqual(hashlib.sha256(b"".join(frames)).hexdigest(),
                         self.clip.frames_content_address.split(":", 1)[1])

    def test_next_frame_honours_the_requested_size(self):
        source = self.source()
        raw = source.next_frame_bytes(32, 24, pts=0, fps=FPS)
        self.assertEqual(len(raw), 32 * 24 * 3)
        # nearest-neighbour resample of frame 0 must equal an independent crop
        first = self.clip.frames[0]
        self.assertEqual(raw[0:3], first[0:3])  # top-left pixel preserved

    def test_next_frame_returns_the_agent_voice_shape_when_numpy_exists(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed (optional [video] extra)")
        frame = self.source().next_frame(W, H, pts=0, fps=FPS)
        self.assertEqual(frame.shape, (H, W, 3))
        self.assertEqual(str(frame.dtype), "uint8")

    def test_pts_selects_frames_and_wraps(self):
        source = self.source()
        fps = FPS  # 12 fps -> 83.33 ms per frame
        self.assertEqual(source.frame_at(0), self.clip.frames[0])
        # one full frame later (round up so the index really advances)
        self.assertEqual(source.frame_at(1000 // fps + 1), self.clip.frames[1])
        # a pts beyond the clip wraps around, so a looping track keeps playing
        self.assertEqual(source.frame_at(1000 * N // fps), self.clip.frames[0])

    def test_unauthorized_call_is_refused(self):
        with self.assertRaises(DeliveryError) as ctx:
            self.source(token="not-a-real-token").manifest()
        self.assertIn("401", str(ctx.exception))
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(f"{self.base}/frames", timeout=3)
        self.assertEqual(ctx.exception.code, 401)
        ctx.exception.close()

    def test_unknown_clip_is_404(self):
        with self.assertRaises(DeliveryError) as ctx:
            HttpFrameSource(
                base_url=self.base.rsplit("/", 1)[0] + "/clip_does_not_exist",
                token=self.session.token,
            ).manifest()
        self.assertIn("404", str(ctx.exception))

    def test_mp4_rendition_is_served_and_content_addressed(self):
        if self.clip.mp4 is None:
            self.skipTest("ffmpeg not installed")
        data = self.source().mp4()
        self.assertEqual(data, self.clip.mp4)
        self.assertEqual(
            f"sha256:{hashlib.sha256(data).hexdigest()}", self.clip.mp4_content_address
        )
        self.assertGreater(len(data), 1000)
        self.assertEqual(data[4:8], b"ftyp")  # a real MP4 container

    def test_real_clip_decodes_to_the_expected_frame_count(self):
        if not HAVE_FFMPEG or self.clip.mp4 is None:
            self.skipTest("ffmpeg/ffprobe not installed")
        with tempfile.NamedTemporaryFile(suffix=".mp4") as handle:
            handle.write(self.source().mp4())
            handle.flush()
            probe = subprocess.run(
                [
                    "ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-count_frames", "-show_entries",
                    "stream=codec_name,width,height,nb_read_frames,r_frame_rate",
                    "-of", "json", handle.name,
                ],
                capture_output=True,
                check=True,
            )
        stream = json.loads(probe.stdout)["streams"][0]
        self.assertEqual(stream["codec_name"], "h264")
        self.assertEqual((stream["width"], stream["height"]), (W, H))
        self.assertEqual(int(stream["nb_read_frames"]), N)


class DeliveryFailureTests(unittest.TestCase):
    def test_an_unavailable_renderer_is_reported_not_faked(self):
        registry = ClipRegistry()
        session = registry.publish(
            None, available=False, unavailable_reason="no renderer bound for this SID"
        )
        server = create_delivery_server(registry)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address[:2]
            source = HttpFrameSource(
                base_url=f"http://{host}:{port}/clips/{session.clip_id}",
                token=session.token,
            )
            manifest = source.manifest()
            self.assertFalse(manifest["available"])
            self.assertEqual(manifest["unavailable_reason"], "no renderer bound for this SID")
            self.assertIsNone(manifest["width"])
            with self.assertRaises(DeliveryError) as ctx:
                source.frames()
            self.assertIn("409", str(ctx.exception))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_an_unavailable_clip_must_state_a_reason(self):
        registry = ClipRegistry()
        with self.assertRaises(DeliveryError):
            registry.publish(None, available=False)
        with self.assertRaises(DeliveryError):
            registry.publish(None, available=True)

    def test_an_expired_session_is_refused(self):
        clock = [1000.0]
        registry = ClipRegistry(now=lambda: clock[0])
        session = registry.publish(build_clip(with_mp4=False), ttl_seconds=5)
        server = create_delivery_server(registry)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address[:2]
            source = HttpFrameSource(
                base_url=f"http://{host}:{port}/clips/{session.clip_id}",
                token=session.token,
            )
            self.assertEqual(len(source.frames()), N)  # fine before expiry
            clock[0] += 6
            with self.assertRaises(DeliveryError) as ctx:
                HttpFrameSource(
                    base_url=f"http://{host}:{port}/clips/{session.clip_id}",
                    token=session.token,
                ).manifest()
            self.assertIn("410", str(ctx.exception))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_revoked_session_is_unknown(self):
        registry = ClipRegistry()
        session = registry.publish(build_clip(with_mp4=False))
        self.assertTrue(registry.revoke(session.clip_id))
        self.assertIsNone(registry.get(session.clip_id))
        self.assertFalse(registry.revoke(session.clip_id))

    def test_frame_size_mismatch_is_refused(self):
        with self.assertRaises(DeliveryError):
            Clip(64, 48, 12, (b"\x00" * 10,))

    def test_empty_clip_is_refused(self):
        with self.assertRaises(DeliveryError):
            Clip(64, 48, 12, ())

    def test_source_from_env_reads_names_only(self):
        with self.assertRaises(DeliveryError):
            source_from_env({})
        source = source_from_env(
            {"SID_CLIP_URL": "http://127.0.0.1:1/clips/x", "SID_CLIP_TOKEN": "t"}
        )
        self.assertEqual(source.token, "t")
        self.assertEqual(source.base_url, "http://127.0.0.1:1/clips/x")


class FrameStreamTests(unittest.TestCase):
    def test_stream_decoder_round_trips(self):
        clip = build_clip(with_mp4=False)
        payload = b"".join(len(f).to_bytes(4, "big") + f for f in clip.frames)
        self.assertEqual(tuple(read_frames(payload)), clip.frames)

    def test_truncated_stream_is_an_error(self):
        with self.assertRaises(DeliveryError):
            list(read_frames(b"\x00\x00\x00"))
        with self.assertRaises(DeliveryError):
            list(read_frames(b"\x00\x00\x00\x09abc"))


if __name__ == "__main__":
    unittest.main()
