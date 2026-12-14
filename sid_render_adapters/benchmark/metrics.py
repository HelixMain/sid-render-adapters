"""Identity metrics for the BuseyCard consistency benchmark (§14).

Licence posture (2026-12-14 decision, `docs/licence-posture.md`): licences
no longer block development. The free/local route is DINOv2-small
(Apache-2.0) as an ONNX file supplied by the caller via ``weights_path``
— this repo bundles no weights and fetches none itself. Without a
supplied ONNX file (or without the optional ``onnxruntime`` package)
``DINOv2Embedder`` raises ``WeightsUnavailable`` naming the exact stop.
``AuraFaceEmbedder`` stays fenced out (InsightFace-adjacent identity
stack); it raises ``WeightsUnavailable`` by policy, never silently.
- ``DeterministicStubEmbedder`` is a **test-only** stand-in that keeps the
  harness executable offline. It is not a real identity metric and must
  never be reported as AuraFace/DINOv2 evidence.

Proposed starting thresholds (§14, calibration targets — to be
re-established on a labeled dataset with human evaluation):

- AuraFace similarity >= 0.40 mean, no hero frame below 0.30
- DINOv2 similarity >= 0.70 mean
"""

from __future__ import annotations

import math
import os
from abc import ABC, abstractmethod

from .frames import Frame

# §14 calibration targets.
AURAFACE_MEAN = 0.40
HERO_FRAME_FLOOR = 0.30
DINOV2_MEAN = 0.70


class WeightsUnavailable(RuntimeError):
    """Metric weights are not present or not permitted on this route."""


class IdentityEmbedder(ABC):
    """Maps a frame to an identity embedding vector."""

    name: str
    real_metric: bool = False

    @abstractmethod
    def embed(self, frame: Frame) -> list[float]:
        """Return an L2-normalized embedding for the frame."""


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity in [-1, 1]; identical for equal vectors -> 1.0."""
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class DeterministicStubEmbedder(IdentityEmbedder):
    """TEST-ONLY deterministic embedding from coarse image statistics.

    Not AuraFace, not DINOv2: similar synthetic frames score similarly,
    which is all the harness tests need. Never use as benchmark evidence.
    """

    name = "stub-identity-v1"
    real_metric = False

    def embed(self, frame: Frame) -> list[float]:
        w, h, px = frame.width, frame.height, frame.pixels
        n = w * h
        # Per-channel means and a 4x4 luminance grid.
        means = [0.0, 0.0, 0.0]
        grid = [0.0] * 16
        grid_counts = [0] * 16
        for i in range(n):
            r, g, b = px[3 * i], px[3 * i + 1], px[3 * i + 2]
            means[0] += r
            means[1] += g
            means[2] += b
            col = min(3, (i % w) * 4 // w)
            row = min(3, (i // w) * 4 // h)
            cell = row * 4 + col
            grid[cell] += (r + g + b) / 3.0
            grid_counts[cell] += 1
        vec = [m / n / 255.0 for m in means]
        vec += [
            (grid[c] / grid_counts[c] / 255.0) if grid_counts[c] else 0.0
            for c in range(16)
        ]
        return _normalize(vec)


class _WeightsGatedEmbedder(IdentityEmbedder):
    """Shared gate: no weights are fetched or bundled by this repository.

    Weights arrive only as a caller-supplied local file path; the embedder
    either runs on that file or refuses by name with the exact stop.
    """

    real_metric = True

    def __init__(self, weights_path: str | None = None) -> None:
        self.weights_path = weights_path

    def _require_local_file(self) -> str:
        if not self.weights_path:
            raise WeightsUnavailable(
                f"{self.name}: no weights supplied. Pass weights_path= pointing "
                "at a locally supplied ONNX file; this repository fetches and "
                "bundles no weights."
            )
        if not os.path.exists(self.weights_path):
            raise WeightsUnavailable(
                f"{self.name}: weights not found at {self.weights_path!r}. "
                "Supply the ONNX file locally (size/licence recorded by caller)."
            )
        return self.weights_path


class AuraFaceEmbedder(_WeightsGatedEmbedder):
    """AuraFace backend, FENCED OUT by licence posture (2026-12-14).

    InsightFace-adjacent identity stacks stay out of the free route and
    out of the shipped code path. A future premium face-identity route,
    if ever needed, is a registry-selected adapter declared
    `enabled: false` with a vault reference, not this embedder.
    """

    name = "auraface"

    def embed(self, frame: Frame) -> list[float]:
        raise WeightsUnavailable(
            "auraface: fenced out by licence posture - InsightFace-adjacent "
            "identity stack is not permitted in this repo; use the DINOv2 "
            "free route or a registry-selected premium adapter (off by default)."
        )


class DINOv2Embedder(_WeightsGatedEmbedder):
    """DINOv2 similarity backend (target >= 0.70), free/local route.

    Runs a caller-supplied DINOv2-small ONNX export (Apache-2.0 weights)
    through the optional `onnxruntime` package. Embedding is the CLS
    token of `last_hidden_state`, L2-normalized. Frame pixels are
    nearest-neighbour resized to 224x224 and ImageNet-normalized - a
    declared approximation, not the reference processor's centre-crop.
    """

    name = "dinov2"
    _SIZE = 224
    _MEAN = (0.485, 0.456, 0.406)
    _STD = (0.229, 0.224, 0.225)

    def __init__(self, weights_path: str | None = None) -> None:
        super().__init__(weights_path)
        self._session = None

    def _runtime(self):
        path = self._require_local_file()
        if not path.endswith(".onnx"):
            raise WeightsUnavailable(
                f"dinov2: weights at {path!r} are not an .onnx file; the free "
                "route runs ONNX exports only (no torch dependency here)."
            )
        try:
            import onnxruntime as ort  # optional dependency, by design
        except ImportError as exc:
            raise WeightsUnavailable(
                "dinov2: onnxruntime is not installed (optional dependency); "
                "install it next to the supplied ONNX weights to run the pixel stage."
            ) from exc
        if self._session is None:
            self._session = ort.InferenceSession(
                path, providers=["CPUExecutionProvider"]
            )
        return self._session

    def embed(self, frame: Frame) -> list[float]:
        session = self._runtime()
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover - ort implies numpy
            raise WeightsUnavailable(
                "dinov2: numpy is not installed alongside onnxruntime."
            ) from exc
        size = self._SIZE
        w, h, px = frame.width, frame.height, frame.pixels
        arr = np.empty((1, 3, size, size), dtype=np.float32)
        for y in range(size):
            sy = min(y * h // size, h - 1)
            for x in range(size):
                sx = min(x * w // size, w - 1)
                i = 3 * (sy * w + sx)
                for c in range(3):
                    arr[0, c, y, x] = (px[i + c] / 255.0 - self._MEAN[c]) / self._STD[c]
        out = session.run(None, {"pixel_values": arr})[0]
        return _normalize([float(v) for v in out[0][0]])


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return vec
    return [x / norm for x in vec]
