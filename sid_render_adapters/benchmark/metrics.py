"""Identity metrics for the BuseyCard consistency benchmark (§14).

Seams, not implementations:

- ``AuraFaceEmbedder`` and ``DINOv2Embedder`` are the real metric
  backends. Their model weights must not be downloaded or bundled before
  open decision 8 (character reconstruction engine and commercial asset
  licenses), so both raise ``WeightsUnavailable`` until weights are
  supplied by an approved path.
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
    """Metric weights are not present; open decision 8 gates their use."""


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
    """Shared gate: no weights are fetched by this repository, ever."""

    real_metric = True

    def __init__(self, weights_path: str | None = None) -> None:
        self.weights_path = weights_path

    def _require_weights(self) -> None:
        if not self.weights_path:
            raise WeightsUnavailable(
                f"{self.name}: no weights supplied. Open decision 8 gates "
                "model-weight downloads for commercial use; this repository "
                "contains no weight-fetching code."
            )
        if not os.path.exists(self.weights_path):
            raise WeightsUnavailable(
                f"{self.name}: weights not found at {self.weights_path!r}. "
                "Weights must arrive through an approved path after decision 8."
            )
        raise NotImplementedError(
            f"{self.name}: inference backend lands with the approved "
            "metric stack (no torch dependency in the skeleton)."
        )

    def embed(self, frame: Frame) -> list[float]:
        self._require_weights()
        raise AssertionError("unreachable")  # pragma: no cover


class AuraFaceEmbedder(_WeightsGatedEmbedder):
    """AuraFace identity similarity backend (§14 target: >= 0.40)."""

    name = "auraceface"


class DINOv2Embedder(_WeightsGatedEmbedder):
    """DINOv2 similarity backend (§14 target: >= 0.70)."""

    name = "dinov2"


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return vec
    return [x / norm for x in vec]
