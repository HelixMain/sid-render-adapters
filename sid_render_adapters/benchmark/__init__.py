"""BuseyCard consistency benchmark package (handoff §14)."""

from .frames import Frame, patterned_frame, solid_frame
from .harness import (
    BenchmarkError,
    CostRecord,
    RendererReport,
    Thresholds,
    evaluate_sequence,
)
from .metrics import (
    AURAFACE_MEAN,
    DINOV2_MEAN,
    HERO_FRAME_FLOOR,
    AuraFaceEmbedder,
    DeterministicStubEmbedder,
    DINOv2Embedder,
    IdentityEmbedder,
    WeightsUnavailable,
    cosine,
)

__all__ = [
    "AURAFACE_MEAN",
    "AuraFaceEmbedder",
    "BenchmarkError",
    "CostRecord",
    "DINOV2_MEAN",
    "DeterministicStubEmbedder",
    "DINOv2Embedder",
    "Frame",
    "HERO_FRAME_FLOOR",
    "IdentityEmbedder",
    "RendererReport",
    "Thresholds",
    "WeightsUnavailable",
    "cosine",
    "evaluate_sequence",
    "patterned_frame",
    "solid_frame",
]
