"""Cross-model consistency benchmark harness (handoff §14).

Measures, per renderer, over an ordered frame sequence (video identity is
judged during motion, not from stills only):

- facial identity similarity (mean per-frame vs the reference identity)
- hero-frame floor (no frame below 0.30)
- temporal drift (deviation from the first frame, consecutive-frame delta)
- cost per accepted generation

AuraFace >= 0.40 and DINOv2 >= 0.70 are calibration targets, not
guarantees — re-establish them with a labeled dataset and human review.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from .frames import Frame
from .metrics import (
    AURAFACE_MEAN,
    DINOV2_MEAN,
    HERO_FRAME_FLOOR,
    IdentityEmbedder,
    cosine,
)


@dataclass(frozen=True)
class Thresholds:
    """§14 proposed starting thresholds (calibration targets)."""

    identity_mean: float = AURAFACE_MEAN
    hero_floor: float = HERO_FRAME_FLOOR
    # §14 names DINOv2 >= 0.70 as a separate target; run it as a second
    # pass with identity_mean=DINOV2_MEAN. Kept explicit for clarity.
    dinov2_mean: float = DINOV2_MEAN
    # No numeric temporal-drift threshold exists in §14 yet: report-only.
    temporal_drift_max: float | None = None


@dataclass(frozen=True)
class CostRecord:
    """Cost per accepted generation (§14)."""

    total_cost: float
    currency: str
    attempted: int
    accepted: int

    @property
    def cost_per_accepted(self) -> float | None:
        if self.accepted <= 0:
            return None
        return self.total_cost / self.accepted

    def validate(self) -> None:
        if self.attempted < 0 or self.accepted < 0:
            raise ValueError("counts must be >= 0")
        if self.accepted > self.attempted:
            raise ValueError("accepted cannot exceed attempted")


@dataclass(frozen=True)
class FrameScore:
    index: int
    identity_similarity: float
    vs_first: float
    consecutive_delta: float | None


@dataclass(frozen=True)
class RendererReport:
    renderer: str
    embedder: str
    num_frames: int
    frame_scores: tuple[FrameScore, ...]
    mean_similarity: float
    min_similarity: float
    hero_frame_index: int
    max_drift_vs_first: float
    max_consecutive_delta: float | None
    passes_identity: bool
    passes_hero: bool
    passes_temporal: bool | None  # None = no threshold set (report-only)
    cost: CostRecord | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def cost_per_accepted(self) -> float | None:
        return self.cost.cost_per_accepted if self.cost else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "renderer": self.renderer,
            "embedder": self.embedder,
            "num_frames": self.num_frames,
            "frame_scores": [
                {
                    "index": s.index,
                    "identity_similarity": round(s.identity_similarity, 6),
                    "vs_first": round(s.vs_first, 6),
                    "consecutive_delta": (
                        None
                        if s.consecutive_delta is None
                        else round(s.consecutive_delta, 6)
                    ),
                }
                for s in self.frame_scores
            ],
            "mean_similarity": round(self.mean_similarity, 6),
            "min_similarity": round(self.min_similarity, 6),
            "hero_frame_index": self.hero_frame_index,
            "max_drift_vs_first": round(self.max_drift_vs_first, 6),
            "max_consecutive_delta": (
                None
                if self.max_consecutive_delta is None
                else round(self.max_consecutive_delta, 6)
            ),
            "passes_identity": self.passes_identity,
            "passes_hero": self.passes_hero,
            "passes_temporal": self.passes_temporal,
            "cost_per_accepted": self.cost_per_accepted,
            "notes": list(self.notes),
        }


class BenchmarkError(ValueError):
    """Invalid benchmark input."""


def evaluate_sequence(
    *,
    renderer: str,
    reference_embedding: Sequence[float],
    frames: Sequence[Frame],
    embedder: IdentityEmbedder,
    thresholds: Thresholds | None = None,
    cost: CostRecord | None = None,
) -> RendererReport:
    """Score one renderer's frame sequence against the reference identity.

    Requires at least two frames so motion and drift are measurable — a
    still image cannot satisfy §14's "judge video identity during motion".
    """
    thresholds = thresholds or Thresholds()
    if cost is not None:
        cost.validate()
    if len(frames) < 2:
        raise BenchmarkError(
            "§14 judges identity during motion: provide >= 2 frames"
        )
    indices = [f.index for f in frames]
    if indices != sorted(indices) or len(set(indices)) != len(indices):
        raise BenchmarkError("frames must be uniquely ordered by index")

    ref = list(reference_embedding)
    embeddings = [embedder.embed(f) for f in frames]

    scores: list[FrameScore] = []
    for i, emb in enumerate(embeddings):
        sim = cosine(ref, emb)
        vs_first = cosine(embeddings[0], emb)
        delta = None if i == 0 else 1.0 - cosine(embeddings[i - 1], emb)
        scores.append(
            FrameScore(
                index=frames[i].index,
                identity_similarity=sim,
                vs_first=vs_first,
                consecutive_delta=delta,
            )
        )

    similarities = [s.identity_similarity for s in scores]
    mean_sim = sum(similarities) / len(similarities)
    min_sim = min(similarities)
    hero_idx = scores[similarities.index(min_sim)].index
    max_drift = max(1.0 - s.vs_first for s in scores)
    deltas = [s.consecutive_delta for s in scores if s.consecutive_delta is not None]
    max_delta = max(deltas) if deltas else None

    passes_identity = mean_sim >= thresholds.identity_mean
    passes_hero = min_sim >= thresholds.hero_floor
    if thresholds.temporal_drift_max is not None:
        worst = max(max_drift, max_delta or 0.0)
        passes_temporal: bool | None = worst <= thresholds.temporal_drift_max
    else:
        passes_temporal = None

    notes: list[str] = []
    if not embedder.real_metric:
        notes.append(
            f"embedder {embedder.name!r} is a test stub — not benchmark evidence"
        )
    if thresholds.temporal_drift_max is None:
        notes.append("no temporal-drift threshold set (§14 defines none yet)")

    return RendererReport(
        renderer=renderer,
        embedder=embedder.name,
        num_frames=len(frames),
        frame_scores=tuple(scores),
        mean_similarity=mean_sim,
        min_similarity=min_sim,
        hero_frame_index=hero_idx,
        max_drift_vs_first=max_drift,
        max_consecutive_delta=max_delta,
        passes_identity=passes_identity,
        passes_hero=passes_hero,
        passes_temporal=passes_temporal,
        cost=cost,
        notes=tuple(notes),
    )
