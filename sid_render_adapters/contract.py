"""Adapter interface contract: canonical genome in, model input out.

Handoff §13: each renderer receives the same canonical genome and
translates it into its own supported input format — reference images,
camera-angle sheets, pose references, depth maps, face conditioning,
model-specific prompts, model-specific LoRAs, seeds and negative anchors.

Handoff §11: a model-specific LoRA or adapter is a rendering aid, never
the authoritative identity.

Two tiers (§13):

- Tier A — no training: multi-reference conditioning and portable
  character assets.
- Tier B — premium identity: a character-specific LoRA, versioned and
  hash-bound to the character manifest.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from .genome import CONTRACT_VERSION, CanonicalGenome


class Tier(str, Enum):
    A = "A"
    B = "B"


class AdapterError(ValueError):
    """The genome/request pair cannot be translated by this adapter."""


@dataclass(frozen=True)
class LoraBinding:
    """A Tier B LoRA reference, hash-bound to the character manifest (§33).

    ``manifest_hash`` must match the genome's ``manifest_hash`` when the
    genome carries one; the adapter enforces the binding.
    """

    path: str
    version: str
    manifest_hash: str

    def validate(self) -> None:
        if not self.path:
            raise AdapterError("Tier B LoRA requires a non-empty 'path'")
        if not self.version:
            raise AdapterError("Tier B LoRA requires a non-empty 'version'")
        if not self.manifest_hash:
            raise AdapterError("Tier B LoRA requires a non-empty 'manifest_hash'")


@dataclass(frozen=True)
class RenderRequest:
    """What the caller asks a renderer to do with the genome."""

    tier: Tier = Tier.A
    seed: int | None = None
    reference_images: tuple[str, ...] = ()
    camera_angles: tuple[str, ...] = ()
    pose_references: tuple[str, ...] = ()
    depth_map: str | None = None
    num_frames: int = 1
    lora: LoraBinding | None = None

    def validate(self) -> None:
        if self.num_frames < 1:
            raise AdapterError("num_frames must be >= 1")
        if self.seed is not None and self.seed < 0:
            raise AdapterError("seed must be >= 0")
        if self.tier is Tier.B and self.lora is None:
            raise AdapterError("Tier B requires an LoRA binding")
        if self.tier is Tier.A and self.lora is not None:
            raise AdapterError("Tier A is no-training: an LoRA binding is not allowed")


@dataclass(frozen=True)
class ModelInput:
    """Renderer-specific model input produced by an adapter (§13)."""

    renderer: str
    adapter_version: str
    tier: Tier
    prompt: str
    negative_anchors: tuple[str, ...]
    seed: int
    reference_images: tuple[str, ...]
    camera_angles: tuple[str, ...]
    pose_references: tuple[str, ...]
    depth_map: str | None
    face_conditioning: Mapping[str, Any]
    conditioning: Mapping[str, Any]
    lora: LoraBinding | None
    genome_hash: str
    contract_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable view (deterministic key order)."""
        from dataclasses import asdict

        out = asdict(self)
        out["tier"] = self.tier.value
        return out


class RenderAdapter(ABC):
    """Base contract: a renderer translation layer, never an identity owner."""

    name: str
    version: str
    supported_tiers: frozenset[Tier]

    @abstractmethod
    def build_input(
        self, genome: CanonicalGenome, request: RenderRequest
    ) -> ModelInput:
        """Translate the canonical genome into this renderer's model input."""

    def _check(self, genome: CanonicalGenome, request: RenderRequest) -> None:
        request.validate()
        if request.tier not in self.supported_tiers:
            raise AdapterError(
                f"{self.name} supports tiers "
                f"{sorted(t.value for t in self.supported_tiers)}, "
                f"not {request.tier.value}"
            )
        if request.tier is Tier.B and request.lora is not None:
            request.lora.validate()
            manifest_hash = genome.manifest_hash
            if manifest_hash and request.lora.manifest_hash != manifest_hash:
                raise AdapterError(
                    "Tier B LoRA is not hash-bound to this genome: "
                    f"lora.manifest_hash={request.lora.manifest_hash[:16]}... "
                    f"!= genome.manifest_hash={manifest_hash[:16]}..."
                )
