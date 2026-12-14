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

No silent drops (§4/§8 of the master checklist): an adapter declares the
canonical traits it can honour in ``supported_traits``. Anything present
in the genome or the request that is not in that set is returned in
``ModelInput.unsupported`` with a reason — never quietly ignored. Callers
that cannot accept a partial render set ``RenderRequest(strict=True)``
and get a :class:`UnsupportedTraitError` instead.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from .genome import CONTRACT_VERSION, CanonicalGenome
from .mapping import DEFAULT_PARAMETER_REASONS
from .parameters import CANONICAL_PARAMETER_IDS, parameter_coverage
from .traits import (
    GENOME_TRAITS,
    REQUEST_TRAITS,
    UnsupportedTrait,
    UnsupportedTraitError,
    describe_present,
)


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
    # Opt in to fail-closed translation: raise when a requested trait is not
    # supported, instead of returning the input plus an unsupported report.
    strict: bool = False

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
    # Every canonical trait this renderer could not honour, with a reason.
    unsupported: tuple[UnsupportedTrait, ...] = ()
    # Parameter-level coverage numbers (appearance/personality/voice/animation).
    parameter_report: Mapping[str, Any] = field(default_factory=dict)
    contract_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable view (deterministic key order)."""
        from dataclasses import asdict

        out = asdict(self)
        out["tier"] = self.tier.value
        out["unsupported"] = [trait.to_dict() for trait in self.unsupported]
        return out

    @property
    def fully_supported(self) -> bool:
        """True only when nothing present was reported unsupported."""
        return not self.unsupported


class RenderAdapter(ABC):
    """Base contract: a renderer translation layer, never an identity owner."""

    name: str
    version: str
    supported_tiers: frozenset[Tier]
    # Canonical traits (see `traits.CANONICAL_TRAITS`) this renderer honours.
    supported_traits: frozenset[str] = frozenset()
    # Why a trait is not supported; missing entries get a generic reason.
    unsupported_reasons: Mapping[str, str] = {}
    # Canonical parameter ids (see `parameters.CANONICAL_PARAMETER_IDS`) this
    # renderer maps. Everything present and not declared here is reported.
    supported_parameters: frozenset[str] = frozenset()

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

    # ---- unsupported-trait reporting (§4/§8) -------------------------

    def unsupported_reason(self, trait: str) -> str:
        return self.unsupported_reasons.get(
            trait, f"{self.name} has no mapping for '{trait}'"
        )

    def present_traits(
        self, genome: CanonicalGenome, request: RenderRequest
    ) -> tuple[UnsupportedTrait, ...]:
        """Canonical traits present in this genome/request that this
        renderer declares it cannot honour."""
        found: list[UnsupportedTrait] = []
        raw = genome.raw

        for trait in GENOME_TRAITS:
            if trait in self.supported_traits:
                continue
            value = raw.get(trait)
            if value is None or (isinstance(value, (dict, list, tuple)) and not value):
                continue
            found.append(
                UnsupportedTrait(
                    name=trait,
                    source="genome",
                    present=describe_present(value),
                    reason=self.unsupported_reason(trait),
                )
            )

        requested = {
            "seed": request.seed is not None,
            "reference_images": bool(request.reference_images),
            "camera_angles": bool(request.camera_angles),
            "pose_references": bool(request.pose_references),
            "depth_map": request.depth_map is not None,
            "lora": request.lora is not None,
            "num_frames": request.num_frames != 1,
        }
        for trait in REQUEST_TRAITS:
            if trait in self.supported_traits or not requested.get(trait, False):
                continue
            found.append(
                UnsupportedTrait(
                    name=trait,
                    source="request",
                    present="requested for this render",
                    reason=self.unsupported_reason(trait),
                )
            )

        return tuple(found)

    def parameter_refusal_reason(self, parameter_id: str) -> str:
        """Why this renderer refuses one canonical parameter (never blank)."""
        return self.parameter_reasons.get(
            parameter_id,
            DEFAULT_PARAMETER_REASONS.get(
                parameter_id,
                f"{self.name} has no field mapping for '{parameter_id}'",
            ),
        )

    def parameter_reason_map(self) -> dict[str, str]:
        """Refusal reasons for every canonical parameter this renderer refuses."""
        return {
            pid: self.parameter_refusal_reason(pid)
            for pid in CANONICAL_PARAMETER_IDS
            if pid not in self.supported_parameters
        }

    def parameter_report(self, genome: CanonicalGenome) -> dict[str, Any]:
        """Coverage numbers for every canonical parameter present in this genome."""
        undeclared = set(self.supported_parameters) - set(CANONICAL_PARAMETER_IDS)
        if undeclared:
            raise AdapterError(
                f"{self.name} declares parameters outside the canonical set: "
                f"{sorted(undeclared)}"
            )
        return parameter_coverage(
            set(self.supported_parameters),
            genome.raw,
            self.parameter_reason_map(),
        )

    def report(
        self, genome: CanonicalGenome, request: RenderRequest
    ) -> tuple[UnsupportedTrait, ...]:
        """The report every adapter embeds in its ``ModelInput``.

        Raises :class:`UnsupportedTraitError` in strict mode; otherwise the
        caller receives the translated input *and* the report, so nothing is
        lost silently.
        """
        traits = self.present_traits(genome, request)
        if request.strict and traits:
            raise UnsupportedTraitError(self.name, traits)
        return traits
