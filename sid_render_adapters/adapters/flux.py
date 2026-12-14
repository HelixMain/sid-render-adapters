"""FLUX adapter — Tier A multi-reference conditioning, Tier B LoRA slot.

FLUX is one of the §14 benchmark targets. Licensing status of FLUX code
and weights is tracked under open decision 8 and is **not** resolved by
this file: no weights are fetched, loaded or bundled here. The adapter
produces the model input specification only (genome in, model input out).
"""

from __future__ import annotations

import hashlib
from typing import Any

from ..contract import (
    AdapterError,
    ModelInput,
    RenderAdapter,
    RenderRequest,
    Tier,
)
from ..genome import CanonicalGenome
from ..mapping import motion_fragments, personality_fragments

FLUX_ADAPTER_VERSION = "0.1.0a1"

# Generic negative anchors (§13 "seeds and negative anchors"). Not model
# claims — plain quality guards the caller may override per request.
DEFAULT_NEGATIVE_ANCHORS = (
    "deformed hands",
    "extra fingers",
    "low quality",
    "blurry",
    "watermark",
)

# Provisional field map, pending sid-character-engine's schema.
_HAIR_SUFFIX = " hair"
_BODY_LABEL = "build"

# Canonical traits this adapter honours. Everything else a genome carries is
# reported in ModelInput.unsupported — never dropped silently (§4/§8).
SUPPORTED_TRAITS = frozenset(
    {
        "age",
        "canonical_parameters",
        "face",
        "hair",
        "skin",
        "body",
        # The motion section is consumed at parameter level: posture is mapped
        # to prompt.posture, while gait/gesture/idle/expression-range/blink are
        # refused by name in the parameter report (see mapping.MOTION_FIELDS).
        "motion",
        "seed",
        "reference_images",
        "camera_angles",
        "pose_references",
        "depth_map",
        "lora",
        "num_frames",
    }
)

# Declared, human-readable reasons for the traits FLUX cannot honour.
SUPPORTED_PARAMETERS = frozenset(
    {
        # Appearance parameters that reach this adapter's prompt: age and the
        # flattened face/hair/skin/body blocks. Clothing and accessories are
        # separate sections and are reported instead.
        "appearance.age",
        "appearance.height_cm",
        "appearance.build",
        "appearance.face_shape",
        "appearance.eye_color",
        "appearance.eye_spacing",
        "appearance.nose",
        "appearance.skin_tone",
        "appearance.skin_markings",
        "appearance.hair_color",
        "appearance.hair_style",
        "appearance.hair_length",
        # Personality parameters with a real still-image field: energy reaches
        # the presence/stance wording, formality the attire/bearing wording.
        # Temperament (expression direction) and humour (behaviour over time)
        # are refused by name, not dropped.
        "personality.energy",
        "personality.formality",
        # Animation: a still frame can show a stance, so posture is mapped to
        # prompt.posture. Gait, gestures, idle motion, expression range and
        # blink rate need time and are refused by name.
        "animation.posture",
    }
)

# Refusals this adapter words more precisely than the shared defaults.
PARAMETER_REASONS = {
    "personality.temperament": (
        "demeanour is an expression direction and this lane has no expression "
        "mapping; the phrase is not rendered"
    ),
    "personality.humour": (
        "humour is behaviour over time; a single frame has no channel for it"
    ),
}

UNSUPPORTED_REASONS = {
    "clothing": "image prompt lane has no wardrobe mapping yet",
    "accessories": "image prompt lane has no accessory mapping yet",
    "expressions": "single-frame image lane has no expression mapping",
    "voice": "still-image renderer: voice is bound elsewhere (voice DNA)",
    "geometry": "2D still-image lane does not consume 3D geometry",
    "textures": "2D still-image lane does not consume texture assets",
    "rig": "2D still-image lane does not consume a rig",
    "verification_thresholds": "QC thresholds are not a render input",
}


class FLUXAdapter(RenderAdapter):
    """Translate a canonical genome into a FLUX model input."""

    name = "flux"
    version = FLUX_ADAPTER_VERSION
    supported_tiers = frozenset({Tier.A, Tier.B})
    supported_traits = SUPPORTED_TRAITS
    supported_parameters = SUPPORTED_PARAMETERS
    unsupported_reasons = UNSUPPORTED_REASONS
    parameter_reasons = PARAMETER_REASONS

    def build_input(
        self, genome: CanonicalGenome, request: RenderRequest
    ) -> ModelInput:
        self._check(genome, request)
        unsupported = self.report(genome, request)
        parameter_report = self.parameter_report(genome)

        seed = request.seed if request.seed is not None else _derived_seed(genome)
        prompt = self._build_prompt(genome, request)

        conditioning: dict[str, Any] = {
            # Tier A: multi-reference conditioning, no training (§13).
            "method": "multi_reference_conditioning",
            "num_references": len(request.reference_images),
            "num_frames": request.num_frames,
        }
        if request.tier is Tier.B:
            conditioning["method"] = "lora_plus_multi_reference_conditioning"

        face_conditioning: dict[str, Any] = {
            "source": "reference_images",
            "references": list(request.reference_images),
        }
        if genome.section("face") is not None:
            face_conditioning["genome_face_block"] = genome.describe("face")

        return ModelInput(
            renderer=self.name,
            adapter_version=self.version,
            tier=request.tier,
            prompt=prompt,
            negative_anchors=DEFAULT_NEGATIVE_ANCHORS,
            seed=seed,
            reference_images=request.reference_images,
            camera_angles=request.camera_angles,
            pose_references=request.pose_references,
            depth_map=request.depth_map,
            face_conditioning=face_conditioning,
            conditioning=conditioning,
            lora=request.lora,
            genome_hash=genome.genome_hash,
            unsupported=unsupported,
            parameter_report=parameter_report,
        )

    def _build_prompt(self, genome: CanonicalGenome, request: RenderRequest) -> str:
        parts: list[str] = []

        age = genome.age
        subject = f"{age}-year-old person" if age is not None else "person"
        parts.append(f"portrait of a {subject}")

        for block, suffix in (
            ("face", ""),
            ("hair", _HAIR_SUFFIX),
            ("skin", " skin"),
            ("body", f" {_BODY_LABEL}"),
        ):
            fragment = genome.describe(block)
            if fragment:
                parts.append(f"{fragment}{suffix}")

        # Personality parameters this lane maps, from the explicit field table.
        parts.extend(personality_fragments(genome.raw, self.supported_parameters))
        parts.extend(motion_fragments(genome.raw, self.supported_parameters))

        if request.camera_angles:
            parts.append(f"camera angle: {', '.join(request.camera_angles)}")

        # Optional caller-supplied style extras live in the genome's own
        # §11 sections; adapters never invent character traits.
        extras = genome.describe("canonical_parameters")
        if extras:
            parts.append(extras)

        return ", ".join(parts)


def _derived_seed(genome: CanonicalGenome) -> int:
    """Deterministic fallback seed bound to the genome hash (§13 seeds)."""
    digest = hashlib.sha256(genome.genome_hash.encode("ascii")).hexdigest()
    return int(digest[:8], 16) % (2**31)


def build_flux_input(
    genome_data: dict[str, Any], request: RenderRequest | None = None
) -> ModelInput:
    """Convenience entry point: raw genome dict -> FLUX model input."""
    from ..genome import load_genome

    genome = load_genome(genome_data)
    return FLUXAdapter().build_input(genome, request or RenderRequest())
