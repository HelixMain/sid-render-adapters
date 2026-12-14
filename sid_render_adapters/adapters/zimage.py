"""Z-Image adapter — Tier A draft lane (cheap previews before a final render).

Purpose: produce a fast, low-cost draft of the same canonical genome so a
human can approve composition before a paid final render. It is a
translation layer, never an identity owner: the genome hash is embedded in
the output, and the identity itself is untouched.

Deliberately narrow (and honest about it):

- no LoRA (Tier A only): a draft must not create or consume a character
  LoRA, because that is where premium identity lives (§13 Tier B);
- no reference-image, pose or depth conditioning: drafts are text-only, so
  those request features are *reported* as unsupported, never ignored;
- no weights are fetched, loaded or bundled here — licensing of any Z-Image
  weights is tracked outside this file (open decision 8, untouched).

The adapter produces the model input specification only (genome in, model
input out), like every other adapter behind :class:`RenderAdapter`.
"""

from __future__ import annotations

import hashlib
from typing import Any

from ..contract import (
    ModelInput,
    RenderAdapter,
    RenderRequest,
    Tier,
)
from ..genome import CanonicalGenome
from ..mapping import motion_fragments, personality_fragments

ZIMAGE_ADAPTER_VERSION = "0.1.0a1"

DEFAULT_NEGATIVE_ANCHORS = (
    "deformed hands",
    "extra fingers",
    "low quality",
    "blurry",
    "watermark",
)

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
        "num_frames",
    }
)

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
        # A draft still shows attire and bearing, so formality maps honestly.
        # Energy and temperament are expression directions and this lane
        # renders a neutral expression only; both are refused by name.
        "personality.formality",
        # Animation: a draft still can show a stance, so posture maps to
        # prompt.posture; the temporal animation parameters are refused.
        "animation.posture",
    }
)

# Refusals this adapter words more precisely than the shared defaults.
PARAMETER_REASONS = {
    "personality.energy": "draft lane renders a neutral expression only",
    "personality.temperament": "draft lane renders a neutral expression only",
    "personality.humour": "draft lane renders a neutral expression only",
}

UNSUPPORTED_REASONS = {
    "reference_images": "draft lane is text-only: no reference conditioning",
    "camera_angles": "draft lane renders a single default view",
    "pose_references": "draft lane is text-only: no pose conditioning",
    "depth_map": "draft lane is text-only: no depth conditioning",
    "lora": "draft lane is Tier A by design: no character LoRA",
    "clothing": "draft prompt lane has no wardrobe mapping yet",
    "accessories": "draft prompt lane has no accessory mapping yet",
    "expressions": "draft lane renders a neutral expression only",
    "voice": "still-image draft: voice is bound elsewhere (voice DNA)",
    "geometry": "2D draft lane does not consume 3D geometry",
    "textures": "2D draft lane does not consume texture assets",
    "rig": "2D draft lane does not consume a rig",
    "verification_thresholds": "QC thresholds are not a render input",
}


class ZImageAdapter(RenderAdapter):
    """Translate a canonical genome into a Z-Image draft model input."""

    name = "zimage"
    version = ZIMAGE_ADAPTER_VERSION
    supported_tiers = frozenset({Tier.A})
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

        return ModelInput(
            renderer=self.name,
            adapter_version=self.version,
            tier=request.tier,
            prompt=self._build_prompt(genome),
            negative_anchors=DEFAULT_NEGATIVE_ANCHORS,
            seed=seed,
            reference_images=(),  # text-only lane; reported above when asked
            camera_angles=(),
            pose_references=(),
            depth_map=None,
            face_conditioning={"source": "prompt_only", "references": []},
            conditioning={
                "method": "text_only_draft",
                "num_frames": request.num_frames,
            },
            lora=None,
            genome_hash=genome.genome_hash,
            unsupported=unsupported,
            parameter_report=parameter_report,
        )

    def _build_prompt(self, genome: CanonicalGenome) -> str:
        parts: list[str] = []
        age = genome.age
        subject = f"{age}-year-old person" if age is not None else "person"
        parts.append(f"draft portrait of a {subject}")

        for block, suffix in (
            ("face", ""),
            ("hair", " hair"),
            ("skin", " skin"),
            ("body", " build"),
        ):
            fragment = genome.describe(block)
            if fragment:
                parts.append(f"{fragment}{suffix}")

        # Personality parameters this lane maps, from the explicit field table.
        parts.extend(personality_fragments(genome.raw, self.supported_parameters))
        parts.extend(motion_fragments(genome.raw, self.supported_parameters))

        extras = genome.describe("canonical_parameters")
        if extras:
            parts.append(extras)

        return ", ".join(parts)


def _derived_seed(genome: CanonicalGenome) -> int:
    """Deterministic fallback seed bound to the genome hash (§13 seeds)."""
    digest = hashlib.sha256(genome.genome_hash.encode("ascii")).hexdigest()
    return int(digest[:8], 16) % (2**31)


def build_zimage_input(
    genome_data: dict[str, Any], request: RenderRequest | None = None
) -> ModelInput:
    """Convenience entry point: raw genome dict -> Z-Image draft model input."""
    from ..genome import load_genome

    genome = load_genome(genome_data)
    return ZImageAdapter().build_input(genome, request or RenderRequest())
