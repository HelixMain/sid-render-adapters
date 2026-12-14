"""Lip-sync / talking-head adapter — the PREMIUM lane behind the render port.

This module is the real adapter module for the talking lane: it sits behind the
same :class:`RenderAdapter` contract as FLUX and Z-Image, consumes the same
canonical genome, and embeds the same ``genome_hash`` — the identity is never
the renderer's to change. What it does *not* do is pretend to have weights.

Two lanes are declared here, honestly:

**Free/local route.** A permissively licensed talking-head model would be the
default route, but none is available on this host: there is no MuseTalk or
EchoMimic checkpoint, ``torch`` is not installed, no CUDA device is visible,
and this repository ships no lip-sync inference backend. So the free/local
route is declared **unavailable by name** with the exact missing items
(:func:`free_local_route`). This module never fetches or bundles weights, and
it never returns placeholder frames or a stubbed pass: asking it for frames
raises :class:`LipSyncUnavailable` naming what is missing.

**Premium route.** Hosted lip-sync providers (HeyGen, LiveAvatar, Higgsfield)
are declared **registry-only, off by default** (:data:`PREMIUM_LIPSYNC_ADAPTERS`
and ``docs/provider-registry.example.json``): ``enabled: false`` with a vault
credential *reference* only. Dispatch to a disabled premium adapter is refused
by name before any job runs, and this module never resolves or prints a
credential value.

Fences kept (by policy, never waived here): no InsightFace-derived model, no
non-commercial (NC) weights, no vendored GPL tools (ComfyUI stays service-only
and unmodified if ever used). Distribution licence paperwork is Bino's and
does not block this contract.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import pathlib
from dataclasses import dataclass
from typing import Any

from ..contract import ModelInput, RenderAdapter, RenderRequest, Tier
from ..genome import CanonicalGenome

ADAPTER_NAME = "lipsync"
LIPSYNC_ADAPTER_VERSION = "0.1.0a1"
CAPABILITY_SCHEMA = "sid-render/lipsync-capability/1"

DEFAULT_NEGATIVE_ANCHORS = (
    "frozen mouth",
    "lip desync",
    "face warping",
    "blurry frames",
    "watermark",
)

# Exact wording of the free/local route declaration. ``{missing}`` is filled
# with the names of the items actually absent on the host, so the declaration
# can never claim more than what was probed.
FREE_ROUTE_REASON_TEMPLATE = (
    "free/local permissive talking-head route not available: missing {missing}; "
    "no MuseTalk or EchoMimic checkpoint is bundled or fetched, no lip-sync "
    "inference backend ships in this repo, and no placeholder frames are emitted"
)

# Premium hosted providers: declared here, selected only through a registry
# document, never enabled by default, credential references only.
PREMIUM_LIPSYNC_ADAPTERS: dict[str, dict[str, Any]] = {
    "heygen": {
        "adapter": "heygen",
        "transport": "hosted_api",
        "enabled": False,
        "credential": "vault reference only (e.g. vault:<company>/heygen)",
    },
    "liveavatar": {
        "adapter": "liveavatar",
        "transport": "hosted_api",
        "enabled": False,
        "credential": "vault reference only (e.g. vault:<company>/liveavatar)",
    },
    "higgsfield": {
        "adapter": "higgsfield",
        "transport": "hosted_api",
        "enabled": False,
        "credential": "vault reference only (e.g. vault:<company>/higgsfield)",
    },
}

FENCES = (
    "no InsightFace-derived model is used or bundled",
    "no non-commercial (NC) weights are used or bundled",
    "GPL tools (e.g. ComfyUI) are not vendored; service-only and unmodified if ever used",
    "weights are never fetched or bundled by this module",
    "credential values never appear in code, docs, logs or job records; "
    "vault/env/kms/file references only",
)

SUPPORTED_TRAITS = frozenset(
    {
        # The voice reference is the driving signal: speech drives mouth motion.
        "voice",
        # The lane animates a supplied portrait; reference frames are its input.
        "reference_images",
        # Output is a frame sequence, not a still.
        "num_frames",
        "seed",
        # Optional Tier B character LoRA (hash-bound by the base contract).
        "lora",
    }
)

SUPPORTED_PARAMETERS = frozenset(
    {
        # Only the voice profile reference reaches the model input; every other
        # canonical parameter belongs to the image lane that rendered the
        # portrait, and is refused by name in the parameter report.
        "voice.profile_ref",
    }
)

UNSUPPORTED_REASONS = {
    "age": "talking lane animates an already-rendered portrait; it does not reinterpret identity",
    "canonical_parameters": "canonical parameters reach this lane through their typed fields only",
    "face": "face identity is rendered by the image adapter; the talking lane only animates the portrait",
    "hair": "hair is rendered by the image adapter; the talking lane does not restyle the portrait",
    "skin": "skin is rendered by the image adapter; the talking lane does not restyle the portrait",
    "body": "body is rendered by the image adapter; the talking lane animates a head-and-shoulders portrait",
    "clothing": "portrait wardrobe is already rendered; the talking lane does not restyle the source frame",
    "accessories": "portrait accessories are already rendered; the talking lane does not restyle the source frame",
    "expressions": "expression is carried by the driving audio, not by the genome expression section",
    "motion": "head and gesture motion follow the driving audio; genome gait/gesture is not consumed",
    "geometry": "3D geometry belongs to the TalkingHead/VRM live lane, not this 2D talking lane",
    "textures": "2D talking lane does not consume texture assets",
    "rig": "2D talking lane does not consume a rig",
    "verification_thresholds": "QC thresholds are not a render input",
    "camera_angles": "talking lane keeps the source framing; camera angles are not rendered",
    "pose_references": "head pose follows the driving audio; pose references are not consumed",
    "depth_map": "2D talking lane does not consume depth",
}

PARAMETER_REASONS = {
    "voice.pitch": "pitch shaping happens in voice DNA, not in the lip-sync lane",
    "voice.rate": "speaking rate comes from the supplied audio track",
    "voice.accent": "accent comes from the supplied audio track",
}


class LipSyncUnavailable(RuntimeError):
    """Named refusal: the talking-head runtime, weights or backend are absent.

    Raised instead of returning frames when anything needed to synthesise is
    missing. No frames are produced, no weights are fetched, and no placeholder
    or stubbed pass is ever emitted.
    """

    def __init__(self, missing: tuple[str, ...], adapter: str = ADAPTER_NAME):
        self.missing = tuple(missing)
        self.adapter = adapter
        detail = ", ".join(self.missing) or "no reason recorded"
        super().__init__(
            f"{adapter} cannot produce frames: missing {detail}. "
            "No frames were produced; weights are never fetched or bundled "
            "and no placeholder frames are emitted."
        )


@dataclass(frozen=True)
class RuntimeProbe:
    """What this host actually has for a local talking-head run."""

    weights_path: str | None
    weights_present: bool
    torch_available: bool
    cuda_available: bool

    def missing(self) -> tuple[str, ...]:
        out: list[str] = []
        if not self.weights_present:
            out.append("weights")
        if not self.torch_available:
            out.append("torch")
        if not self.cuda_available:
            out.append("cuda")
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights_path": self.weights_path,
            "weights_present": self.weights_present,
            "torch_available": self.torch_available,
            "cuda_available": self.cuda_available,
            "missing": list(self.missing()),
        }


@dataclass(frozen=True)
class RouteAvailability:
    """One route's honest availability line: never blank, never guessed."""

    lane: str
    route: str
    available: bool
    reason: str
    probe: RuntimeProbe

    def to_dict(self) -> dict[str, Any]:
        return {
            "lane": self.lane,
            "route": self.route,
            "available": self.available,
            "reason": self.reason,
            "probe": self.probe.to_dict(),
        }


def probe_runtime(weights_path: str | pathlib.Path | None = None) -> RuntimeProbe:
    """Probe this host without reading weights or fetching anything."""
    path = str(weights_path) if weights_path else None
    weights_present = bool(path) and pathlib.Path(path).is_file()
    try:
        torch_available = importlib.util.find_spec("torch") is not None
    except (ImportError, ValueError):  # pragma: no cover - broken interpreter
        torch_available = False
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    cuda_available = pathlib.Path("/dev/nvidia0").exists() or (
        bool(cuda_visible) and cuda_visible != "-1"
    )
    return RuntimeProbe(
        weights_path=path,
        weights_present=weights_present,
        torch_available=torch_available,
        cuda_available=cuda_available,
    )


def free_local_route(
    weights_path: str | pathlib.Path | None = None,
) -> RouteAvailability:
    """The free/local talking route contract.

    Unavailable unless weights, torch, CUDA *and* an inference backend are
    present. This repository ships no inference backend, so the route stays
    unavailable and says why by name.
    """
    probe = probe_runtime(weights_path)
    missing = probe.missing() + ("inference backend",)
    reason = FREE_ROUTE_REASON_TEMPLATE.format(missing=", ".join(missing))
    return RouteAvailability(
        lane="free_local",
        route=ADAPTER_NAME,
        available=False,
        reason=reason,
        probe=probe,
    )


def capability_declaration(
    weights_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Machine-readable capability declaration for the talking lane."""
    return {
        "schema": CAPABILITY_SCHEMA,
        "adapter": ADAPTER_NAME,
        "adapter_version": LIPSYNC_ADAPTER_VERSION,
        "lane": "premium",
        "free_local_route": free_local_route(weights_path).to_dict(),
        "premium_adapters": {
            key: dict(PREMIUM_LIPSYNC_ADAPTERS[key])
            for key in sorted(PREMIUM_LIPSYNC_ADAPTERS)
        },
        "supported_traits": sorted(SUPPORTED_TRAITS),
        "supported_parameters": sorted(SUPPORTED_PARAMETERS),
        "frames_without_runtime": (
            "refused by name (LipSyncUnavailable); never faked, never stubbed"
        ),
        "fences": list(FENCES),
    }


class LipSyncAdapter(RenderAdapter):
    """Translate a canonical genome into a talking-head job specification.

    ``build_input`` produces the job spec only (audio-driven lip-sync bound to
    the portrait and the genome hash). Frame synthesis is a separate,
    fail-closed step: :meth:`render_frames` refuses by name when the runtime is
    absent, and this repository ships no local inference backend.
    """

    name = ADAPTER_NAME
    version = LIPSYNC_ADAPTER_VERSION
    supported_tiers = frozenset({Tier.A, Tier.B})
    supported_traits = SUPPORTED_TRAITS
    supported_parameters = SUPPORTED_PARAMETERS
    unsupported_reasons = UNSUPPORTED_REASONS
    parameter_reasons = PARAMETER_REASONS

    def declaration(self, weights_path: str | pathlib.Path | None = None) -> dict[str, Any]:
        return capability_declaration(weights_path)

    def build_input(
        self, genome: CanonicalGenome, request: RenderRequest
    ) -> ModelInput:
        self._check(genome, request)
        unsupported = self.report(genome, request)
        parameter_report = self.parameter_report(genome)
        probe = probe_runtime()
        missing = probe.missing()

        seed = request.seed if request.seed is not None else _derived_seed(genome)

        return ModelInput(
            renderer=self.name,
            adapter_version=self.version,
            tier=request.tier,
            prompt=self._build_prompt(genome, request),
            negative_anchors=DEFAULT_NEGATIVE_ANCHORS,
            seed=seed,
            reference_images=tuple(request.reference_images),
            camera_angles=(),
            pose_references=(),
            depth_map=None,
            face_conditioning={
                "source": "driving_audio",
                "portrait_references": len(request.reference_images),
                "references": [],
            },
            conditioning={
                "method": "audio_driven_talking_head",
                "driver": "voice",
                "num_frames": request.num_frames,
                # The job spec is not a frame: frames require render_frames(),
                # which refuses by name when the runtime is absent.
                "frames_produced": False,
                "runtime_available": not missing,
                "runtime_missing": list(missing),
                "free_local_route": free_local_route().to_dict(),
                "premium_lane": "registry-only, enabled:false, vault credential references",
            },
            lora=request.lora,
            genome_hash=genome.genome_hash,
            unsupported=unsupported,
            parameter_report=parameter_report,
        )

    def render_frames(
        self,
        genome: CanonicalGenome,
        request: RenderRequest | None = None,
        *,
        weights_path: str | pathlib.Path | None = None,
    ) -> Any:
        """Produce talking-head frames, or refuse by name.

        This repository bundles no lip-sync inference backend and never fetches
        weights, so the call always raises :class:`LipSyncUnavailable` naming
        what is missing. It never returns placeholder frames.
        """
        request = request or RenderRequest()
        self._check(genome, request)
        probe = probe_runtime(weights_path)
        missing = probe.missing() + ("inference backend",)
        raise LipSyncUnavailable(missing)

    def _build_prompt(self, genome: CanonicalGenome, request: RenderRequest) -> str:
        parts = ["talking-head animation of the supplied portrait, driven by the voice reference"]
        voice = genome.section("voice")
        if isinstance(voice, dict) and voice.get("profile_hash"):
            parts.append("lip motion bound to the voice profile reference")
        parts.append(f"{request.num_frames} frame(s)")
        return ", ".join(parts)


def _derived_seed(genome: CanonicalGenome) -> int:
    """Deterministic fallback seed bound to the genome hash (§13 seeds)."""
    digest = hashlib.sha256(genome.genome_hash.encode("ascii")).hexdigest()
    return int(digest[:8], 16) % (2**31)


def build_lipsync_input(
    genome_data: dict[str, Any], request: RenderRequest | None = None
) -> ModelInput:
    """Convenience entry point: raw genome dict -> talking-head job spec."""
    from ..genome import load_genome

    genome = load_genome(genome_data)
    return LipSyncAdapter().build_input(genome, request or RenderRequest())
