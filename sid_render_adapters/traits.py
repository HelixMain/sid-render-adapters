"""The canonical trait set and the unsupported-trait record.

Why this exists (handoff §11/§13, master checklist §4/§8): every renderer
receives the *same* canonical genome, and every renderer supports a
different subset of it. The failure mode the checklist names is a
**silent drop** — an adapter that simply never reads ``clothing`` and
never says so. This module fixes the vocabulary; adapters then either
honour a trait or report it as unsupported.

Two groups of traits:

- ``GENOME_TRAITS`` — genome sections (the DNA a character carries).
  ``age`` and the four consumed prompt sections are consumed by every
  image adapter; the rest are §11 categories a given renderer may or may
  not be able to honour.
- ``REQUEST_TRAITS`` — per-render request features (reference images,
  camera angles, depth, LoRA, ...).

This module has no imports from the rest of the package, so both
``contract`` and the adapter registry can depend on it without cycles.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Genome sections a renderer may receive. Order is the reporting order.
GENOME_TRAITS = (
    "age",
    "canonical_parameters",
    "face",
    "hair",
    "skin",
    "body",
    "clothing",
    "accessories",
    "expressions",
    "motion",
    "voice",
    "geometry",
    "textures",
    "rig",
    "verification_thresholds",
)

# Per-render request features.
REQUEST_TRAITS = (
    "seed",
    "reference_images",
    "camera_angles",
    "pose_references",
    "depth_map",
    "lora",
    "num_frames",
)

CANONICAL_TRAITS = GENOME_TRAITS + REQUEST_TRAITS


class UnsupportedTraitError(ValueError):
    """Strict mode: the request needs a trait this renderer cannot honour."""

    def __init__(self, renderer: str, traits: tuple["UnsupportedTrait", ...]):
        names = ", ".join(t.name for t in traits)
        super().__init__(
            f"{renderer} cannot honour {len(traits)} requested trait(s): {names}. "
            "Nothing was dropped silently; re-run without strict mode to get the "
            "translated input plus an explicit unsupported-trait report."
        )
        self.renderer = renderer
        self.traits = traits


@dataclass(frozen=True)
class UnsupportedTrait:
    """One canonical trait a renderer cannot honour, stated explicitly."""

    name: str
    source: str  # "genome" | "request"
    present: str  # short description of what the genome/request carried
    reason: str  # why this renderer cannot honour it

    def to_dict(self) -> dict[str, str]:
        return {
            "trait": self.name,
            "source": self.source,
            "present": self.present,
            "reason": self.reason,
        }


def describe_present(value: Any) -> str:
    """Short, secret-free description of a present genome value."""
    if isinstance(value, dict):
        keys = ", ".join(sorted(str(k) for k in value)[:6])
        return f"object with keys: {keys}"
    if isinstance(value, (list, tuple)):
        return f"list of {len(value)} item(s)"
    return f"{type(value).__name__} value"
