"""Explicit parameter-to-field mappings for the prompt lane (§4).

Why a table instead of a docstring: the checklist asks that each canonical
parameter be *mapped explicitly* to a renderer field, or refused by name. A
mapping written down next to the code can be tested — a test renders two
genomes that differ in one parameter and asserts the mapped field changed.

Fields are dotted paths into :class:`~sid_render_adapters.contract.ModelInput`:

- ``prompt.subject``      — the age phrase of the subject line;
- ``prompt.presence``     — energy level, as stance/presence wording;
- ``prompt.register``     — formality, as attire and bearing wording;
- ``prompt.demeanour``    — temperament, as an expression direction. Mapped
  here for a future lane that renders expressions; today's still-image lanes
  refuse it, because they refuse the expression mapping as a whole;
- ``prompt.posture``      — posture, as a still pose phrase (a frame can show a
  stance, so still lanes honour this one);
- ``conditioning.motion`` / ``conditioning.expressions`` /
  ``conditioning.blink_rate`` — gait, gesture set, idle motion, expression
  range and blink rate. No current adapter declares these fields: they need a
  temporal (video) lane, so every image lane refuses them by name.

The appearance parameters reach the prompt through the genome's own
face/hair/skin/body blocks (``genome.describe``), so they need no phrase table
here; they are listed as mapped for completeness of the report.

**Voice is not mapped to pixels by any image lane.** ``voice.profile_ref`` is a
reference to audio DNA; it is bound as a voice reference with provenance by
``sid_character_engine.voice_dna`` and refused here by name, so no still lane
can pretend it rendered a voice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class FieldMapping:
    """One canonical parameter and the model-input field it lands in."""

    parameter: str
    field: str
    note: str


# Appearance parameters that reach the prompt as the genome's own blocks. The
# value is flattened by CanonicalGenome.describe(), not re-worded here.
_APPEARANCE_PROMPT_FIELDS: tuple[FieldMapping, ...] = tuple(
    FieldMapping(pid, "prompt.subject" if pid == "appearance.age" else "prompt.appearance", note)
    for pid, note in (
        ("appearance.age", "subject age phrase"),
        ("appearance.height_cm", "flattened body block"),
        ("appearance.build", "flattened body block"),
        ("appearance.face_shape", "flattened face block"),
        ("appearance.eye_color", "flattened face block"),
        ("appearance.eye_spacing", "flattened face block"),
        ("appearance.nose", "flattened face block"),
        ("appearance.skin_tone", "flattened skin block"),
        ("appearance.skin_markings", "flattened skin block"),
        ("appearance.hair_color", "flattened hair block"),
        ("appearance.hair_style", "flattened hair block"),
        ("appearance.hair_length", "flattened hair block"),
    )
)

# Personality parameters and the prompt field each one drives.
PERSONALITY_FIELDS: dict[str, str] = {
    "personality.temperament": "prompt.demeanour",
    "personality.energy": "prompt.presence",
    "personality.formality": "prompt.register",
}

# Animation parameters and the model-input field each one needs. Only posture
# is a still-image field today; the rest are temporal and stay unmapped until a
# video lane declares them.
MOTION_FIELDS: dict[str, str] = {
    "animation.posture": "prompt.posture",
    "animation.gait": "conditioning.motion",
    "animation.gesture_set": "conditioning.motion",
    "animation.idle_motion": "conditioning.motion",
    "animation.expression_range": "conditioning.expressions",
    "animation.blink_rate": "conditioning.blink_rate",
}

ENERGY_PHRASES: dict[str, str] = {
    "low": "calm, quiet presence",
    "medium": "relaxed, even presence",
    "high": "energetic, animated presence",
}

FORMALITY_PHRASES: dict[str, str] = {
    "casual": "casual styling and relaxed attire",
    "neutral": "understated everyday styling",
    "formal": "formal attire and composed bearing",
}

_MAX_FRAGMENT = 120

# Default reason for every canonical parameter no image lane maps. An adapter
# overrides an entry when its own limitation is more specific.
DEFAULT_PARAMETER_REASONS: dict[str, str] = {
    "appearance.clothing": "prompt lane has no wardrobe mapping yet",
    "appearance.accessories": "prompt lane has no accessory mapping yet",
    "personality.temperament": "demeanour is an expression direction: still-image lanes refuse the expression mapping",
    "personality.humour": "a still frame carries no behaviour over time: humour has no visual field",
    "voice.profile_ref": "audio DNA reference: bound as a voice binding, never rendered as pixels",
    "voice.pitch": "audio-only parameter: no pixel field in an image lane",
    "voice.rate": "audio-only parameter: no pixel field in an image lane",
    "voice.accent": "audio-only parameter: no pixel field in an image lane",
    "animation.posture": "still-image lane has no posture field declared",
    "animation.gait": "no current adapter has a gait channel: needs a temporal (video) lane",
    "animation.gesture_set": "no current adapter has a gesture channel: a gesture set is a vocabulary over time",
    "animation.idle_motion": "no current adapter has an idle-motion channel: needs a temporal (video) lane",
    "animation.expression_range": "expression range is a sequence; a still frame renders one expression",
    "animation.blink_rate": "blink rate is temporal; a still frame has no blink",
}


def appearance_fields() -> tuple[FieldMapping, ...]:
    return _APPEARANCE_PROMPT_FIELDS


def personality_fields(supported: Iterable[str]) -> dict[str, str]:
    """The personality mappings one adapter declares support for."""
    return {
        parameter: field
        for parameter, field in PERSONALITY_FIELDS.items()
        if parameter in set(supported)
    }


def _tidy(value: Any) -> str:
    """One-line, bounded prompt fragment from a genome string."""
    text = " ".join(str(value).split())
    return text[:_MAX_FRAGMENT]


def motion_fields(supported: Iterable[str]) -> dict[str, str]:
    """The animation mappings one adapter declares support for."""
    return {
        parameter: field
        for parameter, field in MOTION_FIELDS.items()
        if parameter in set(supported)
    }


def motion_fragments(raw: Mapping[str, Any], supported: Iterable[str]) -> list[str]:
    """Prompt fragments for the animation parameters this adapter maps.

    Only posture is a still-image field: a frame can show a stance. Gait,
    gestures, idle motion, expression range and blink rate need time, so they
    are not folded into a still prompt even when the genome carries them. The
    adapter's parameter report names each one as refused.
    """
    supported_set = set(supported)
    if "animation.posture" not in supported_set:
        return []
    motion = raw.get("motion")
    if not isinstance(motion, Mapping):
        return []
    posture = motion.get("posture")
    if not isinstance(posture, str) or not posture.strip():
        return []
    return [f"{_tidy(posture)} posture"]


def personality_fragments(
    raw: Mapping[str, Any], supported: Iterable[str]
) -> list[str]:
    """Prompt fragments for the personality parameters this adapter maps.

    Order follows the canonical registry (temperament, energy, formality) so
    the same genome always yields the same prompt. A parameter this adapter
    does not map is not silently skipped: it never reaches this function's
    output, and the adapter's parameter report names it as refused.
    """
    supported_set = set(supported)
    personality = raw.get("personality")
    if not isinstance(personality, Mapping):
        return []

    fragments: list[str] = []
    if "personality.temperament" in supported_set:
        value = personality.get("temperament")
        if isinstance(value, str) and value.strip():
            fragments.append(f"{_tidy(value)} demeanour")
    if "personality.energy" in supported_set:
        value = personality.get("energy")
        if value in ENERGY_PHRASES:
            fragments.append(ENERGY_PHRASES[str(value)])
    if "personality.formality" in supported_set:
        value = personality.get("formality")
        if value in FORMALITY_PHRASES:
            fragments.append(FORMALITY_PHRASES[str(value)])
    return fragments
