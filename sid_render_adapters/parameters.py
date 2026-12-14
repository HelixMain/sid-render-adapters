"""Canonical parameter coverage — the render-side mirror of the DNA registry.

`sid-character-engine` owns the canonical parameter registry
(``sid_character_engine.parameters``); this module mirrors the ids and paths so
a render adapter can say, parameter by parameter, what it honoured. A parity
test in the character engine compares these ids with
``docs/support-matrix.json`` (generated from this code).

Coverage is always reported as numbers from code:

- per group — appearance / personality / voice / animation — how many present
  parameters the adapter honoured, and how many it refused;
- in total — honoured / present.

No adapter may claim a parameter it does not map: the supported set is declared
next to the adapter, and :func:`parameter_coverage` only counts what is
declared *and* present.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

PARAMETER_GROUPS = ("appearance", "personality", "voice", "animation")

# Canonical parameter id -> genome path. Mirrors sid-character-engine's
# registry one-for-one (parity-tested).
PARAMETER_PATHS: dict[str, tuple[str, ...]] = {
    "appearance.age": ("age",),
    "appearance.height_cm": ("body", "height_cm"),
    "appearance.build": ("body", "build"),
    "appearance.face_shape": ("face", "shape"),
    "appearance.eye_color": ("face", "eyes", "color"),
    "appearance.eye_spacing": ("face", "eyes", "spacing"),
    "appearance.nose": ("face", "nose"),
    "appearance.skin_tone": ("skin", "tone"),
    "appearance.skin_markings": ("skin", "markings"),
    "appearance.hair_color": ("hair", "color"),
    "appearance.hair_style": ("hair", "style"),
    "appearance.hair_length": ("hair", "length"),
    "appearance.clothing": ("clothing",),
    "appearance.accessories": ("accessories",),
    "personality.temperament": ("personality", "temperament"),
    "personality.energy": ("personality", "energy"),
    "personality.humour": ("personality", "humour"),
    "personality.formality": ("personality", "formality"),
    "voice.profile_ref": ("voice", "profile_hash"),
    "voice.pitch": ("voice", "pitch"),
    "voice.rate": ("voice", "rate"),
    "voice.accent": ("voice", "accent"),
    "animation.posture": ("motion", "posture"),
    "animation.gait": ("motion", "gait"),
    "animation.gesture_set": ("motion", "gesture_set"),
    "animation.idle_motion": ("motion", "idle_motion"),
    "animation.expression_range": ("expressions",),
    "animation.blink_rate": ("motion", "blink_rate"),
}

CANONICAL_PARAMETER_IDS: tuple[str, ...] = tuple(PARAMETER_PATHS)


def parameters_in_group(group: str) -> tuple[str, ...]:
    return tuple(pid for pid in CANONICAL_PARAMETER_IDS if pid.split(".", 1)[0] == group)


def _get_path(document: Mapping[str, Any], path: Iterable[str]) -> Any:
    node: Any = document
    for key in path:
        if not isinstance(node, Mapping) or key not in node:
            return None
        node = node[key]
    return node


def present_parameters(genome_raw: Mapping[str, Any]) -> tuple[str, ...]:
    """Canonical parameters carried by this genome, in registry order."""
    return tuple(
        pid
        for pid, path in PARAMETER_PATHS.items()
        if _get_path(genome_raw, path) is not None
    )


def parameter_coverage(
    supported: frozenset[str] | set[str],
    genome_raw: Mapping[str, Any],
    reasons: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Per-group and total coverage numbers for one adapter on one genome.

    ``reasons`` maps a parameter id to why the adapter refused it; the result
    carries a ``refused_details`` list so no refusal is a bare count. A missing
    reason still yields an explicit entry with a generic wording — a present
    parameter is never omitted from the report.
    """
    present = present_parameters(genome_raw)
    present_set = set(present)
    honoured = [pid for pid in present if pid in supported]
    refused = [pid for pid in present if pid not in supported]

    groups: dict[str, dict[str, Any]] = {}
    for group in PARAMETER_GROUPS:
        in_group = [pid for pid in present if pid.startswith(group + ".")]
        group_honoured = [pid for pid in in_group if pid in supported]
        groups[group] = {
            "present": len(in_group),
            "honoured": len(group_honoured),
            "refused": len(in_group) - len(group_honoured),
            "coverage": (len(group_honoured) / len(in_group)) if in_group else None,
        }

    reason_map = dict(reasons or {})
    return {
        "present": len(present),
        "honoured": len(honoured),
        "refused": len(refused),
        "coverage": (len(honoured) / len(present)) if present else None,
        "honoured_ids": honoured,
        "refused_ids": refused,
        "refused_details": [
            {
                "parameter": pid,
                "reason": reason_map.get(pid, "no field mapping declared by this renderer"),
            }
            for pid in refused
        ],
        "groups": groups,
    }


def coverage_line(
    renderer: str,
    supported: frozenset[str] | set[str],
    genome_raw: Mapping[str, Any],
) -> str:
    """One line of coverage numbers, safe to log with a render."""
    report = parameter_coverage(supported, genome_raw)
    total = len(CANONICAL_PARAMETER_IDS)
    declared = len(set(supported) & set(CANONICAL_PARAMETER_IDS))
    if report["present"] == 0:
        return f"{renderer}: parameters 0 present; declared {declared}/{total} canonical"
    parts = []
    for group in PARAMETER_GROUPS:
        numbers = report["groups"][group]
        if numbers["present"] == 0:
            continue
        parts.append(f"{group} {numbers['honoured']}/{numbers['present']}")
    return (
        f"{renderer}: parameters {report['honoured']}/{report['present']} present honoured "
        f"(declared {declared}/{total} canonical; " + ", ".join(parts) + ")"
    )


def refusal_line(
    renderer: str,
    supported: frozenset[str] | set[str],
    genome_raw: Mapping[str, Any],
    reasons: Mapping[str, str] | None = None,
) -> str:
    """Every refused parameter by name, with the renderer's own reason."""
    report = parameter_coverage(supported, genome_raw, reasons)
    head = (
        f"{renderer}: parameters {report['honoured']}/{report['present']} honoured, "
        f"refused {report['refused']}"
    )
    if not report["refused_details"]:
        return f"{head}: none"
    parts = ", ".join(
        f"{item['parameter']} [{item['reason']}]" for item in report["refused_details"]
    )
    return f"{head}: {parts}"


def support_numbers(adapters: Mapping[str, Any]) -> dict[str, Any]:
    """Declared coverage per adapter against the full canonical set."""
    total = len(CANONICAL_PARAMETER_IDS)
    out: dict[str, Any] = {"canonical_total": total}
    for name, adapter in sorted(adapters.items()):
        supported = set(getattr(adapter, "supported_parameters", frozenset())) & set(
            CANONICAL_PARAMETER_IDS
        )
        groups = {
            group: {
                "supported": len(supported & set(parameters_in_group(group))),
                "total": len(parameters_in_group(group)),
            }
            for group in PARAMETER_GROUPS
        }
        out[name] = {"supported": len(supported), "total": total, "groups": groups}
    return out
