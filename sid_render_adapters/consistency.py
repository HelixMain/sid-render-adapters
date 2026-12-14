"""Cross-renderer identity consistency gate (§8, with §14 metric hook).

One SID, two renderers. This gate answers: did each route render *the same
identity*, and did each route account for every trait it was given?

Two stages, reported separately and never conflated:

1. **Identity stage (runs today, no weights needed)** — per route:
   the adapter embedded the stored ``genome_hash``; the manifest binding is
   the stored ``manifest_hash``; every canonical trait present in the genome
   or request is either honoured or explicitly refused with a reason
   (coverage 1.0, no silent drops); Tier B LoRA bindings match the manifest.
   Across routes: both embedded the identical hash.

2. **Pixel identity stage (AuraFace/DINOv2)** — licences no longer block
   this (2026-12-14 decision, `docs/licence-posture.md`). The free/local
   route is DINOv2-small ONNX supplied by the caller. Without a real
   embedder + frame sequence the gate reports ``status: blocked`` with
   the exact reason and **no numbers are claimed**; with one supplied,
   ``evaluate_sequence`` runs and the measured numbers are attached.

This is not a promise of pixel-identical output. It is a statement that the
identity each renderer received and reported is the same identity, plus the
measured identity drift when the approved metric stack exists.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from typing import Any, Sequence

from .adapters import ADAPTERS
from .benchmark.frames import Frame
from .benchmark.harness import CostRecord, Thresholds, evaluate_sequence
from .benchmark.metrics import IdentityEmbedder
from .capabilities import report_line
from .contract import RenderAdapter, RenderRequest
from .genome import load_genome
from .identity_store import IdentityStore
from .traits import GENOME_TRAITS, REQUEST_TRAITS

# Historical name kept for import compatibility; the licence gate it
# named was lifted 2026-12-14 (see docs/licence-posture.md).
DECISION_8_REASON = (
    "pixel stage not run: no real embedder + frame sequence supplied "
    "(free route: DINOv2Embedder with a caller-supplied ONNX weights_path; "
    "see docs/licence-posture.md) - no pixel identity numbers are claimed"
)
PIXEL_STAGE_BLOCKED_REASON = DECISION_8_REASON


@dataclass(frozen=True)
class RouteGate:
    """One renderer's pass/fail, with the numbers behind the verdict."""

    adapter: str
    adapter_version: str
    tier: str
    genome_hash: str
    manifest_hash: str | None
    identity_bound: bool
    manifest_bound: bool
    traits_present: int
    traits_honoured: int
    traits_refused: int
    coverage: float
    report_line: str
    passes: bool
    parameters_present: int = 0
    parameters_honoured: int = 0
    parameters_refused: int = 0
    parameter_coverage: float | None = None
    failures: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter": self.adapter,
            "adapter_version": self.adapter_version,
            "tier": self.tier,
            "genome_hash": self.genome_hash,
            "manifest_hash": self.manifest_hash,
            "identity_bound": self.identity_bound,
            "manifest_bound": self.manifest_bound,
            "numbers": {
                "traits_present": self.traits_present,
                "traits_honoured": self.traits_honoured,
                "traits_refused": self.traits_refused,
                "coverage": round(self.coverage, 4),
                "parameters_present": self.parameters_present,
                "parameters_honoured": self.parameters_honoured,
                "parameters_refused": self.parameters_refused,
                "parameter_coverage": (
                    None
                    if self.parameter_coverage is None
                    else round(self.parameter_coverage, 4)
                ),
            },
            "passes": self.passes,
            "failures": list(self.failures),
            "report_line": self.report_line,
        }


@dataclass(frozen=True)
class PixelStage:
    """The §14 metric stage: measured numbers, or the reason they are absent."""

    status: str  # "measured" | "blocked"
    reason: str | None
    embedder: str | None = None
    renderer_numbers: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "embedder": self.embedder,
            "renderers": list(self.renderer_numbers),
        }


@dataclass(frozen=True)
class ConsistencyReport:
    genome_hash: str
    manifest_hash: str | None
    routes: tuple[RouteGate, ...]
    same_identity: bool
    all_pass: bool
    pixel: PixelStage

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome_hash": self.genome_hash,
            "manifest_hash": self.manifest_hash,
            "same_identity": self.same_identity,
            "all_pass": self.all_pass,
            "routes": [route.to_dict() for route in self.routes],
            "pixel_stage": self.pixel.to_dict(),
        }


def _present_traits(genome, request: RenderRequest) -> set[str]:
    present: set[str] = set()
    for trait in GENOME_TRAITS:
        value = genome.raw.get(trait)
        if value is not None and not (isinstance(value, (dict, list, tuple)) and not value):
            present.add(trait)
    for trait, is_on in (
        ("seed", request.seed is not None),
        ("reference_images", bool(request.reference_images)),
        ("camera_angles", bool(request.camera_angles)),
        ("pose_references", bool(request.pose_references)),
        ("depth_map", request.depth_map is not None),
        ("lora", request.lora is not None),
        ("num_frames", request.num_frames != 1),
    ):
        if is_on:
            present.add(trait)
    return present & set(GENOME_TRAITS + REQUEST_TRAITS)


def gate_route(
    adapter: RenderAdapter,
    genome,
    model_input,
    stored_manifest_hash: str | None,
    request: RenderRequest,
) -> RouteGate:
    """Apply the identity gate to one adapter output."""
    failures: list[str] = []

    identity_bound = model_input.genome_hash == genome.genome_hash
    if not identity_bound:
        failures.append(
            f"adapter embedded {model_input.genome_hash[:16]}... but the SID is "
            f"{genome.genome_hash[:16]}..."
        )

    manifest_bound = (
        stored_manifest_hash is not None
        and stored_manifest_hash == genome.manifest_hash
    )
    if not manifest_bound:
        failures.append(
            "genome carries no manifest_hash or it differs from the stored identity"
        )

    present = _present_traits(genome, request)
    honoured = present & set(adapter.supported_traits)
    refused = {trait.name for trait in model_input.unsupported}
    unaccounted = present - honoured - refused
    if unaccounted:
        failures.append(
            "traits present but neither honoured nor reported: "
            + ", ".join(sorted(unaccounted))
        )
    missing_reason = [t.name for t in model_input.unsupported if not t.reason]
    if missing_reason:
        failures.append("refused traits without a reason: " + ", ".join(missing_reason))

    if request.tier.value == "B" and request.lora is not None:
        if request.lora.manifest_hash != stored_manifest_hash:
            failures.append("Tier B LoRA is not bound to the stored manifest_hash")

    accounted = honoured | refused
    coverage = (len(accounted & present) / len(present)) if present else 1.0

    # Parameter-level numbers (§4): every present canonical parameter must be
    # honoured or refused; a gap is a failure, not a rounding detail.
    param_report = model_input.parameter_report or {}
    params_present = int(param_report.get("present", 0))
    params_honoured = int(param_report.get("honoured", 0))
    params_refused = int(param_report.get("refused", 0))
    param_coverage = param_report.get("coverage")
    if params_present and params_honoured + params_refused != params_present:
        failures.append(
            f"parameters present {params_present} but honoured+refused is "
            f"{params_honoured + params_refused}"
        )

    return RouteGate(
        adapter=adapter.name,
        adapter_version=adapter.version,
        tier=request.tier.value,
        genome_hash=model_input.genome_hash,
        manifest_hash=stored_manifest_hash,
        identity_bound=identity_bound,
        manifest_bound=manifest_bound,
        traits_present=len(present),
        traits_honoured=len(honoured),
        traits_refused=len(refused),
        coverage=coverage,
        parameters_present=params_present,
        parameters_honoured=params_honoured,
        parameters_refused=params_refused,
        parameter_coverage=param_coverage,
        report_line=report_line(model_input),
        passes=not failures,
        failures=tuple(failures),
    )


def evaluate_consistency(
    document: dict[str, Any],
    adapters: Sequence[str] = ("flux", "zimage"),
    *,
    request: RenderRequest | None = None,
    frames: dict[str, Sequence[Frame]] | None = None,
    embedder: IdentityEmbedder | None = None,
    reference_embedding: Sequence[float] | None = None,
    thresholds: Thresholds | None = None,
    cost: CostRecord | None = None,
) -> ConsistencyReport:
    """Gate the same SID through several adapters, with per-route numbers."""
    request = request or RenderRequest()
    store = IdentityStore()
    key = store.put_stamped(document) if "manifest_hash" not in document else store.put(document)
    snapshot = store.snapshot(key)

    routes: list[RouteGate] = []
    for name in adapters:
        adapter = ADAPTERS[name]
        resolved = store.resolve(key, adapter, request)
        genome = load_genome(snapshot.document)
        routes.append(
            gate_route(
                adapter,
                genome,
                resolved.model_input,
                snapshot.manifest_hash,
                request,
            )
        )

    same_identity = len({route.genome_hash for route in routes}) == 1

    pixel: PixelStage
    if embedder is None or reference_embedding is None or not frames:
        pixel = PixelStage(status="blocked", reason=DECISION_8_REASON)
    elif not getattr(embedder, "real_metric", False):
        pixel = PixelStage(
            status="blocked",
            reason=(
                f"embedder {embedder.name!r} is a test stub, not AuraFace/DINOv2: "
                "numbers would be misread as identity evidence"
            ),
        )
    else:
        measured: list[dict[str, Any]] = []
        for name in adapters:
            sequence = frames.get(name, ())
            report = evaluate_sequence(
                renderer=name,
                reference_embedding=reference_embedding,
                frames=sequence,
                embedder=embedder,
                thresholds=thresholds,
                cost=cost,
            )
            payload = report.to_dict()
            measured.append(
                {
                    "renderer": name,
                    "mean_similarity": payload["mean_similarity"],
                    "min_similarity": payload["min_similarity"],
                    "hero_frame_index": payload["hero_frame_index"],
                    "max_drift_vs_first": payload["max_drift_vs_first"],
                    "passes_identity": payload["passes_identity"],
                    "passes_hero": payload["passes_hero"],
                }
            )
        pixel = PixelStage(
            status="measured",
            reason=None,
            embedder=embedder.name,
            renderer_numbers=tuple(measured),
        )

    return ConsistencyReport(
        genome_hash=snapshot.genome_hash,
        manifest_hash=snapshot.manifest_hash,
        routes=tuple(routes),
        same_identity=same_identity,
        all_pass=all(r.passes for r in routes) and same_identity,
        pixel=pixel,
    )


def render_text(report: ConsistencyReport) -> str:
    lines = [
        "identity consistency gate (§8) — one SID, several renderers",
        f"  SID genome  : {report.genome_hash}",
        f"  SID manifest: {report.manifest_hash}",
        f"  same identity across routes: {report.same_identity}",
        "",
    ]
    for route in report.routes:
        lines.append(
            f"  {route.adapter:<7} tier {route.tier}  "
            f"{'PASS' if route.passes else 'FAIL'}  "
            f"identity_bound={route.identity_bound} manifest_bound={route.manifest_bound}"
        )
        lines.append(
            f"          traits present {route.traits_present}, honoured "
            f"{route.traits_honoured}, refused {route.traits_refused}, coverage "
            f"{route.coverage:.0%}"
        )
        lines.append(
            f"          parameters present {route.parameters_present}, honoured "
            f"{route.parameters_honoured}, refused {route.parameters_refused}"
        )
        lines.append(f"          {route.report_line}")
        for failure in route.failures:
            lines.append(f"          failure: {failure}")
    lines.append("")
    lines.append(f"  pixel identity stage: {report.pixel.status.upper()}")
    if report.pixel.reason:
        lines.append(f"          reason: {report.pixel.reason}")
    for numbers in report.pixel.renderer_numbers:
        lines.append(
            f"          {numbers['renderer']}: mean {numbers['mean_similarity']}, "
            f"min {numbers['min_similarity']}, "
            f"hero frame {numbers['hero_frame_index']}"
        )
    lines.append("")
    lines.append(f"  VERDICT: {'PASS' if report.all_pass else 'FAIL'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from .proof import EXAMPLE_GENOME

    parser = argparse.ArgumentParser(description="Cross-renderer identity gate")
    parser.add_argument("--genome", help="genome JSON file (default: built-in example)")
    parser.add_argument("--adapters", default="flux,zimage")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    document = dict(EXAMPLE_GENOME)
    if args.genome:
        import pathlib

        document = json.loads(pathlib.Path(args.genome).read_text(encoding="utf-8"))
    names = [n.strip() for n in args.adapters.split(",") if n.strip()]
    report = evaluate_consistency(document, names)
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True) if args.json else render_text(report))
    return 0 if report.all_pass else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
