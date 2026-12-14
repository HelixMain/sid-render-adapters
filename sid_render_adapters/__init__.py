"""sid-render-adapters — renderer translation layers for SID characters.

Contract: canonical genome in, model input out (handoff §13). The
identity belongs to no one renderer; adapters are rendering aids only.

Storage is provider-independent (§4): :class:`IdentityStore` holds the one
canonical genome and hands adapters private copies, failing closed if an
adapter mutates identity. Adapters declare which canonical traits they
honour; anything else present is reported, never dropped silently (§8).
"""

from .contract import (
    AdapterError,
    LoraBinding,
    ModelInput,
    RenderAdapter,
    RenderRequest,
    Tier,
)
from .genome import (
    AGE_FLOOR,
    CONTRACT_VERSION,
    CanonicalGenome,
    GenomeError,
    compute_manifest_hash,
    load_genome,
)
from .adapters.lipsync import (
    CAPABILITY_SCHEMA as LIPSYNC_CAPABILITY_SCHEMA,
    FREE_ROUTE_REASON_TEMPLATE,
    LIPSYNC_ADAPTER_VERSION,
    PREMIUM_LIPSYNC_ADAPTERS,
    LipSyncAdapter,
    LipSyncUnavailable,
    RouteAvailability,
    RuntimeProbe,
    capability_declaration,
    free_local_route,
    probe_runtime,
)
from .capabilities import (
    MATRIX_SCHEMA,
    adapter_support,
    render_matrix_json,
    report_line,
    report_lines,
    support_matrix,
)
from .consistency import (
    DECISION_8_REASON,
    ConsistencyReport,
    PixelStage,
    RouteGate,
    evaluate_consistency,
)
from .delivery import (
    CONTRACT_VERSION as DELIVERY_CONTRACT_VERSION,
    FRAME_FORMAT,
    Clip,
    ClipRegistry,
    DeliveryError,
    HttpFrameSource,
    create_delivery_server,
    encode_mp4,
    gradient_frames,
    source_from_env,
)
from .providers import (
    PROVIDER_REGISTRY_SCHEMA,
    AdapterDisabled,
    AdapterEntry,
    AdapterUnavailable,
    CapabilityRefusal,
    DispatchResult,
    ProviderDocument,
    ProviderError,
    ProviderRegistry,
    RegistryDocumentError,
    RoleBinding,
    TenancyError,
    load_registry,
)
from .identity_store import (
    IdentityMutationError,
    IdentityNotFound,
    IdentitySnapshot,
    IdentityStore,
    ResolvedRender,
)
from .parameters import (
    CANONICAL_PARAMETER_IDS,
    PARAMETER_GROUPS,
    PARAMETER_PATHS,
    coverage_line,
    parameter_coverage,
    parameters_in_group,
    present_parameters,
)
from .traits import (
    CANONICAL_TRAITS,
    GENOME_TRAITS,
    REQUEST_TRAITS,
    UnsupportedTrait,
    UnsupportedTraitError,
)

__version__ = "0.1.0a1"

__all__ = [
    "AGE_FLOOR",
    "CANONICAL_PARAMETER_IDS",
    "Clip",
    "ClipRegistry",
    "CompatibilityReport" if False else "DELIVERY_CONTRACT_VERSION",
    "CANONICAL_TRAITS",
    "PARAMETER_GROUPS",
    "PARAMETER_PATHS",
    "CONTRACT_VERSION",
    "GENOME_TRAITS",
    "REQUEST_TRAITS",
    "AdapterError",
    "CanonicalGenome",
    "GenomeError",
    "IdentityMutationError",
    "IdentityNotFound",
    "IdentitySnapshot",
    "ConsistencyReport",
    "DeliveryError",
    "PROVIDER_REGISTRY_SCHEMA",
    "AdapterDisabled",
    "AdapterEntry",
    "AdapterUnavailable",
    "CapabilityRefusal",
    "DispatchResult",
    "ProviderDocument",
    "ProviderError",
    "ProviderRegistry",
    "RegistryDocumentError",
    "RoleBinding",
    "TenancyError",
    "load_registry",
    "FRAME_FORMAT",
    "HttpFrameSource",
    "DECISION_8_REASON",
    "IdentityStore",
    "LoraBinding",
    "MATRIX_SCHEMA",
    "PixelStage",
    "RouteGate",
    "ModelInput",
    "RenderAdapter",
    "RenderRequest",
    "ResolvedRender",
    "Tier",
    "UnsupportedTrait",
    "UnsupportedTraitError",
    "adapter_support",
    "compute_manifest_hash",
    "coverage_line",
    "create_delivery_server",
    "encode_mp4",
    "gradient_frames",
    "source_from_env",
    "evaluate_consistency",
    "parameter_coverage",
    "parameters_in_group",
    "present_parameters",
    "render_matrix_json",
    "report_line",
    "report_lines",
    "support_matrix",
    "load_genome",
    "FREE_ROUTE_REASON_TEMPLATE",
    "LIPSYNC_ADAPTER_VERSION",
    "LIPSYNC_CAPABILITY_SCHEMA",
    "LipSyncAdapter",
    "LipSyncUnavailable",
    "PREMIUM_LIPSYNC_ADAPTERS",
    "RouteAvailability",
    "RuntimeProbe",
    "capability_declaration",
    "free_local_route",
    "probe_runtime",
]
