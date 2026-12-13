"""sid-render-adapters — renderer translation layers for SID characters.

Contract: canonical genome in, model input out (handoff §13). The
identity belongs to no one renderer; adapters are rendering aids only.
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

__version__ = "0.1.0a1"

__all__ = [
    "AGE_FLOOR",
    "CONTRACT_VERSION",
    "AdapterError",
    "CanonicalGenome",
    "GenomeError",
    "LoraBinding",
    "ModelInput",
    "RenderAdapter",
    "RenderRequest",
    "Tier",
    "compute_manifest_hash",
    "load_genome",
]
