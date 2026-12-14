"""Adapter registry — one module per renderer, identity shared across all."""

from ..contract import RenderAdapter, Tier
from .flux import FLUXAdapter
from .lipsync import (
    ADAPTER_NAME as LIPSYNC_ADAPTER_NAME,
    FENCES as LIPSYNC_FENCES,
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
from .zimage import ZImageAdapter

ADAPTERS: dict[str, RenderAdapter] = {
    "flux": FLUXAdapter(),
    "zimage": ZImageAdapter(),
    # The talking lane's real adapter module is premium: its free/local route
    # is declared unavailable on this host (no weights, no torch, no CUDA, no
    # bundled inference backend) and hosted providers stay registry-only.
    "lipsync": LipSyncAdapter(),
    # Still no local module for these premium lanes: sdxl, wan22 (video),
    # seedance20 (API). Declaring them in a registry document is refused at
    # dispatch by name.
}


def get_adapter(name: str) -> RenderAdapter:
    try:
        return ADAPTERS[name]
    except KeyError:
        raise KeyError(
            f"unknown adapter {name!r}; registered: {sorted(ADAPTERS)}"
        ) from None


__all__ = [
    "ADAPTERS",
    "FLUXAdapter",
    "LIPSYNC_ADAPTER_NAME",
    "LIPSYNC_ADAPTER_VERSION",
    "LIPSYNC_FENCES",
    "LipSyncAdapter",
    "LipSyncUnavailable",
    "PREMIUM_LIPSYNC_ADAPTERS",
    "RenderAdapter",
    "RouteAvailability",
    "RuntimeProbe",
    "Tier",
    "ZImageAdapter",
    "capability_declaration",
    "free_local_route",
    "get_adapter",
    "probe_runtime",
]
