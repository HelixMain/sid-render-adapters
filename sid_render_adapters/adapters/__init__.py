"""Adapter registry — one module per renderer, identity shared across all."""

from ..contract import RenderAdapter, Tier
from .flux import FLUXAdapter
from .zimage import ZImageAdapter

ADAPTERS: dict[str, RenderAdapter] = {
    "flux": FLUXAdapter(),
    "zimage": ZImageAdapter(),
    # Premium lanes stay registry-only (`enabled: false`, vault refs) until
    # an adapter module lands here: sdxl, wan22 (video), seedance20 (API).
    # Declaring them in a registry document is refused at dispatch by name.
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
    "RenderAdapter",
    "Tier",
    "ZImageAdapter",
    "get_adapter",
]
