"""Adapter registry — one module per renderer, identity shared across all."""

from ..contract import RenderAdapter, Tier
from .flux import FLUXAdapter
from .zimage import ZImageAdapter

ADAPTERS: dict[str, RenderAdapter] = {
    "flux": FLUXAdapter(),
    "zimage": ZImageAdapter(),
    # "sdxl": SDXLAdapter(),            # next milestone, pending decision 8
    # "wan22": Wan22Adapter(),          # video lane, pending decision 8
    # "seedance20": SeedanceAdapter(),  # API lane, pending decision 8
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
