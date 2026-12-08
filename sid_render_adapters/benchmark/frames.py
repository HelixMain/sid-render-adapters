"""Frames for the consistency benchmark (handoff §14).

A frame is plain RGB888 bytes — no imaging library required, so the
harness skeleton runs offline. Video identity is judged *during motion*:
the harness always takes an ordered frame sequence, never a single still.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Frame:
    """One video frame, RGB888."""

    index: int
    width: int
    height: int
    pixels: bytes

    def __post_init__(self) -> None:
        expected = self.width * self.height * 3
        if len(self.pixels) != expected:
            raise ValueError(
                f"frame {self.index}: expected {expected} bytes, "
                f"got {len(self.pixels)}"
            )


def solid_frame(index: int, width: int = 8, height: int = 8, rgb=(128, 128, 128)) -> Frame:
    """A uniform-color frame (synthetic test data, not a real capture)."""
    r, g, b = (int(c) for c in rgb)
    pixels = bytes((r, g, b)) * (width * height)
    return Frame(index=index, width=width, height=height, pixels=pixels)


def patterned_frame(
    index: int, seed: int, width: int = 16, height: int = 16, drift: int = 0
) -> Frame:
    """A deterministic synthetic frame.

    ``drift`` shifts every pixel value, so a sequence with growing
    ``drift`` simulates gradual change over motion (synthetic test data).
    """
    rng = random.Random(seed)
    base = bytes(rng.randrange(256) for _ in range(width * height * 3))
    if drift:
        base = bytes((v + drift) % 256 for v in base)
    return Frame(index=index, width=width, height=height, pixels=base)
