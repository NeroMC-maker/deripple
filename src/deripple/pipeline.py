"""The full clean-up, in a fixed order."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .filters import denoise, match_color, sharpen
from .periodic import PeriodicParams, remove_periodic


@dataclass
class Settings:
    periodic: PeriodicParams = field(default_factory=PeriodicParams)
    passes: int = 1  # run the periodic filter again to catch what is left
    denoise: float = 0.0
    sharpen: float = 0.0
    reference: np.ndarray | None = None
    color_strength: float = 1.0


PRESETS = {
    "light": dict(threshold=2.5, strength=0.8, passes=1, denoise=0.0, sharpen=0.0),
    "normal": dict(threshold=2.0, strength=1.0, passes=1, denoise=0.0, sharpen=0.0),
    "strong": dict(threshold=1.6, strength=1.3, passes=2, denoise=3.0, sharpen=0.2),
}


def clean(image: np.ndarray, settings: Settings | None = None) -> np.ndarray:
    s = settings or Settings()
    out = image.astype(np.float32)
    for _ in range(max(1, s.passes)):
        out = remove_periodic(out, s.periodic)
    out = denoise(out, s.denoise)
    if s.reference is not None:
        out = match_color(out, s.reference, s.color_strength)
    out = sharpen(out, s.sharpen)
    return out
