"""The full clean-up, in a fixed order."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .color import fix_color
from .filters import demottle, denoise, deworm, flatten_texture, sharpen
from .periodic import PeriodicParams, remove_periodic
from .restore import restore_detail


@dataclass
class Settings:
    periodic: PeriodicParams = field(default_factory=PeriodicParams)
    passes: int = 1  # run the periodic filter again to catch what is left
    demottle: float = 0.0  # remove non-repeating blotchy texture (calibrated bilateral)
    deworm: float = 0.0  # replace worm-like skin texture with plain grain (photos)
    grain: float = 1.0  # strength of that grain, 0 leaves skin smooth
    flatten: float = 0.0  # older guided-filter alternative to demottle
    denoise: float = 0.0
    sharpen: float = 0.0
    reference: np.ndarray | None = None
    restore: bool = False  # take real detail from the reference where the scene is the same
    keep: list[tuple[int, int, int, int]] | None = None  # boxes x, y, w, h that restore must not touch
    color_mode: str = "auto"  # auto, scene or global, see color.fix_color
    color_strength: float = 1.0


PRESETS = {
    "light": dict(threshold=2.5, strength=0.8, passes=1, demottle=0.0, deworm=0.0, flatten=0.0, denoise=0.0, sharpen=0.0),
    "normal": dict(threshold=2.0, strength=1.0, passes=1, demottle=0.0, deworm=0.0, flatten=0.0, denoise=0.0, sharpen=0.0),
    "anime": dict(threshold=2.0, strength=1.0, passes=1, demottle=5.0, deworm=0.0, flatten=0.0, denoise=0.0, sharpen=0.0),
    "photo": dict(threshold=2.0, strength=1.0, passes=1, demottle=0.0, deworm=1.0, flatten=0.0, denoise=0.0, sharpen=0.0),
    "strong": dict(threshold=1.6, strength=1.3, passes=2, demottle=0.0, deworm=0.0, flatten=0.0, denoise=3.0, sharpen=0.2),
}


def clean(image: np.ndarray, settings: Settings | None = None) -> np.ndarray:
    s = settings or Settings()
    out = image.astype(np.float32)
    for _ in range(max(1, s.passes)):
        out = remove_periodic(out, s.periodic)
    out = demottle(out, s.demottle)
    out = deworm(out, s.deworm, s.grain)
    out = flatten_texture(out, s.flatten)
    out = denoise(out, s.denoise)
    if s.reference is not None:
        out = fix_color(out, s.reference, s.color_strength, s.color_mode)
        if s.restore:
            raw = fix_color(image.astype(np.float32), s.reference, s.color_strength, s.color_mode)
            out, _ = restore_detail(out, raw, s.reference, s.keep)
    out = sharpen(out, s.sharpen)
    return out
