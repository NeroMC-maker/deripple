"""Reading and writing images while keeping alpha, ICC profile and EXIF."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

SUPPORTED = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class Loaded:
    rgb: np.ndarray  # float32 HxWx3 (or HxW for grayscale) in [0, 1]
    alpha: Image.Image | None = None
    info: dict = field(default_factory=dict)
    grayscale: bool = False


def load(path: str | Path) -> Loaded:
    im = Image.open(path)
    info = {}
    for key in ("icc_profile", "exif"):
        if im.info.get(key):
            info[key] = im.info[key]
    alpha = None
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        alpha = im.convert("RGBA").getchannel("A")
    grayscale = im.mode in ("L", "LA", "I;16", "I")
    if grayscale:
        arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    else:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return Loaded(rgb=arr, alpha=alpha, info=info, grayscale=grayscale)


def save(path: str | Path, image: np.ndarray, src: Loaded, quality: int = 95) -> None:
    path = Path(path)
    u8 = np.clip(image * 255.0 + 0.5, 0, 255).astype(np.uint8)
    im = Image.fromarray(u8, "L" if u8.ndim == 2 else "RGB")
    ext = path.suffix.lower()
    if src.alpha is not None and ext in (".png", ".webp", ".tif", ".tiff"):
        im = im.convert("RGBA" if u8.ndim == 3 else "LA")
        im.putalpha(src.alpha)
    kwargs = dict(src.info)
    if ext in (".jpg", ".jpeg"):
        kwargs.update(quality=quality, subsampling=0)
    elif ext == ".webp":
        kwargs.update(quality=quality)
    elif ext == ".bmp":
        kwargs = {}
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, **kwargs)
