"""Extra clean-up steps: noise, softness and colour drift.

All functions take and return float32 RGB images in [0, 1].
"""

from __future__ import annotations

import cv2
import numpy as np


def denoise(image: np.ndarray, amount: float) -> np.ndarray:
    """Edge-preserving non-local means. ``amount`` ~ 1-10; 0 disables."""
    if amount <= 0:
        return image
    u8 = np.clip(image * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if u8.ndim == 2:
        out = cv2.fastNlMeansDenoising(u8, None, h=float(amount))
    else:
        out = cv2.fastNlMeansDenoisingColored(u8, None, float(amount), float(amount), 7, 21)
    # Only take the change, so 8-bit rounding does not touch untouched areas.
    delta = out.astype(np.float32) / 255.0 - u8.astype(np.float32) / 255.0
    return np.clip(image + delta, 0.0, 1.0)


def sharpen(image: np.ndarray, amount: float, radius: float = 1.0) -> np.ndarray:
    """Unsharp mask to win back some of the detail lost over many edits."""
    if amount <= 0:
        return image
    blurred = cv2.GaussianBlur(image, (0, 0), radius)
    return np.clip(image + amount * (image - blurred), 0.0, 1.0)


def match_color(image: np.ndarray, reference: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Pull the colour statistics back to a reference (Reinhard, in Lab).

    Useful when every edit pushes the picture a little greener or yellower:
    give the first version of the picture as reference.
    """
    if strength <= 0 or image.ndim == 2:
        return image
    src = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_RGB2LAB)
    ref = cv2.cvtColor(reference.astype(np.float32), cv2.COLOR_RGB2LAB)
    out = src.copy()
    for c in range(3):
        s_mean, s_std = src[..., c].mean(), src[..., c].std()
        r_mean, r_std = ref[..., c].mean(), ref[..., c].std()
        out[..., c] = (src[..., c] - s_mean) * (r_std / max(s_std, 1e-6)) + r_mean
    out = src + strength * (out - src)
    return np.clip(cv2.cvtColor(out, cv2.COLOR_LAB2RGB), 0.0, 1.0)
