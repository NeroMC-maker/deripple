"""Synthetic test images: a clean scene and the same scene with AI-like artifacts.

Used by the tests and the demo. Real examples are welcome (see CONTRIBUTING.md).
"""

from __future__ import annotations

import cv2
import numpy as np


def scene(h: int = 512, w: int = 512, seed: int = 0) -> np.ndarray:
    """A picture-like image: gradients, shapes, edges and 1/f texture."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack(
        [0.25 + 0.5 * x / w, 0.35 + 0.3 * y / h, 0.6 - 0.3 * (x + y) / (w + h)], axis=-1
    )
    # 1/f texture, like real photos
    noise = rng.standard_normal((h, w)).astype(np.float32)
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(w), np.fft.fftfreq(h)))
    f[0, 0] = 1.0
    tex = np.real(np.fft.ifft2(np.fft.fft2(noise) / f))
    tex = (tex - tex.mean()) / tex.std()
    img += 0.04 * tex[..., None]
    for _ in range(6):
        cx, cy = rng.integers(0, w), rng.integers(0, h)
        r = int(rng.integers(h // 12, h // 5))
        color = tuple(float(c) for c in rng.uniform(0.1, 0.9, 3))
        cv2.circle(img, (int(cx), int(cy)), r, color, -1, lineType=cv2.LINE_AA)
    for _ in range(4):
        p1 = tuple(int(v) for v in rng.integers(0, min(h, w), 2))
        p2 = tuple(int(v) for v in rng.integers(0, min(h, w), 2))
        color = tuple(float(c) for c in rng.uniform(0.0, 1.0, 3))
        cv2.rectangle(img, p1, p2, color, 3, lineType=cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 0.7)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def add_artifacts(img: np.ndarray, amount: float = 1.0, tint: bool = False) -> np.ndarray:
    """Add the patterns reported after repeated AI edits.

    - an 8 px grid with harmonics (VAE decoder upsampling)
    - a diamond lattice (two diagonal waves)
    - a fine oblique ripple with a non-integer period
    """
    h, w = img.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    grid = 0.5 * (np.cos(2 * np.pi * x / 8) + np.cos(2 * np.pi * y / 8))
    grid += 0.25 * (np.cos(2 * np.pi * x / 4) + np.cos(2 * np.pi * y / 4))
    diamond = np.cos(2 * np.pi * (x + y) / 11.0) * np.cos(2 * np.pi * (x - y) / 11.0)
    t = np.deg2rad(30.0)
    ripple = np.cos(2 * np.pi * (x * np.cos(t) + y * np.sin(t)) / 6.3)
    pattern = 0.012 * grid + 0.014 * diamond + 0.010 * ripple
    out = img + amount * pattern[..., None] * np.array([1.0, 0.9, 1.1], dtype=np.float32)
    if tint:
        out = out * np.array([0.95, 1.04, 0.93], dtype=np.float32) + np.array(
            [0.0, 0.02, 0.0], dtype=np.float32
        )
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)
