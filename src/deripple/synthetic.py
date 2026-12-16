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


def illustration(h: int = 512, w: int = 512, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A cel-shaded picture: flat colours, gradients, outlines and thin hatch strokes.

    Returns (image, line_mask). ``line_mask`` marks the thin strokes and
    outlines, used to check that cleaning keeps them.
    """
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([0.15 + 0.2 * y / h, 0.25 + 0.2 * y / h, 0.45 + 0.1 * x / w], axis=-1)
    lines = np.zeros((h, w), np.uint8)
    for _ in range(5):
        cx, cy = int(rng.integers(w // 6, 5 * w // 6)), int(rng.integers(h // 6, 5 * h // 6))
        ax, ay = int(rng.integers(w // 10, w // 4)), int(rng.integers(h // 10, h // 4))
        base = rng.uniform(0.2, 0.9, 3)
        ang = float(rng.uniform(0, 180))
        fill = np.zeros((h, w), np.uint8)
        cv2.ellipse(fill, (cx, cy), (ax, ay), ang, 0, 360, 255, -1)
        m = fill > 0
        shade = 0.85 + 0.3 * ((x - cx) / (2 * ax) + (y - cy) / (2 * ay))  # soft gradient
        img[m] = (base[None, :] * np.clip(shade[m], 0.6, 1.2)[:, None]).astype(np.float32)
        cv2.ellipse(lines, (cx, cy), (ax, ay), ang, 0, 360, 255, 1)
        cv2.ellipse(img, (cx, cy), (ax, ay), ang, 0, 360, (0.05, 0.05, 0.08), 2, cv2.LINE_AA)
    for _ in range(40):  # hatch strokes, like the red scratches in anime shading
        x0, y0 = int(rng.integers(0, w - 20)), int(rng.integers(0, h - 20))
        x1, y1 = x0 + int(rng.integers(3, 10)), y0 + int(rng.integers(8, 18))
        cv2.line(img, (x0, y0), (x1, y1), (0.75, 0.15, 0.15), 1, cv2.LINE_AA)
        cv2.line(lines, (x0, y0), (x1, y1), 255, 1)
    return np.clip(img, 0, 1).astype(np.float32), lines > 0


def add_mottle(img: np.ndarray, amount: float = 1.0, seed: int = 0) -> np.ndarray:
    """The blotchy, web-like texture reported after repeated AI edits.

    Band-limited noise over several sizes (about 2 to 20 px), mostly in
    brightness with a little colour, the same strength everywhere.
    """
    h, w = img.shape[:2]
    rng = np.random.default_rng(seed)
    tex = np.zeros((h, w), np.float32)
    for sigma, weight in ((1.2, 0.5), (2.5, 1.0), (5.0, 0.8)):
        n = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigma)
        tex += weight * n / n.std()
    web = np.abs(tex) - np.abs(tex).mean()  # sharp-ridged, web-like look
    tex = 0.6 * tex / tex.std() + 0.4 * web / web.std()
    chroma = cv2.GaussianBlur(rng.standard_normal((h, w, 3)).astype(np.float32), (0, 0), 3.0)
    chroma /= chroma.std()
    out = img + amount * (0.02 * tex[..., None] + 0.006 * chroma)
    return np.clip(out, 0, 1).astype(np.float32)


def skin_and_hair(h: int = 384, w: int = 384, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Photo-like test scene: shaded, softly blotchy skin on the left, fine hair strands on the right.

    Returns (image, hair_mask).
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shade = 0.55 + 0.15 * np.sin(xx / w * 2.0) * np.cos(yy / h * 1.5)
    img = np.stack([shade * 1.0, shade * 0.72, shade * 0.58], axis=-1).astype(np.float32)
    blotch = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 4.0)
    blotch /= blotch.std()
    img = img + 0.03 * blotch[..., None] * np.array([1.0, 0.8, 0.7], np.float32)
    hair = np.zeros((h, w), np.float32)
    for _ in range(180):
        x = rng.uniform(w * 0.6, w)
        y = rng.uniform(0, h)
        ang = rng.uniform(1.2, 1.9)
        pts = []
        for _ in range(40):
            pts.append((x, y))
            ang += rng.normal(0, 0.08)
            x += 2.0 * np.cos(ang)
            y += 2.0 * np.sin(ang)
        cv2.polylines(hair, [np.array(pts, np.int32)], False, 1.0, 1, cv2.LINE_AA)
    hair_mask = np.zeros((h, w), bool)
    hair_mask[:, int(w * 0.62):] = True
    img = img * (1.0 - 0.25 * hair[..., None] * hair_mask[..., None])
    return np.clip(img, 0, 1), hair_mask


def add_worms(img: np.ndarray, amount: float = 1.0, seed: int = 1) -> np.ndarray:
    """Thin, faint worm-like ridges like those left by repeated AI edits on skin."""
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    worms = np.zeros((h, w), np.float32)
    for _ in range(int(h * w / 600)):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        ang = rng.uniform(0, 2 * np.pi)
        pts = []
        for _ in range(rng.integers(5, 12)):
            pts.append((x, y))
            ang += rng.normal(0, 0.5)
            x += 2.5 * np.cos(ang)
            y += 2.5 * np.sin(ang)
        cv2.polylines(worms, [np.array(pts, np.int32)], False, float(rng.choice([-1.0, 1.0])), 2, cv2.LINE_AA)
    worms = cv2.GaussianBlur(worms, (0, 0), 1.2)
    worms /= np.abs(worms).max() + 1e-6
    return np.clip(img + amount * 0.03 * worms[..., None], 0, 1)
