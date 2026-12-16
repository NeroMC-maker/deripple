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


def _guided_self(channel: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Guided filter (He et al., 2010) with the channel as its own guide."""
    k = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(channel, -1, k)
    var_i = cv2.boxFilter(channel * channel, -1, k) - mean_i * mean_i
    a = var_i / (var_i + eps)
    b = mean_i - a * mean_i
    return cv2.boxFilter(a, -1, k) * channel + cv2.boxFilter(b, -1, k)


def flatten_texture(image: np.ndarray, amount: float, radius: int | None = None) -> np.ndarray:
    """Flatten the soft blotches and swirls that AI leaves on flat colours.

    Re-generated or upscaled illustrations often get a faint, irregular
    mottling where the artist drew a flat colour or a clean gradient. It does
    not repeat, so the periodic filter cannot see it. An edge-preserving
    guided filter removes variations weaker than ``amount`` (in 1/100 of the
    full range) while lines, strong shading edges and straight gradients stay.

    Best for illustration and anime. On photos it also removes real fine
    texture (skin pores, fabric, grass), so it is off by default.
    """
    if amount <= 0:
        return image
    h, w = image.shape[:2]
    r = radius or max(4, int(round(min(h, w) / 60)))
    eps = (amount / 100.0) ** 2
    img = image.astype(np.float32)
    if img.ndim == 2:
        return np.clip(_guided_self(img, r, eps), 0.0, 1.0)
    out = np.stack([_guided_self(img[..., c], r, eps) for c in range(img.shape[2])], axis=-1)
    return np.clip(out, 0.0, 1.0)


def texture_level(image: np.ndarray) -> float:
    """Typical amplitude of fine detail, measured on the picture itself.

    Robust (median based), so the few real edges and strokes barely count and
    the texture that covers the whole picture dominates. A clean flat
    illustration gives almost 0, a mottled one gives a few levels of 255.
    """
    img = image.astype(np.float32)
    luma = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)[..., 0]
    detail = luma - cv2.GaussianBlur(luma, (0, 0), 4.0)
    return float(np.median(np.abs(detail))) / 0.6745


def demottle(
    image: np.ndarray, amount: float, iterations: int = 3, space: float | None = None
) -> np.ndarray:
    """Remove the blotchy, web-like texture of repeated AI edits (see docs/DISENO.md).

    A bilateral filter, repeated, whose colour tolerance is ``amount`` times
    the texture level measured on this picture. Blotches are weak compared
    with that tolerance and get averaged away over a wide area; outlines,
    strokes and shading edges are much stronger and stay sharp. A clean
    picture measures a level near zero and is left almost untouched.

    ``amount`` ~ 3 (light) to 7 (strong). Strong values can turn very soft
    gradients (glows, mist) into visible steps.
    """
    if amount <= 0:
        return image
    level = texture_level(image)
    if level < 0.5 / 255.0:
        return image
    h, w = image.shape[:2]
    sigma_space = space or 12.0 * max(1.0, min(h, w) / 1000.0)
    out = image.astype(np.float32)
    for _ in range(max(1, iterations)):
        out = cv2.bilateralFilter(out, -1, float(amount * level), float(sigma_space))
    return np.clip(out, 0.0, 1.0)


def _luma(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)[..., 0]


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), sigma)


def _ridge_mask(luma: np.ndarray, k: float, protect: np.ndarray) -> np.ndarray:
    """Thin ridges and blobs (Hessian) clearly above the picture's typical level."""
    smooth = _blur(luma, 1.0)
    grad = np.hypot(cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1))
    edges = grad > 8.0 * max(float(np.median(grad)), 1e-6)
    edges = cv2.dilate(edges.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    mask = np.zeros(luma.shape, bool)
    for s in (0.8, 1.4):
        ys = _blur(luma, s)
        dxx = cv2.Sobel(ys, cv2.CV_32F, 2, 0, ksize=3)
        dyy = cv2.Sobel(ys, cv2.CV_32F, 0, 2, ksize=3)
        dxy = cv2.Sobel(ys, cv2.CV_32F, 1, 1, ksize=3)
        tr = dxx + dyy
        disc = np.sqrt((dxx - dyy) ** 2 + 4.0 * dxy * dxy)
        r = np.maximum(np.abs(tr + disc), np.abs(tr - disc)) * 0.5 * s * s
        # typical level measured where the filter may act, not in hair/fabric
        ref = r[~protect] if (~protect).sum() > 1000 else r
        mask |= r > k * float(np.median(ref)) / 0.6745
    return mask & ~edges & ~protect


def _busy_mask(luma: np.ndarray, ratio: float) -> np.ndarray:
    """Areas with real fine detail (hair, fabric, stars).

    The edit texture lives at 2-8 px, real fine detail at 1-2 px: where the
    fine band carries a large share of the energy, the area is left alone.
    """
    fine = _blur(luma, 0.8) - _blur(luma, 2.5)
    mid = _blur(luma, 2.5) - _blur(luma, 8.0)
    e_fine = np.sqrt(_blur(fine * fine, 6.0))
    e_mid = np.sqrt(_blur(mid * mid, 6.0))
    busy = e_mid < ratio * (e_fine + 1e-6)
    return cv2.dilate(busy.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)


def _fill(img: np.ndarray, mask: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    keep = (~mask).astype(np.float32)
    den = _blur(keep, sigma) + 1e-6
    if img.ndim == 3:
        est = _blur(img * keep[..., None], sigma) / den[..., None]
        return np.where(mask[..., None], est, img)
    return np.where(mask, _blur(img * keep, sigma) / den, img)


def deridge(image: np.ndarray, amount: float, iterations: int = 2, busy_ratio: float = 1.6) -> np.ndarray:
    """Remove the thin worm-like ridges that repeated AI edits leave on skin.

    Finds thin ridges and small blobs (Hessian response well above the
    picture's own median), skips strong edges and areas with real fine
    detail (hair, fabric), and refills those pixels from their neighbours.
    amount: 1 (gentle) to 4 (strong); 2 is a good start for photos.
    """
    if amount <= 0:
        return image
    img = image.astype(np.float32)
    if texture_level(img) < 0.5 / 255.0:
        return image
    k = 5.0 / amount
    protect = _busy_mask(_luma(img), busy_ratio)
    out = img
    for _ in range(max(1, iterations)):
        out = _fill(out, _ridge_mask(_luma(out), k, protect))
    return np.clip(out, 0.0, 1.0)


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
