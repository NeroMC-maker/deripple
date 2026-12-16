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


_DARK = 4.0 / 255.0  # keeps relative contrast sane in near-black areas
_GRAIN_BANDS = ((0.0, 0.7), (0.7, 1.2), (1.2, 2.0), (2.0, 3.4))


def _band(x: np.ndarray, fine: float, coarse: float) -> np.ndarray:
    return (_blur(x, fine) if fine > 0 else x) - _blur(x, coarse)


def _detail_mask(luma: np.ndarray, amount: float) -> np.ndarray:
    """1 where there is real detail (hair, eyes, edges), 0 on skin-like areas.

    Uses detail relative to local brightness: the worm texture on skin is
    about 1-2.5 %, hair, brows and frames are above 5-10 %.
    """
    d = _band(luma, 0.7, 3.4)
    contrast = np.sqrt(_blur(d * d, 1.6)) / (_blur(luma, 6.0) + _DARK)
    lo, hi = 0.035 * amount, 0.08 * amount
    keep = np.clip((contrast - lo) / (hi - lo), 0.0, 1.0)
    # Brows, beard, lashes: clearly darker than their surroundings, so a
    # fainter contrast is enough to call them real detail.
    darker = np.clip((0.75 - _blur(luma, 3.0) / (_blur(luma, 25.0) + _DARK)) / 0.2, 0.0, 1.0)
    keep = np.maximum(keep, darker * np.clip((contrast - 0.02) / 0.03, 0.0, 1.0))
    return keep * keep * (3.0 - 2.0 * keep)


def _joint_bilateral(img: np.ndarray, guide: np.ndarray, range_sigma: float, sigma: float) -> np.ndarray:
    """Bilateral average of img whose colour test uses a separate, smoother guide."""
    r = int(2 * sigma)
    h, w = guide.shape
    pad = [r] * 4
    p = cv2.copyMakeBorder(img, *pad, cv2.BORDER_REFLECT)
    g = cv2.copyMakeBorder(guide, *pad, cv2.BORDER_REFLECT)
    num = np.zeros_like(img)
    den = np.zeros((h, w), np.float32)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy > r * r:
                continue
            window = (slice(r + dy, r + dy + h), slice(r + dx, r + dx + w))
            weight = np.exp(-(((g[window] - guide) / range_sigma) ** 2) / 2)
            weight *= np.float32(np.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma)))
            num += (weight[..., None] if img.ndim == 3 else weight) * p[window]
            den += weight
    return num / (den[..., None] if img.ndim == 3 else den)


def deworm(image: np.ndarray, amount: float, grain: float = 1.0, seed: int = 0) -> np.ndarray:
    """Remove the worm-like lines that repeated AI edits draw on skin in photos.

    Across an edit chain the texture hardly gets stronger: the same fine
    grain gets organised into curvy lines. So the fine layer of skin-like
    areas is taken out and replaced by random grain of the same local
    strength and size, which has no lines. Real detail is left as is.

    amount: 1 is the normal setting, higher treats stronger texture as worms.
    grain: 1 matches the strength of the removed texture, 0 leaves skin smooth.
    """
    if amount <= 0:
        return image
    img = image.astype(np.float32)
    luma = _luma(img)
    keep = _detail_mask(luma, amount)
    guide = np.log(_blur(luma, 1.2) + _DARK)
    out = _joint_bilateral(img, guide, 0.07 * amount, 3.0)
    if grain > 0:
        rng = np.random.default_rng(seed)
        skin = (keep < 0.05).astype(np.float32)
        area = _blur(skin, 10.0) + 1e-3
        relative = luma / (_blur(luma, 6.0) + _DARK)
        noise = np.zeros_like(luma)
        for fine, coarse in _GRAIN_BANDS:
            n = _band(rng.standard_normal(luma.shape).astype(np.float32), fine, coarse)
            level = _blur(np.abs(_band(relative, fine, coarse)) * skin, 10.0) / area / 0.8
            noise += n / n.std() * level
        noise = 1.0 + grain * noise * np.clip((1.0 - _blur(luma, 1.5)) / 0.15, 0.0, 1.0)  # none on blown-out light
        out = out * (noise[..., None] if img.ndim == 3 else noise)
    k = keep[..., None] if img.ndim == 3 else keep
    return np.clip(k * img + (1.0 - k) * out, 0.0, 1.0)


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
