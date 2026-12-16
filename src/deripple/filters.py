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
# Relative contrast where "texture" ends and "real detail" begins (start, end).
_FLOW_LIMIT = (0.05, 0.10)  # smoothing along edges
_SKIN_LIMIT = (0.022, 0.05)  # open skin
_GRAIN_BANDS = ((0.0, 0.7), (0.7, 1.2), (1.2, 2.0), (2.0, 3.4))


def _band(x: np.ndarray, fine: float, coarse: float) -> np.ndarray:
    return (_blur(x, fine) if fine > 0 else x) - _blur(x, coarse)


def _ramp(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _hairy_mask(luma: np.ndarray) -> np.ndarray:
    """1 on wide dark patches (brows, hair, beard), 0 on skin and thin frames.

    Closing fills dark strips up to 17 px wide, so a glasses frame counts as
    the skin around it, while a brow stays dark.
    """
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    closed = cv2.morphologyEx(_blur(luma, 1.0), cv2.MORPH_CLOSE, disk)
    return _blur(1.0 - _ramp(_blur(closed, 1.5) / (_blur(closed, 28.0) + _DARK), 0.7, 0.9), 1.5)


def _edge_flow(log_luma: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Direction along the dominant nearby edge, how clear it is and how strong."""
    g = _blur(log_luma, 1.0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8.0
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8.0
    a, b, c = _blur(gx * gx, 4.0), _blur(gy * gy, 4.0), _blur(gx * gy, 4.0)
    angle = 0.5 * np.arctan2(2.0 * c, a - b) + np.pi / 2.0
    clear = np.sqrt((a - b) ** 2 + 4.0 * c * c) / (a + b + 1e-7)
    return np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32), clear, np.sqrt(a + b)


def _smooth_along(
    img: np.ndarray, log_luma: np.ndarray, tx: np.ndarray, ty: np.ndarray, sigma: float = 4.0, tolerance: float = 0.3
) -> np.ndarray:
    """Average each pixel with those before and after it along the edge direction.

    The edge keeps its profile; whatever crosses it or changes along it
    (whiskers growing out of a frame, broken highlights) is averaged away.
    """
    h, w = log_luma.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    guide = _blur(log_luma, 0.6)

    def at(a: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return cv2.remap(a, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    num, den = img.copy(), np.ones_like(log_luma)
    for sign in (1.0, -1.0):
        x, y, dx, dy = xx, yy, sign * tx, sign * ty
        for k in range(1, int(2 * sigma) + 1):
            x, y = x + dx, y + dy
            nx, ny = at(tx, x, y), at(ty, x, y)
            flip = np.where(nx * dx + ny * dy < 0, -1.0, 1.0).astype(np.float32)
            dx, dy = nx * flip, ny * flip
            weight = np.exp(-k * k / (2 * sigma**2) - ((at(guide, x, y) - guide) / tolerance) ** 2 / 2)
            weight = weight.astype(np.float32)
            num += (weight[..., None] if img.ndim == 3 else weight) * at(img, x, y)
            den += weight
    return num / (den[..., None] if img.ndim == 3 else den)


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
    """Remove the worm-like lines that repeated AI edits draw in photos.

    On open skin the texture hardly gets stronger with each edit: the same
    fine grain gets organised into curvy lines. Next to strong edges (glasses
    frames, outlines) it does grow, as little whiskers across the edge. So:

    1. Near clear edges, smooth along the edge, which removes the whiskers
       and keeps the edge. Brows and hair are left out of this.
    2. On skin, swap the fine layer for random grain of the same local
       strength and size, which has no lines.

    What counts as skin is decided on what is left after taking edges out, so
    skin is cleaned right up to the frame.

    amount: 1 is the normal setting, higher treats stronger texture as worms.
    grain: 1 matches the strength of the removed texture, 0 leaves skin smooth.
    """
    if amount <= 0:
        return image
    img = image.astype(np.float32)
    luma = _luma(img)
    log_luma = np.log(luma + _DARK)
    hairy = _hairy_mask(luma)

    tx, ty, clear, edge = _edge_flow(log_luma)
    w = _ramp(clear, 0.45, 0.75) * _ramp(edge, 0.02, 0.05) * (1.0 - hairy)
    flowed = _smooth_along(img, log_luma, tx, ty)
    # Whiskers are faint. A big change means real detail (metal, a planet).
    change = np.abs(_blur(log_luma - np.log(_luma(flowed) + _DARK), 1.0))
    w *= 1.0 - _ramp(_blur(change, 1.5), _FLOW_LIMIT[0] * amount, _FLOW_LIMIT[1] * amount)
    img = img + (flowed - img) * (w[..., None] if img.ndim == 3 else w)

    cleaned = _luma(img)
    base = _joint_bilateral(img, np.log(_blur(cleaned, 0.9) + _DARK), 0.08 * amount, 3.0)
    left = np.log(cleaned + _DARK) - np.log(_luma(base) + _DARK)
    contrast = np.sqrt(_blur(left * left, 1.3))
    keep = _ramp(contrast, _SKIN_LIMIT[0] * amount, _SKIN_LIMIT[1] * amount)
    # In brows and hair a fainter contrast is enough to call it real detail,
    # but edits also over-sharpen them, so a little is taken off.
    keep = np.maximum(keep, hairy * _ramp(contrast, 0.02, 0.04))

    out = base
    if grain > 0:
        rng = np.random.default_rng(seed)
        skin = (keep < 0.05).astype(np.float32)
        area = _blur(skin, 10.0) + 1e-3
        relative = luma / (_blur(luma, 6.0) + _DARK)
        noise = np.zeros_like(luma)
        for fine, coarse in _GRAIN_BANDS:
            n = _band(rng.standard_normal(luma.shape).astype(np.float32), fine, coarse)
            texture = np.minimum(np.abs(_band(relative, fine, coarse)), 0.015)  # edges are not texture
            noise += n / n.std() * _blur(texture * skin, 10.0) / area / 0.8
        noise *= np.clip((1.0 - _blur(luma, 1.5)) / 0.15, 0.0, 1.0)  # none on blown-out light
        noise = 1.0 + grain * noise * (1.0 - _ramp(edge, 0.05, 0.12))  # nor on the edges themselves
        out = base * (noise[..., None] if img.ndim == 3 else noise)
    k = keep * (1.0 - 0.25 * hairy)
    k = k[..., None] if img.ndim == 3 else k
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
