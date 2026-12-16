"""Bring real detail back from an early version of the same picture.

Each AI edit keeps nearly all the fine detail it is given, true or false, and
adds some of its own, so false detail piles up. From the last picture alone
nobody can tell which is which. An early version can: wherever the scene did
not change, its detail is used, with the light and colour of the edited one.
"""

from __future__ import annotations

import cv2
import numpy as np

from .color import _lab, align
from .filters import _DARK, _blur, _luma, _ramp


def _disk(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _components(mask: np.ndarray, connectivity: int) -> tuple[np.ndarray, np.ndarray]:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=connectivity)
    sizes = stats[:, cv2.CC_STAT_AREA].copy()
    sizes[0] = 0  # background
    return labels, sizes


def _small_shifts(reference: np.ndarray, image: np.ndarray, sigma: float = 18.0) -> np.ndarray:
    """Local shifts from image to reference, read at clear edges only.

    On flat skin the only thing to follow would be the false texture, and
    chasing it bends the reference into new curls. So shifts are measured
    where both pictures share an edge, and spread smoothly from there.
    """

    def view(x: np.ndarray) -> np.ndarray:
        dark = float(-np.log(_DARK))
        return np.clip((np.log(_blur(_luma(x), 1.5) + _DARK) + dark) / dark, 0.0, 1.0)

    a, b = view(reference), view(image)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    flow = dis.calc((b * 255).astype(np.uint8), (a * 255).astype(np.uint8), None)
    yy, xx = np.mgrid[0 : b.shape[0], 0 : b.shape[1]].astype(np.float32)
    moved = cv2.remap(a, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    edge = np.hypot(cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1)) / 8.0
    agree = np.exp(-((np.abs(moved - b) / 0.03) ** 2)) * (np.hypot(flow[..., 0], flow[..., 1]) < 6.0)
    trust = (_ramp(edge, 0.008, 0.03) * agree).astype(np.float32)
    total = _blur(trust, sigma) + 0.01  # no edges near: no shift
    return np.dstack([_blur(flow[..., k] * trust, sigma) / total for k in (0, 1)])


def follow_shifts(reference: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Warp an already aligned reference to follow small local shifts."""
    flow = _small_shifts(reference, image)
    h, w = image.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = cv2.remap(reference, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return np.clip(out, 0.0, 1.0)


def _added_strokes(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Thin strong strokes in b (log luma) without a match in a: an earring, a chain."""
    fa, fb = _blur(a, 0.7), _blur(b, 0.7)
    lit = np.exp(_blur(b, 2.0)) > 0.06
    added = np.zeros(a.shape, bool)
    for op in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
        old = cv2.morphologyEx(fa, op, _disk(11))
        new = cv2.morphologyEx(fb, op, _disk(11))
        seed = (new > 0.22) & (new > 2.5 * cv2.dilate(old, _disk(9))) & lit
        grow = (new > 0.1) & (new > 1.8 * cv2.dilate(old, _disk(3))) & lit
        labels, sizes = _components(grow | seed, 8)
        hits = np.bincount(labels[seed], minlength=len(sizes)) >= 14
        hits[0] = False
        added |= hits[labels]
    return cv2.dilate(added.astype(np.uint8), _disk(13)) > 0


def same_scene(reference: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Where both pictures show the same thing, allowing for texture and drift."""
    a, b = np.log(_luma(reference) + _DARK), np.log(_luma(image) + _DARK)
    p, q = _blur(a, 1.2) - _blur(a, 12.0), _blur(b, 1.2) - _blur(b, 12.0)
    mp, mq = _blur(p, 5.0), _blur(q, 5.0)
    spread = (_blur(p * p, 5.0) - mp * mp) * (_blur(q * q, 5.0) - mq * mq)
    match = (_blur(p * q, 5.0) - mp * mq) / np.sqrt(np.maximum(spread, 1e-9))
    error = np.sqrt(np.maximum(_blur((p - q) ** 2, 3.0), 0.0))
    # Same shapes, or too flat to have any shape.
    shape = np.maximum(_ramp(match, 0.55, 0.75), 1.0 - _ramp(error, 0.05, 0.08))

    delta = np.abs(_lab(_blur(reference, 3.0)) - _lab(_blur(image, 3.0)))
    light, tint = delta[..., 0], np.hypot(delta[..., 1], delta[..., 2])
    limit = 9.0 + 14.0 * np.clip((match - 0.6) / 0.3, 0.0, 1.0)  # clear match: allow more drift
    colour = (1.0 - _ramp(tint / limit, 1.0, 1.5)) * (1.0 - _ramp(light / limit, 1.0, 1.5))
    same = shape * colour > 0.5

    repainted = cv2.morphologyEx(((tint > 26) | (light > 26)).astype(np.uint8), cv2.MORPH_OPEN, _disk(9))
    changed = _added_strokes(a, b) | (cv2.dilate(repainted, _disk(15)) > 0)
    same &= ~changed
    labels, sizes = _components(~same & ~changed, 4)  # small holes are only noise
    same |= (sizes > 0)[labels] & (sizes < 250)[labels] & (tint < 14) & (light < 14)
    same = cv2.morphologyEx(same.astype(np.uint8), cv2.MORPH_OPEN, _disk(7))
    labels, sizes = _components(same, 4)
    return cv2.erode((sizes >= 600)[labels].astype(np.uint8), _disk(3)) > 0


def restore_detail(
    cleaned: np.ndarray,
    image: np.ndarray,
    reference: np.ndarray,
    keep: list[tuple[int, int, int, int]] | None = None,
) -> tuple[np.ndarray, float]:
    """Use the reference's detail where the scene is the same, ``cleaned`` elsewhere.

    image: the edited picture before cleaning, colour already corrected.
    keep: boxes (x, y, width, height) that must stay as edited.
    Returns the picture and the share of it that was restored (0 when the
    pictures do not line up, and then ``cleaned`` comes back untouched).
    """
    if image.ndim == 2 or reference.ndim == 2:
        return cleaned, 0.0
    aligned, match = align(reference, image)
    if match < 0.5:
        return cleaned, 0.0
    ref = follow_shifts(aligned, image)
    same = same_scene(ref, image)
    for x, y, w, h in keep or []:
        same[max(y, 0) : max(y + h, 0), max(x, 0) : max(x + w, 0)] = False
    if not same.any():
        return cleaned, 0.0
    mask = same.astype(np.float32)
    # Fine detail from the reference; light and colour (over 8 px) from the edit.
    shift = _blur((image - ref) * mask[..., None], 8.0) / (_blur(mask, 8.0)[..., None] + 1e-3)
    real = np.clip(ref + shift, 0.0, 1.0)
    blend = np.clip(_blur(mask, 2.0) * 2.0 - 1.0, 0.0, 1.0)[..., None]
    return blend * real + (1.0 - blend) * cleaned, float(same.mean())
