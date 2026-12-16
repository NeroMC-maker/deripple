"""Undo colour drift using an earlier version of the same picture.

Edits change things on purpose (a red curtain) and by accident (skin getting
redder). Only the second should be undone, so the drift is learned from the
parts of the scene that did not change, colour by colour.
"""

from __future__ import annotations

import cv2
import numpy as np

_STEP = 4.0
_LOW = np.array([0.0, -100.0, -100.0], np.float32)
_SHAPE = (26, 51, 51)


def _lab(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2LAB)


def align(reference: np.ndarray, image: np.ndarray) -> tuple[np.ndarray, float]:
    """Resize and shift reference onto image. Returns it and the match (0 to 1)."""
    h, w = image.shape[:2]
    interp = cv2.INTER_AREA if reference.shape[1] > w else cv2.INTER_CUBIC
    ref = cv2.resize(reference.astype(np.float32), (w, h), interpolation=interp)
    scale = min(1.0, 700.0 / max(h, w))

    def small(x: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(x.astype(np.float32), cv2.COLOR_RGB2GRAY)
        return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    warp = np.eye(2, 3, dtype=np.float32)
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-6)
    try:
        match, warp = cv2.findTransformECC(small(image), small(ref), warp, cv2.MOTION_AFFINE, stop, None, 5)
    except cv2.error:
        return np.clip(ref, 0.0, 1.0), 0.0
    warp[:, 2] /= scale
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    ref = cv2.warpAffine(ref, warp, (w, h), flags=flags, borderMode=cv2.BORDER_REFLECT)
    return np.clip(ref, 0.0, 1.0), float(match)


def unchanged_mask(image: np.ndarray, aligned: np.ndarray, max_delta: float = 16.0) -> np.ndarray:
    """Pixels whose colour is close enough to be the same object, only drifted."""
    delta = _lab(cv2.GaussianBlur(aligned, (0, 0), 4.0)) - _lab(cv2.GaussianBlur(image, (0, 0), 4.0))
    same = np.sqrt((delta**2).sum(axis=-1)) < max_delta
    return cv2.erode(same.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)


def _smooth3(v: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    r = int(3 * sigma) + 1
    k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma * sigma))
    for axis in range(3):
        v = np.apply_along_axis(lambda m: np.convolve(m, k, "full")[r:-r], axis, v)
    return v


def undo_drift(image: np.ndarray, aligned: np.ndarray, same: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Shift hue and saturation back; lightness is left as it is.

    The average drift of each colour goes into a smooth table over Lab.
    Colours with no unchanged examples get no correction.
    """
    img = image.astype(np.float32)
    soft = _lab(cv2.GaussianBlur(img, (0, 0), 4.0))
    delta = _lab(cv2.GaussianBlur(aligned.astype(np.float32), (0, 0), 4.0)) - soft
    top = np.array(_SHAPE) - 1
    cells = np.clip(np.rint((soft[same] - _LOW) / _STEP).astype(int), 0, top)
    idx = np.ravel_multi_index(cells.T, _SHAPE)
    size = int(np.prod(_SHAPE))
    count = np.bincount(idx, minlength=size).astype(np.float64)
    capped = np.minimum(count, 2000.0)  # a big wall must not outvote a face
    share = capped / np.maximum(count, 1.0)
    support = _smooth3(capped.reshape(_SHAPE)) + 200.0
    table = np.stack(
        [_smooth3((np.bincount(idx, delta[same][:, c], minlength=size) * share).reshape(_SHAPE)) / support for c in (1, 2)],
        axis=-1,
    )

    pos = np.clip((_lab(cv2.GaussianBlur(img, (0, 0), 1.5)) - _LOW) / _STEP, 0, top - 1e-3)
    i = pos.astype(int)
    t = pos - i
    shift = np.zeros((*img.shape[:2], 2), np.float32)
    for corner in np.ndindex(2, 2, 2):
        w = np.ones(img.shape[:2], np.float32)
        for ax in range(3):
            w = w * (t[..., ax] if corner[ax] else 1.0 - t[..., ax])
        shift += (w[..., None] * table[i[..., 0] + corner[0], i[..., 1] + corner[1], i[..., 2] + corner[2]]).astype(np.float32)
    out = _lab(img)
    out[..., 1:] += strength * shift
    return np.clip(cv2.cvtColor(out, cv2.COLOR_LAB2RGB), 0.0, 1.0)


def fix_color(image: np.ndarray, reference: np.ndarray, strength: float = 1.0, mode: str = "auto") -> np.ndarray:
    """mode "scene" learns from unchanged areas, "global" matches whole-picture
    statistics, "auto" uses "scene" when the pictures line up well enough."""
    from .filters import match_color

    if strength <= 0 or image.ndim == 2:
        return image
    if mode != "global":
        aligned, match = align(reference, image)
        same = unchanged_mask(image, aligned)
        if mode == "scene":
            return undo_drift(image, aligned, same, strength) if same.any() else image
        overall = match_color(image, reference, 1.0)
        # If matching the whole picture already makes nearly everything agree,
        # nothing was changed on purpose and the simple way is the best one.
        intact = unchanged_mask(overall, aligned).mean() > 0.85
        if not intact and match > 0.5 and same.mean() > 0.25:
            return undo_drift(image, aligned, same, strength)
    return match_color(image, reference, strength)
