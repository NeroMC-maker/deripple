"""Detection and removal of periodic artifacts (grids, ripples, moire).

Images produced or repeatedly edited by latent-diffusion models often carry
regular patterns: grids with a period of 4, 8 or 16 px (left by the VAE
decoder's upsampling or by transformer patch sizes), diamond lattices and
fine ripples that grow stronger with every edit. In the Fourier spectrum these
show up as isolated, sharp peaks that stand far above their neighbourhood,
while real image content forms a smooth spectrum.

The method:

1. Split each channel into a "periodic" and a "smooth" part (Moisan, 2011) so
   that the image borders do not create a false cross in the spectrum.
2. Estimate the local background of the log-amplitude spectrum with a robust
   blur, and mark bins that rise more than ``threshold`` above it.
3. Keep only small, isolated blobs (peaks). Long lines in the spectrum belong
   to real straight edges and are left alone.
4. Lower the amplitude of those bins down to the local background, keeping
   the phase. Nothing is set to zero, which avoids holes and ringing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Peak:
    """One detected periodic component (half-plane only, no mirror twin)."""

    fy: float  # cycles per pixel, vertical
    fx: float  # cycles per pixel, horizontal
    excess: float  # how far above the background, in log-amplitude units

    @property
    def period(self) -> float:
        return float(1.0 / max(np.hypot(self.fx, self.fy), 1e-12))

    @property
    def angle(self) -> float:
        """Direction of the wave vector in degrees (0 = varies horizontally)."""
        return float(np.degrees(np.arctan2(self.fy, self.fx)) % 180.0)


@dataclass
class PeriodicParams:
    threshold: float = 2.0  # log-amplitude units above background (~7x)
    strength: float = 1.0  # 1 = bring peaks down to background, >1 = deeper
    max_period: float = 40.0  # ignore patterns with a longer period (px)
    margin: float = 0.2  # leave peaks this far above background
    max_peak_size: int | None = None  # blobs larger than this are not peaks
    tile_threshold: float = 1.2  # confirmation needed in the tile spectrum
    axis_threshold: float = 1.3  # threshold on the axes, measured along the axis
    axis_sigma: float = 2.0
    min_presence: float = 0.5  # share of a pattern that must be seen in a typical tile  # smoothing along the axis, in bins


@dataclass
class Detection:
    gain: np.ndarray  # multiplicative gain on the shifted spectrum
    excess: np.ndarray  # log-amplitude above background (shifted)
    peaks: list[Peak] = field(default_factory=list)


def periodic_smooth_decomposition(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Moisan's periodic + smooth decomposition. Returns (periodic, smooth)."""
    u = u.astype(np.float64, copy=False)
    m, n = u.shape
    v = np.zeros_like(u)
    v[0, :] += u[-1, :] - u[0, :]
    v[-1, :] += u[0, :] - u[-1, :]
    v[:, 0] += u[:, -1] - u[:, 0]
    v[:, -1] += u[:, 0] - u[:, -1]
    q = np.arange(m).reshape(-1, 1)
    r = np.arange(n).reshape(1, -1)
    denom = 2.0 * np.cos(2.0 * np.pi * q / m) + 2.0 * np.cos(2.0 * np.pi * r / n) - 4.0
    denom[0, 0] = 1.0
    s_hat = np.fft.fft2(v) / denom
    s_hat[0, 0] = 0.0
    s = np.real(np.fft.ifft2(s_hat))
    return u - s, s


def _background(log_amp: np.ndarray, sigma: float) -> np.ndarray:
    """Local level of the spectrum, robust to the peaks we want to find."""
    bg = cv2.GaussianBlur(log_amp, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    for _ in range(2):
        clipped = np.minimum(log_amp, bg + 0.5)
        bg = cv2.GaussianBlur(clipped, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    return bg


def tile_spectrum(channel: np.ndarray, tile: int, max_tiles: int = 400) -> np.ndarray:
    """Median over overlapping windowed tiles of the log-amplitude spectrum.

    A pattern that covers the picture shows up in almost every tile and
    survives the median. A straight edge only lives in a few tiles and
    disappears. The result is fftshifted, ``tile`` x ``tile``.
    """
    m, n = channel.shape
    step = tile // 2
    ys = np.arange(0, m - tile + 1, step)
    xs = np.arange(0, n - tile + 1, step)
    while len(ys) * len(xs) > max_tiles:
        ys, xs = ys[::2] if len(ys) > len(xs) else ys, xs[::2] if len(xs) >= len(ys) else xs
    win = np.outer(np.hanning(tile), np.hanning(tile))
    stack = np.stack(
        [channel[y : y + tile, x : x + tile] for y in ys for x in xs]
    ).astype(np.float64)
    stack = (stack - stack.mean(axis=(1, 2), keepdims=True)) * win
    amp = np.log1p(np.abs(np.fft.fft2(stack)) * 1e3)
    return np.fft.fftshift(np.median(amp, axis=0)).astype(np.float32)


def _tile_excess(channel: np.ndarray) -> tuple[np.ndarray, int] | None:
    m, n = channel.shape
    tile = 128 if min(m, n) >= 384 else 64
    if min(m, n) < tile * 2:
        return None
    spec = tile_spectrum(channel, tile)
    return spec - _background(spec, 3.0), tile


def _line_background(line: np.ndarray, sigma: float) -> np.ndarray:
    def blur(x: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(
            x.reshape(1, -1), (0, 0), sigmaX=sigma, sigmaY=0.1, borderType=cv2.BORDER_REFLECT
        ).ravel()

    bg = blur(line)
    for _ in range(2):
        bg = blur(np.minimum(line, bg + 0.5))
    return bg


def _axis_excess(log_amp: np.ndarray, sigma: float) -> np.ndarray:
    """Excess of the bins on the two spectral axes, measured along the axis.

    Straight horizontal and vertical edges (frames, buildings, text) pour
    energy onto the axes of the spectrum, so against a 2-D neighbourhood the
    whole axis looks like a peak. Measured against the axis itself an edge is
    flat, while a grid still stands out. Bins off the axes get -inf.
    """
    m, n = log_amp.shape
    cy, cx = m // 2, n // 2
    out = np.full_like(log_amp, -np.inf)
    for r in range(cy - 1, cy + 2):
        out[r, :] = log_amp[r, :] - _line_background(log_amp[r, :], sigma)
    for c in range(cx - 1, cx + 2):
        col = log_amp[:, c] - _line_background(log_amp[:, c], sigma)
        out[:, c] = np.where(np.isinf(out[:, c]), col, np.minimum(out[:, c], col))
    return out


def _is_leaky_peak(
    ys: np.ndarray, xs: np.ndarray, vals: np.ndarray, j: int, m: int, n: int, on_axis: bool
) -> bool:
    """Tell a strong peak with leakage tails from a spectral line.

    A pattern whose period does not fit the image size a whole number of
    times leaks into neighbouring bins, and when it is strong those tails
    also pass the threshold, so the blob gets big. Unlike the line left by a
    straight edge, it has one clear maximum, and its tails do not point at
    the centre of the spectrum.
    """
    if vals[j] - np.median(vals) < 1.5:
        return False  # flat: a line
    if on_axis:
        return True  # the axes were already measured along themselves
    coords = np.stack([ys - ys.mean(), xs - xs.mean()])
    _, vecs = np.linalg.eigh(np.cov(coords))
    main = vecs[:, -1]
    radial = np.array([ys[j] - m // 2, xs[j] - n // 2], dtype=np.float64)
    cos = abs(float(main @ radial)) / (np.linalg.norm(radial) + 1e-9)
    return cos < np.cos(np.deg2rad(25.0))


def _radius_shifted(m: int, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fy = np.fft.fftshift(np.fft.fftfreq(m)).reshape(-1, 1)
    fx = np.fft.fftshift(np.fft.fftfreq(n)).reshape(1, -1)
    return np.hypot(fy, fx), fy, fx


def detect(
    spectrum: np.ndarray, params: PeriodicParams, channel: np.ndarray | None = None
) -> Detection:
    """Find periodic peaks in an (unshifted) FFT and build an attenuation gain.

    ``channel`` is the image the spectrum comes from. When given, peaks on the
    spectral axes are judged with the tile spectrum (see below).
    """
    m, n = spectrum.shape
    log_amp = np.log1p(np.abs(np.fft.fftshift(spectrum))).astype(np.float32)
    sigma = max(3.0, min(m, n) / 256.0)
    excess = log_amp - _background(log_amp, sigma)

    radius, fy, fx = _radius_shifted(m, n)
    usable = radius >= 1.0 / params.max_period
    candidates = (excess > params.threshold) & usable

    # On the axes: judged along the axis, and confirmed by the tile spectrum
    # (a pattern lives in every tile, an edge only in a few).
    axis_ex = _axis_excess(log_amp, params.axis_sigma)
    axis = np.isfinite(axis_ex)
    on_axis = (axis_ex > params.axis_threshold) & usable
    tiles = _tile_excess(channel) if channel is not None else None
    if tiles is not None:
        t_ex, t = tiles
        peak_bins = (t_ex > params.tile_threshold) & (
            t_ex >= cv2.dilate(t_ex, np.ones((3, 3), np.uint8))
        )
        ty = np.clip(np.rint(fy * t).astype(int) + t // 2, 0, t - 1)
        tx = np.clip(np.rint(fx * t).astype(int) + t // 2, 0, t - 1)
        on_axis &= peak_bins[ty, tx] & (radius * t >= 3.0)
    candidates = np.where(axis, on_axis, candidates)
    excess = np.where(axis, axis_ex, excess)

    max_size = params.max_peak_size or int(round(2.5 * sigma + 3))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidates.astype(np.uint8), connectivity=8
    )
    keep = np.zeros(count, dtype=bool)
    peaks: list[Peak] = []
    for i in range(1, count):
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        x0, y0 = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        ys, xs = np.nonzero(labels[y0 : y0 + h, x0 : x0 + w] == i)
        ys, xs = ys + y0, xs + x0
        vals = excess[ys, xs]
        j = int(np.argmax(vals))
        pfy, pfx = float(fy[ys[j], 0]), float(fx[0, xs[j]])
        if max(w, h) > max_size and not _is_leaky_peak(ys, xs, vals, j, m, n, axis[ys[j], xs[j]]):
            continue  # a line or a wide region: real structure, not a peak
        keep[i] = True
        if pfx > 0 or (pfx == 0 and pfy > 0):
            peaks.append(Peak(fy=pfy, fx=pfx, excess=float(excess[ys[j], xs[j]])))

    mask = keep[labels]
    if mask.any():
        # Reach the shoulders too: a pattern that is not perfectly regular
        # (or got clipped) spreads over the neighbouring bins.
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    atten = np.where(mask, np.maximum(excess - params.margin, 0.0), 0.0)
    gain = np.exp(-params.strength * atten)
    peaks.sort(key=lambda p: p.excess, reverse=True)
    return Detection(gain=gain, excess=excess, peaks=peaks)


def _presence(pattern: np.ndarray, channel: np.ndarray, tile: int = 64) -> float:
    """How much of ``pattern`` is really there in a typical tile of the picture.

    About 1 for a grid that covers the picture. About 0 when the peak came
    from one edge (a curtain rail): the "pattern" then does not exist in most
    tiles, and subtracting it would draw stripes instead of removing them.
    """
    m, n = channel.shape
    tile = min(tile, m, n)
    win = np.outer(np.hanning(tile + 2)[1:-1], np.hanning(tile + 2)[1:-1])
    step = max(tile // 2, int(np.sqrt(m * n / 400)))
    shares = []
    for y in range(0, m - tile + 1, step):
        for x in range(0, n - tile + 1, step):
            p, c = pattern[y : y + tile, x : x + tile], channel[y : y + tile, x : x + tile]
            energy = float((win * p * p).sum())
            if energy > 0:
                c = c - (win * c).sum() / win.sum()
                shares.append(float((win * p * c).sum()) / energy)
    return float(np.median(shares)) if shares else 1.0


def _drop_absent_patterns(
    spectrum: np.ndarray, det: Detection, channel: np.ndarray, min_presence: float, limit: int = 40
) -> Detection:
    """Undo the attenuation of peaks whose pattern is not seen across the picture."""
    m, n = spectrum.shape
    gain = np.fft.ifftshift(det.gain)
    removed = spectrum * (1.0 - gain)
    count, labels = cv2.connectedComponents((det.gain < 1.0).astype(np.uint8), connectivity=8)
    if count <= 1:
        return det
    labels = np.fft.ifftshift(labels)
    ys, xs = np.nonzero(labels)
    ids = labels[ys, xs]
    strength = np.bincount(ids, np.abs(removed[ys, xs]) ** 2, minlength=count)
    seen = np.zeros(count, dtype=bool)
    for i in np.argsort(strength)[::-1][:limit]:
        if i == 0 or seen[i] or strength[i] == 0:
            continue
        at = ids == i
        y, x = ys[at], xs[at]
        my, mx = -y % m, -x % n  # the mirrored half of the same real pattern
        seen[np.unique(labels[my, mx])] = True
        seen[i] = True
        part = np.zeros_like(spectrum)
        part[y, x] = removed[y, x]
        part[my, mx] = removed[my, mx]
        if _presence(np.real(np.fft.ifft2(part)), channel) < min_presence:
            gain[y, x] = 1.0
            gain[my, mx] = 1.0
    shifted = np.fft.fftshift(gain)
    peaks = [
        p
        for p in det.peaks
        if shifted[int(round(p.fy * m)) + m // 2, int(round(p.fx * n)) + n // 2] < 1.0
    ]
    return Detection(gain=shifted, excess=det.excess, peaks=peaks)


def remove_periodic_channel(
    channel: np.ndarray, params: PeriodicParams
) -> tuple[np.ndarray, Detection]:
    periodic, smooth = periodic_smooth_decomposition(channel)
    spectrum = np.fft.fft2(periodic)
    det = detect(spectrum, params, periodic)
    det = _drop_absent_patterns(spectrum, det, periodic, params.min_presence)
    cleaned = np.real(np.fft.ifft2(spectrum * np.fft.ifftshift(det.gain)))
    return cleaned + smooth, det


def remove_periodic(image: np.ndarray, params: PeriodicParams | None = None) -> np.ndarray:
    """Remove periodic artifacts from a float image in [0, 1], HxW or HxWxC."""
    params = params or PeriodicParams()
    if image.ndim == 2:
        out, _ = remove_periodic_channel(image, params)
        return np.clip(out, 0.0, 1.0).astype(np.float32)
    channels = [remove_periodic_channel(image[..., c], params)[0] for c in range(image.shape[2])]
    return np.clip(np.stack(channels, axis=-1), 0.0, 1.0).astype(np.float32)


def luminance(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return image[..., 0] * 0.299 + image[..., 1] * 0.587 + image[..., 2] * 0.114


def analyze(image: np.ndarray, params: PeriodicParams | None = None) -> Detection:
    """Run the detector on the luminance only, for reporting."""
    params = params or PeriodicParams()
    _, det = remove_periodic_channel(luminance(image), params)
    return det
