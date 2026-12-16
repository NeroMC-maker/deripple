import numpy as np
import pytest

from deripple import PeriodicParams, Settings, analyze, clean, remove_periodic
from deripple.cli import main
from deripple.imageio import load, save
from deripple.periodic import periodic_smooth_decomposition
from deripple.synthetic import add_artifacts, psnr, scene


@pytest.fixture(scope="module")
def images():
    clean_img = scene(384, 512, seed=1)
    return clean_img, add_artifacts(clean_img)


def test_decomposition_adds_back_up():
    u = np.random.default_rng(0).random((64, 80))
    p, s = periodic_smooth_decomposition(u)
    assert np.allclose(p + s, u)


def test_removes_artifacts(images):
    clean_img, dirty = images
    before = psnr(dirty, clean_img)
    after = psnr(remove_periodic(dirty), clean_img)
    assert after > before + 6.0, (before, after)


def test_strong_oblique_ripple_is_removed():
    # Strong patterns leak into many bins; they must not be mistaken for lines.
    clean_img = scene(640, 640, seed=7)
    dirty = add_artifacts(clean_img, amount=3.0)
    assert psnr(remove_periodic(dirty), clean_img) > psnr(dirty, clean_img) + 8.0


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("shape", [(201, 333), (384, 512), (513, 257)])
def test_clean_images_untouched_across_sizes(seed, shape):
    img = scene(*shape, seed=seed)
    assert psnr(remove_periodic(img), img) > 45.0


def test_leaves_clean_images_alone(images):
    clean_img, _ = images
    assert psnr(remove_periodic(clean_img), clean_img) > 45.0


def test_finds_the_8px_grid(images):
    _, dirty = images
    periods = [p.period for p in analyze(dirty).peaks]
    assert any(abs(p - 8.0) < 0.3 for p in periods), periods
    assert any(abs(p - 6.3) < 0.3 for p in periods), periods


def test_nothing_found_on_clean(images):
    clean_img, _ = images
    assert len(analyze(clean_img).peaks) == 0


def test_color_reference_fixes_tint(images):
    clean_img, _ = images
    tinted = add_artifacts(clean_img, tint=True)
    out = clean(tinted, Settings(reference=clean_img))
    assert psnr(out, clean_img) > psnr(tinted, clean_img) + 6.0


def test_flatten_removes_blotches_keeps_lines_and_gradients():
    import cv2

    from deripple.filters import flatten_texture

    rng = np.random.default_rng(0)
    h, w = 240, 320
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    flat = 0.3 + 0.3 * x / w  # clean gradient, like cel shading
    flat[:, 160:] += 0.3  # a hard shading edge
    flat[100:104, :] = 0.05  # a thin dark outline
    blotch = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 6)
    blotch *= 0.025 / blotch.std()
    dirty = (flat + blotch)[..., None].repeat(3, axis=-1)
    out = flatten_texture(dirty, 4.0, radius=12)[..., 0]
    region = (slice(20, 90), slice(20, 140))
    assert np.std(out[region] - flat[region]) < 0.6 * np.std(blotch[region])
    edge_before = flat[50, 170] - flat[50, 150]
    assert out[50, 175] - out[50, 145] > 0.9 * edge_before
    assert out[101, 60] < 0.15  # outline survives
    assert flatten_texture(dirty, 0) is dirty


def test_demottle_cleans_texture_and_keeps_strokes():
    import cv2

    from deripple.filters import demottle
    from deripple.synthetic import add_mottle, illustration

    clean_img, lines = illustration(384, 384, seed=2)
    dirty = add_mottle(clean_img, 1.5, seed=5)
    out = demottle(dirty, 5.0)
    assert psnr(out, clean_img) > psnr(dirty, clean_img) + 6.0
    near = cv2.dilate(lines.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    err = lambda img: float(np.mean((img - clean_img)[near] ** 2))  # noqa: E731
    assert err(out) < err(dirty)  # strokes come out cleaner, not erased


def test_demottle_leaves_clean_illustration_alone():
    from deripple.filters import demottle
    from deripple.synthetic import illustration

    clean_img, _ = illustration(256, 256, seed=4)
    assert psnr(demottle(clean_img, 5.0), clean_img) > 45.0


def test_grayscale_and_odd_sizes():
    img = scene(201, 333, seed=3).mean(axis=-1)
    dirty = add_artifacts(img[..., None])[..., 0]
    out = remove_periodic(dirty, PeriodicParams())
    assert out.shape == img.shape
    assert psnr(out, img) > psnr(dirty, img)


def test_cli_roundtrip(tmp_path, images):
    _, dirty = images
    src = tmp_path / "foto.png"

    class Fake:
        alpha = None
        info = {}

    save(src, dirty, Fake())
    assert main(["clean", str(src)]) == 0
    out = tmp_path / "foto_deripple.png"
    assert out.exists()
    assert load(out).rgb.shape == dirty.shape
    assert main(["analyze", str(src), "--spectrum", str(tmp_path / "s.png")]) == 0
    assert (tmp_path / "s.png").exists()


def _band(img, a=0.7, b=2.8):
    import cv2

    g = img.mean(axis=-1).astype(np.float32)
    return cv2.GaussianBlur(g, (0, 0), a) - cv2.GaussianBlur(g, (0, 0), b)


def test_deworm_replaces_worms_and_keeps_hair():
    from deripple.filters import deworm
    from deripple.synthetic import add_worms, skin_and_hair

    clean_img, hair = skin_and_hair(seed=3)
    dirty = add_worms(clean_img, 1.0, seed=4)
    worms = _band(dirty) - _band(clean_img)
    out = deworm(dirty, 1.0)
    skin = np.zeros_like(hair)
    skin[10:-10, 10 : int(hair.shape[1] * 0.5)] = True

    def worms_left(img):  # share of the worm pattern still present (1 = all of it)
        d = (_band(img) - _band(clean_img))[skin]
        return float((d * worms[skin]).sum() / (worms[skin] ** 2).sum())

    assert worms_left(out) < 0.5  # measured 0.37
    # the grain put back keeps skin from looking like plastic
    assert _band(out)[skin].std() > 1.1 * _band(deworm(dirty, 1.0, grain=0.0))[skin].std()
    # hair strands stay (away from the faint strand ends)
    strands = hair & (np.abs(_band(clean_img)) > 0.02)
    assert np.corrcoef(_band(out)[strands], _band(dirty)[strands])[0, 1] > 0.9  # measured 0.93


def test_deworm_is_repeatable_and_handles_gray_and_flat():
    from deripple.filters import deworm
    from deripple.synthetic import add_worms, skin_and_hair

    img = add_worms(skin_and_hair(160, 161, seed=2)[0], 1.0)
    assert np.array_equal(deworm(img, 1.0), deworm(img, 1.0))
    assert deworm(img[..., 0], 1.0).shape == img.shape[:2]
    assert np.array_equal(deworm(img, 0.0), img)
    flat = np.full((64, 64, 3), 0.5, np.float32)
    assert np.allclose(deworm(flat, 1.0), flat, atol=1e-4)


def test_scene_color_fixes_drift_but_keeps_intended_changes(images):
    clean_img, _ = images
    first = clean_img.copy()
    first[:, :60] = (0.55, 0.5, 0.4)  # beige curtain
    edited = np.clip(clean_img * np.array([1.06, 0.97, 0.97], np.float32), 0, 1)
    edited[:, :60] = (0.7, 0.05, 0.08)  # the user asked for a red one
    out = clean(edited, Settings(periodic=PeriodicParams(strength=0.0), reference=first, color_mode="scene"))
    rest = (slice(None), slice(80, None))

    def tint(img):  # red against green, the drift we added
        return float((img[rest][..., 0] - img[rest][..., 1]).mean())

    assert abs(tint(out) - tint(first)) < 0.4 * abs(tint(edited) - tint(first))
    assert np.abs(out[:, 5:50] - edited[:, 5:50]).mean() < 0.02


def test_slanted_rail_does_not_draw_stripes():
    # A bright, almost horizontal rail looks like a 16 px grid in the spectrum.
    rng = np.random.default_rng(0)
    h, w = 600, 420
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = 0.5 + 0.1 * yy / h
    for k in range(3):
        d = yy - (150 + 16 * k + 0.03 * xx)
        img += 0.4 * np.exp(-(d**2) / 4)
    img = np.clip(img + rng.normal(0, 0.003, (h, w)), 0, 1).astype(np.float32)
    out = remove_periodic(img, PeriodicParams())
    assert np.abs(out[300:] - img[300:]).mean() < 0.001


def _frame_scene():
    """Skin with a thin dark frame, plus a wide hairy brow. Returns image and both masks."""
    import cv2

    rng = np.random.default_rng(1)
    h, w = 260, 320
    luma = np.full((h, w), 0.5, np.float32)
    cv2.ellipse(luma, (160, 170), (110, 60), 0, 0, 360, 0.04, 9, cv2.LINE_AA)
    brow = np.zeros((h, w), np.uint8)
    cv2.ellipse(brow, (160, 50), (110, 24), 0, 0, 360, 1, -1)
    luma = np.where(brow > 0, 0.16, luma).astype(np.float32)
    for x in range(60, 262, 5):
        if brow[50, x]:
            cv2.line(luma, (x, 62), (x + 10 + int(rng.integers(6)), 38), 0.24, 1, cv2.LINE_AA)
    luma = cv2.GaussianBlur(luma, (0, 0), 0.8)
    return np.stack([luma, luma * 0.7, luma * 0.55], axis=-1), brow > 0


def test_deworm_cleans_whiskers_next_to_a_frame_and_keeps_the_brow():
    import cv2

    from deripple.filters import deworm

    clean_img, brow = _frame_scene()
    whiskers = np.zeros(clean_img.shape[:2], np.float32)
    for t in np.arange(0.2, np.pi - 0.2, 0.09):  # grow out of the lower frame, across it
        c, s = np.cos(t), np.sin(t)
        a, b = (160 + 116 * c, 170 + 66 * s), (160 + 127 * c, 170 + 77 * s)
        cv2.line(whiskers, tuple(int(v) for v in a), tuple(int(v) for v in b), 1.0, 1, cv2.LINE_AA)
    whiskers = cv2.GaussianBlur(whiskers, (0, 0), 0.8)
    dirty = clean_img * (1 + 0.12 * whiskers[..., None])
    out = deworm(dirty, 1.0, grain=0.0)

    def left(img):
        d = (_band(img) - _band(clean_img)) * (whiskers > 0.1)
        ref = (_band(dirty) - _band(clean_img)) * (whiskers > 0.1)
        return float((d * ref).sum() / (ref**2).sum())

    assert left(out) < 0.4
    inside = cv2.erode(brow.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    assert np.corrcoef(_band(out)[inside], _band(clean_img)[inside])[0, 1] > 0.95
    assert _band(out)[inside].std() > 0.65 * _band(clean_img)[inside].std()
    # the frame itself stays put and dark
    ring = clean_img[..., 0] < 0.08
    assert np.abs(out[ring] - clean_img[ring]).mean() < 0.01


def _edit_chain():
    """A first version, and a later one with worms, a new ring and a repainted wall."""
    import cv2

    from deripple.synthetic import add_worms

    rng = np.random.default_rng(4)
    h, w = 420, 520
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    luma = 0.5 + 0.12 * np.sin(xx / 70) * np.cos(yy / 60)
    for _ in range(60):  # moles and marks: the real detail to bring back
        x, y = int(rng.integers(150, w - 20)), int(rng.integers(20, h - 20))
        cv2.circle(luma, (x, y), int(rng.integers(1, 4)), float(rng.uniform(0.3, 0.42)), -1, cv2.LINE_AA)
    cv2.rectangle(luma, (170, 120), (460, 300), 0.08, 8, cv2.LINE_AA)
    luma = cv2.GaussianBlur(luma, (0, 0), 0.8)
    first = np.stack([luma, luma * 0.72, luma * 0.58], axis=-1)
    edited = add_worms(first, 1.2, seed=6)
    cv2.circle(edited, (320, 210), 22, (0.95, 0.95, 0.97), 3, cv2.LINE_AA)
    edited[:, :110] = (0.75, 0.05, 0.1)
    ring = np.zeros((h, w), np.uint8)
    cv2.circle(ring, (320, 210), 22, 1, 2)
    return first.astype(np.float32), edited.astype(np.float32), ring > 0


def test_restore_brings_back_real_detail_and_keeps_edits():
    first, edited, ring = _edit_chain()
    cfg = dict(periodic=PeriodicParams(strength=0.0), deworm=1.0, reference=first, color_mode="scene")
    plain, restored = clean(edited, Settings(**cfg)), clean(edited, Settings(**cfg, restore=True))
    skin = np.zeros(ring.shape, bool)
    skin[20:-20, 150:-20] = True
    skin[170:250, 280:360] = False  # around the ring

    def error(img):
        return np.abs(_band(img) - _band(first))[skin].mean()

    assert error(restored) < 0.5 * error(plain)  # measured 0.43
    assert np.abs(restored[ring] - edited[ring]).mean() < 0.05
    assert np.abs(restored[10:-10, 10:90] - edited[10:-10, 10:90]).mean() < 0.03


def test_restore_respects_keep_and_gives_up_on_other_pictures():
    from deripple.restore import restore_detail

    first, edited, _ = _edit_chain()
    out, share = restore_detail(edited, edited, first, keep=[(400, 20, 80, 80)])
    assert share > 0.3
    assert np.array_equal(out[30:90, 410:470], edited[30:90, 410:470])
    other = np.random.default_rng(0).random(first.shape).astype(np.float32)
    out, share = restore_detail(edited, edited, other)
    assert share == 0.0 and np.array_equal(out, edited)
