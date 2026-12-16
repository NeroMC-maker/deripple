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
