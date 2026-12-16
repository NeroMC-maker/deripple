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


def test_deridge_removes_worms_and_keeps_hair():
    from deripple.filters import deridge
    from deripple.synthetic import add_worms, skin_and_hair

    clean_img, hair = skin_and_hair(seed=3)
    dirty = add_worms(clean_img, 1.0, seed=4)
    out = deridge(dirty, 3.0)
    skin = ~hair
    skin[:, int(skin.shape[1] * 0.55):] = False
    worms_before = np.abs(_band(dirty) - _band(clean_img))[skin].mean()
    worms_after = np.abs(_band(out) - _band(clean_img))[skin].mean()
    # modest on purpose: measured about 0.75-0.8; the real photo looks better than the number
    assert worms_after < 0.88 * worms_before
    # hair strands keep their fine detail
    hair_detail = np.abs(_band(clean_img))[hair].mean()
    hair_loss = np.abs(_band(out) - _band(dirty))[hair].mean()
    assert hair_loss < 0.25 * hair_detail


def test_deridge_leaves_clean_photo_alone():
    from deripple.filters import deridge
    from deripple.synthetic import skin_and_hair

    clean_img, _ = skin_and_hair(seed=5)
    assert psnr(clean_img, deridge(clean_img, 3.0)) > 45
