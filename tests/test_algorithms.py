"""Checks that the algorithms do what they should on small synthetic images."""

import numpy as np

from pencil.color import lab_to_rgb, rgb_to_lab
from pencil.filters import box_filter, gaussian_blur, gaussian_kernel, guided_filter
from pencil.flow import line_integral, sample_bilinear
from pencil.hatching import hatch
from pencil.lines import flow_xdog
from pencil.orientation import orientation_field
from pencil.paper import fractal_noise
from pencil.pipeline import Settings, make_sketch
from pencil.tonemap import histogram_cdf, match_histogram, pencil_target_cdf


def stripes(angle_deg, size=96, period=8.0):
    """Sine stripes. The stripes themselves run along angle_deg."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    a = np.deg2rad(angle_deg)
    # the intensity changes across the stripes, so along the normal direction
    u = -np.sin(a) * x + np.cos(a) * y
    return 0.5 + 0.4 * np.sin(2 * np.pi * u / period)


def test_gaussian_kernel_sums_to_one():
    for sigma in (0.5, 1.0, 3.7):
        k = gaussian_kernel(sigma)
        assert abs(k.sum() - 1.0) < 1e-6
        assert np.allclose(k, k[::-1])  # symmetric


def test_gaussian_blur_keeps_constant_image():
    img = np.full((40, 50), 0.3, dtype=np.float32)
    assert np.allclose(gaussian_blur(img, 2.0), 0.3, atol=1e-6)


def test_box_filter_matches_slow_version():
    rng = np.random.default_rng(0)
    img = rng.random((23, 31)).astype(np.float32)
    r = 3
    fast = box_filter(img, r)
    slow = np.zeros_like(img)
    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            window = img[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
            slow[y, x] = window.mean()
    assert np.allclose(fast, slow, atol=1e-5)


def test_guided_filter_removes_noise_but_keeps_edge():
    rng = np.random.default_rng(1)
    clean = np.zeros((64, 64), dtype=np.float32)
    clean[:, 32:] = 1.0
    noisy = clean + 0.05 * rng.standard_normal(clean.shape).astype(np.float32)
    out = guided_filter(noisy, noisy, r=4, eps=0.01)
    # flat parts get smoother
    assert out[:, 5:25].std() < 0.5 * noisy[:, 5:25].std()
    # the step is still there and still sharp
    assert out[:, 36:].mean() - out[:, :28].mean() > 0.9
    assert out[:, 34].mean() - out[:, 29].mean() > 0.8


def test_orientation_of_stripes():
    for angle in (0.0, 30.0, 90.0, 135.0):
        tx, ty, coherence, _ = orientation_field(stripes(angle), sigma=2.0)
        found = np.rad2deg(np.arctan2(ty[48, 48], tx[48, 48])) % 180.0
        diff = min(abs(found - angle % 180.0), 180.0 - abs(found - angle % 180.0))
        assert diff < 3.0, (angle, found)
        assert coherence[48, 48] > 0.9


def test_bilinear_sampling():
    img = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    x = np.array([0.0, 1.0, 0.5, 0.5], dtype=np.float32)
    y = np.array([0.0, 0.0, 0.0, 0.5], dtype=np.float32)
    assert np.allclose(sample_bilinear(img, x, y), [0.0, 1.0, 0.5, 1.5], atol=1e-3)


def test_line_integral_on_constant_field():
    # along vertical lines the sum only depends on the column
    img = np.tile(np.arange(20, dtype=np.float32), (20, 1))
    tx = np.zeros((20, 20), dtype=np.float32)
    ty = np.ones((20, 20), dtype=np.float32)
    weights = np.ones(4, dtype=np.float32)
    out = line_integral(img, tx, ty, weights) / 7.0
    assert np.allclose(out, img, atol=1e-4)


def test_histogram_matching_follows_target():
    rng = np.random.default_rng(2)
    # a dark photo: most pixels around 0.3
    img = np.clip(0.3 + 0.1 * rng.standard_normal((200, 200)), 0, 1).astype(np.float32)
    target = pencil_target_cdf(k=3.0)
    out = match_histogram(img, target)
    assert np.abs(histogram_cdf(out) - target).max() < 0.02
    # order of the pixels is kept (the mapping only goes up)
    order = np.argsort(img.ravel())
    assert np.all(np.diff(out.ravel()[order]) >= -1e-6)


def test_outlines_on_a_square():
    img = np.ones((80, 80), dtype=np.float32)
    img[20:60, 20:60] = 0.2
    tx, ty, _, _ = orientation_field(img, sigma=2.0)
    lines, _ = flow_xdog(img, tx, ty, sigma=1.0)
    assert lines[40, 21] < 0.5      # a dark line on the border of the square
    assert lines[40, 40] > 0.99     # nothing inside
    assert lines[5, 5] > 0.99       # nothing outside


def test_more_strokes_where_darker():
    tone = np.ones((120, 120), dtype=np.float32)
    tone[:, 60:] = 0.3
    tx = np.full_like(tone, np.cos(np.deg2rad(-45)))
    ty = np.full_like(tone, np.sin(np.deg2rad(-45)))
    graphite = hatch(tone, tx, ty, scale=0.5, seed=3)
    assert graphite[:, 75:].mean() > 5 * graphite[:, :45].mean()


def test_lab_round_trip():
    rng = np.random.default_rng(6)
    rgb = rng.random((30, 40, 3)).astype(np.float32)
    assert np.allclose(lab_to_rgb(rgb_to_lab(rgb)), rgb, atol=1e-4)
    white = rgb_to_lab(np.ones((1, 1, 3)))[0, 0]
    assert abs(white[0] - 100.0) < 0.01 and abs(white[1]) < 0.01 and abs(white[2]) < 0.01


def test_fractal_noise_is_normalized():
    noise = fractal_noise(64, 80, 1.5, np.random.default_rng(4))
    assert abs(noise.mean()) < 1e-4
    assert abs(noise.std() - 1.0) < 1e-3


def test_pipeline_output():
    rng = np.random.default_rng(5)
    photo = gaussian_blur(rng.random((90, 120, 3)).astype(np.float32), 3.0)
    sketch, steps = make_sketch(photo, Settings(seed=7), keep_steps=True)
    assert sketch.shape == (90, 120)
    assert sketch.min() >= 0.0 and sketch.max() <= 1.0
    assert "5_lines" in steps
    again, _ = make_sketch(photo, Settings(seed=7))
    assert np.allclose(sketch, again)  # same seed, same drawing
    color, _ = make_sketch(photo, Settings(color=True))
    assert color.shape == (90, 120, 3)
