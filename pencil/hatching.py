"""Pencil strokes that follow the direction field."""

import numpy as np

from .filters import gaussian_blur
from .flow import nearest_index


def smoothstep(a, b, x):
    """0 below a, 1 above b and a smooth S curve in between."""
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def hatching_field(tx, ty, coherence, strength, sigma=6.0, default_angle=-45.0,
                   wobble_deg=12.0, wobble_sigma=25.0, seed=0):
    """Direction for the strokes.

    Where the image has a clear orientation (hair, folds, strong edges) the
    strokes follow it. In flat areas the structure tensor only sees noise, so
    there I fall back to a diagonal, the way a right handed person hatches.
    The mixing is done on the double angle (cos 2a, sin 2a), because there a
    direction and its opposite are the same point and can be averaged.
    A slow random wobble is added so big areas do not look machine made.
    """
    trust = smoothstep(0.15, 0.6, coherence) * smoothstep(0.02, 0.06, strength)
    a = np.deg2rad(default_angle)
    c2 = trust * (tx * tx - ty * ty) + (1.0 - trust) * np.cos(2 * a)
    s2 = trust * (2.0 * tx * ty) + (1.0 - trust) * np.sin(2 * a)
    c2 = gaussian_blur(c2, sigma)
    s2 = gaussian_blur(s2, sigma)
    theta = 0.5 * np.arctan2(s2, c2)

    rng = np.random.default_rng(seed)
    wobble = gaussian_blur(rng.standard_normal(tx.shape).astype(np.float32), wobble_sigma)
    theta += np.deg2rad(wobble_deg) * wobble / (wobble.std() + 1e-9)
    return np.cos(theta).astype(np.float32), np.sin(theta).astype(np.float32)


def rotate_field(tx, ty, angle_deg):
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return (c * tx - s * ty).astype(np.float32), (s * tx + c * ty).astype(np.float32)


def seed_points(prob, cell, rng):
    """Start points for the strokes, spread more evenly than plain noise.
    The image is cut into cells, every cell gets one candidate at a random spot
    inside it and the candidate is kept with probability prob * cell^2."""
    h, w = prob.shape
    gh, gw = -(-h // cell), -(-w // cell)
    cy = np.clip(np.arange(gh)[:, None] * cell + rng.integers(0, cell, size=(gh, gw)), 0, h - 1)
    cx = np.clip(np.arange(gw)[None, :] * cell + rng.integers(0, cell, size=(gh, gw)), 0, w - 1)
    keep = rng.random((gh, gw)) < prob[cy, cx] * cell * cell
    ys, xs = cy[keep], cx[keep]
    pressure = rng.uniform(0.45, 1.0, size=ys.size).astype(np.float32)
    return ys, xs, pressure


def trace_strokes(ys, xs, pressure, tx, ty, length):
    """Walk from every start point along the field, length steps forward and
    length steps backward, and leave graphite on the way. This is the scatter
    form of line integral convolution: LIC collects values along the
    streamline of every pixel, here every point spreads itself along its
    streamline, which is much faster when there are few points.
    The Hann weights make every stroke fade at both ends like a real one."""
    h, w = tx.shape
    flat_tx, flat_ty = tx.ravel(), ty.ravel()
    k = np.arange(length + 1, dtype=np.float32)
    weights = 0.5 * (1.0 + np.cos(np.pi * k / (length + 1)))
    where, amount = [], []

    def deposit(x, y, value):
        # bilinear splat: the value is shared by the 4 nearest pixels
        inside = (x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1)
        x, y, value = x[inside], y[inside], value[inside]
        x0 = x.astype(np.int32)
        y0 = y.astype(np.int32)
        fx = x - x0
        fy = y - y0
        i = y0 * w + x0
        where.extend([i, i + 1, i + w, i + w + 1])
        amount.extend([value * (1 - fx) * (1 - fy), value * fx * (1 - fy),
                       value * (1 - fx) * fy, value * fx * fy])

    start_x = xs.astype(np.float32)
    start_y = ys.astype(np.float32)
    deposit(start_x, start_y, weights[0] * pressure)
    start = ys * w + xs
    for sign in (1.0, -1.0):
        x = start_x.copy()
        y = start_y.copy()
        dx = sign * flat_tx[start]
        dy = sign * flat_ty[start]
        for step in range(1, length + 1):
            x += dx
            y += dy
            i = nearest_index(x, y, h, w)
            nx, ny = flat_tx[i], flat_ty[i]
            flip = (nx * dx + ny * dy) < 0  # the field has no arrow, keep going the same way
            dx = np.where(flip, -nx, nx)
            dy = np.where(flip, -ny, ny)
            deposit(x, y, weights[step] * pressure)

    if not where:
        return np.zeros((h, w), dtype=np.float32)
    canvas = np.bincount(np.concatenate(where), weights=np.concatenate(amount), minlength=h * w)
    return canvas.reshape(h, w).astype(np.float32)


def hatch(tone, tx, ty, scale=1.0, density=0.11, length=26, cross_angle=50.0, seed=1):
    """Layers of strokes. Light areas get a few strokes, darker areas more, and
    the dark parts get a second and a third layer at an angle (cross hatching).
    Sizes are meant for a 1000 px image and get multiplied by scale.
    Returns the amount of graphite per pixel (0 means none)."""
    rng = np.random.default_rng(seed)
    dark = np.clip(1.0 - tone, 0.0, 1.0)
    cell = max(2, round(3 * scale))
    prob = density / max(scale, 0.3) ** 2
    length = max(6, round(length * scale))
    layers = [
        (0.0, smoothstep(0.06, 0.7, dark)),
        (cross_angle, smoothstep(0.35, 0.8, dark)),
        (-cross_angle, smoothstep(0.6, 0.95, dark)),
    ]
    graphite = np.zeros_like(tone)
    for angle, amount in layers:
        lx, ly = rotate_field(tx, ty, angle)
        ys, xs, pressure = seed_points(prob * amount, cell, rng)
        graphite += trace_strokes(ys, xs, pressure, lx, ly, length)
    # the dots are one pixel wide, a small blur gives the width of the lead
    return gaussian_blur(graphite, max(0.5, 0.7 * scale))
