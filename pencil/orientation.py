"""Local orientation of the image from the structure tensor."""

import numpy as np
from scipy.ndimage import correlate1d

from .filters import gaussian_blur


def gradients(img):
    """Scharr derivatives written as two separable 1D filters
    (smoothing in one direction, central difference in the other)."""
    smooth = np.array([3, 10, 3], dtype=np.float32) / 16.0
    diff = np.array([-1, 0, 1], dtype=np.float32) / 2.0
    gx = correlate1d(correlate1d(img, smooth, axis=0, mode="reflect"), diff, axis=1, mode="reflect")
    gy = correlate1d(correlate1d(img, smooth, axis=1, mode="reflect"), diff, axis=0, mode="reflect")
    return gx, gy


def structure_tensor(gray, sigma):
    """The 2x2 matrix [[gx*gx, gx*gy], [gx*gy, gy*gy]] smoothed with a Gaussian.
    Smoothing the products (not the gradients) keeps opposite gradients on the
    two sides of a thin line from cancelling out."""
    gx, gy = gradients(gray)
    jxx = gaussian_blur(gx * gx, sigma)
    jxy = gaussian_blur(gx * gy, sigma)
    jyy = gaussian_blur(gy * gy, sigma)
    return jxx, jxy, jyy


def orientation_field(gray, sigma):
    """Edge direction for every pixel as unit vectors (tx, ty), plus the coherence
    in [0, 1] that says how strongly oriented the neighbourhood is."""
    jxx, jxy, jyy = structure_tensor(gray, sigma)
    # eigenvalues of a symmetric 2x2 matrix in closed form
    root = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy)
    lam1 = 0.5 * (jxx + jyy + root)  # change across the edge
    lam2 = 0.5 * (jxx + jyy - root)  # change along the edge
    # angle of the main eigenvector (the gradient), the edge is 90 degrees from it
    phi = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    theta = phi + np.pi / 2.0
    coherence = ((lam1 - lam2) / (lam1 + lam2 + 1e-9)) ** 2
    strength = np.sqrt(np.maximum(lam1, 0.0))  # roughly the local gradient size
    return (np.cos(theta).astype(np.float32), np.sin(theta).astype(np.float32),
            coherence.astype(np.float32), strength.astype(np.float32))


def orientation_to_color(tx, ty, coherence):
    """Picture of the field: hue is the angle (0 to 180 degrees),
    brightness is the coherence."""
    hue = np.mod(np.arctan2(ty, tx), np.pi) / np.pi * 6.0  # 0 to 6, one unit per 60 degrees
    value = np.clip(np.sqrt(coherence) * 1.2, 0.0, 1.0)
    # HSV to RGB with full saturation: every channel is a shifted triangle wave of the hue
    def channel(n):
        k = np.mod(n + hue, 6.0)
        return value * (1.0 - np.clip(np.minimum(k, 4.0 - k), 0.0, 1.0))
    return np.dstack([channel(5), channel(3), channel(1)]).astype(np.float32)
