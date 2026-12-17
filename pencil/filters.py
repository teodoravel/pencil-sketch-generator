"""Basic filters."""

import numpy as np
from scipy.ndimage import correlate1d


def gaussian_kernel(sigma, radius=None):
    """1D Gaussian kernel that sums to 1."""
    if radius is None:
        radius = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2 * sigma * sigma))
    return k / k.sum()


def gaussian_blur(img, sigma):
    """Separable Gaussian blur: one 1D pass down the columns and one along the rows.
    That is 2*(2r+1) multiplications per pixel instead of (2r+1)^2."""
    if sigma <= 0:
        return img.copy()
    k = gaussian_kernel(sigma)
    out = correlate1d(img, k, axis=0, mode="reflect")
    return correlate1d(out, k, axis=1, mode="reflect")
