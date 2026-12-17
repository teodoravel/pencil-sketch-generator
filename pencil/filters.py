"""Basic filters: Gaussian blur, box filter with an integral image and the guided filter."""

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


def integral_image(img):
    """Summed area table with an extra row and column of zeros on the top and left,
    so S[y, x] is the sum of all pixels above and to the left of (y, x)."""
    h, w = img.shape
    s = np.zeros((h + 1, w + 1), dtype=np.float64)
    s[1:, 1:] = img.cumsum(axis=0).cumsum(axis=1)
    return s


def box_filter(img, r):
    """Mean over a (2r+1) x (2r+1) window, using 4 lookups in the integral image.
    The cost does not depend on r. Near the border the window gets cut and I
    divide by the number of pixels that are really inside it."""
    h, w = img.shape
    s = integral_image(img)
    y0 = np.clip(np.arange(h) - r, 0, h)
    y1 = np.clip(np.arange(h) + r + 1, 0, h)
    x0 = np.clip(np.arange(w) - r, 0, w)
    x1 = np.clip(np.arange(w) + r + 1, 0, w)
    total = s[y1][:, x1] - s[y0][:, x1] - s[y1][:, x0] + s[y0][:, x0]
    count = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    return (total / count).astype(np.float32)


def guided_filter(guide, src, r, eps):
    """Guided filter (He, Sun and Tang). In every window the output is a linear
    function of the guide, q = a * I + b, where a and b come from least squares.
    In flat areas a goes to 0 (the window gets averaged), on strong edges a goes
    to 1 (the edge is kept). eps decides what counts as an edge."""
    mean_i = box_filter(guide, r)
    mean_p = box_filter(src, r)
    corr_ip = box_filter(guide * src, r)
    corr_ii = box_filter(guide * guide, r)
    var_i = corr_ii - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    # every pixel is inside many windows, so I average their a and b
    mean_a = box_filter(a, r)
    mean_b = box_filter(b, r)
    return (mean_a * guide + mean_b).astype(np.float32)
