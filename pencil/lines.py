"""Outlines with a flow-based XDoG."""

import numpy as np
from scipy.ndimage import maximum_filter

from .flow import line_integral, sample_bilinear


def dog_across_edges(gray, tx, ty, sigma, k=1.6, tau=0.99):
    """Difference of two Gaussians, D = G(sigma) - tau * G(k * sigma), but only
    in 1D across the edge (along the gradient). In flat areas D is a small
    positive number and on the dark side of an edge it goes negative."""
    gx, gy = -ty, tx  # the gradient is the edge direction turned by 90 degrees
    sigma_s = k * sigma
    radius = int(np.ceil(3 * sigma_s))
    t = np.arange(-radius, radius + 1, dtype=np.float32)
    wc = np.exp(-t * t / (2 * sigma * sigma))
    ws = np.exp(-t * t / (2 * sigma_s * sigma_s))
    wc /= wc.sum()
    ws /= ws.sum()

    h, w = gray.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    center = np.zeros_like(gray)
    surround = np.zeros_like(gray)
    for offset, a, b in zip(t, wc, ws):
        v = sample_bilinear(gray, xs + offset * gx, ys + offset * gy)
        center += a * v
        surround += b * v
    return center - tau * surround


def soft_threshold(d, eps=0.0, phi=60.0):
    """XDoG threshold: 1 (paper) above eps and a smooth tanh ramp to black below.
    A big phi gives hard ink lines, a small one gives soft pencil lines."""
    return np.where(d >= eps, 1.0, 1.0 + np.tanh(phi * (d - eps))).astype(np.float32)


def flow_xdog(gray, tx, ty, sigma=1.0, k=1.6, tau=0.99, sigma_m=3.0, eps=0.0, phi=60.0):
    """Line drawing in [0, 1], where 1 is white paper and 0 a black line.
    Also returns the smoothed DoG response."""
    d = dog_across_edges(gray, tx, ty, sigma, k, tau)
    # Gaussian smoothing along the edge direction joins short broken pieces into
    # long lines and removes dots that do not follow any edge. A pixel can only
    # end up negative if a negative value is closer than the radius, so I only
    # compute those pixels.
    radius = int(np.ceil(2 * sigma_m))
    steps = np.arange(radius + 1, dtype=np.float32)
    wm = np.exp(-steps * steps / (2 * sigma_m * sigma_m))
    near_edges = maximum_filter(d < 0, size=2 * radius + 1)
    d = line_integral(d, tx, ty, wm, mask=near_edges) / (wm[0] + 2 * wm[1:].sum())
    return soft_threshold(d, eps, phi), d
