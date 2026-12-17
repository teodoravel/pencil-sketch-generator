"""Tone mapping by histogram matching to a pencil drawing tone distribution."""

import numpy as np


def histogram_cdf(img, bins=256):
    hist, _ = np.histogram(img, bins=bins, range=(0.0, 1.0))
    cdf = np.cumsum(hist).astype(np.float64)
    return cdf / cdf[-1]


def pencil_target_cdf(bins=256, k=3.0):
    """Target distribution p(v) ~ exp(k * v): the number of pixels grows towards
    white. A pencil drawing is mostly light paper and only a few dark spots.
    With k = 3 about half of the pixels end up above 0.8 and around 8% below 0.3."""
    v = (np.arange(bins) + 0.5) / bins
    pdf = np.exp(k * v)
    cdf = np.cumsum(pdf)
    return cdf / cdf[-1]


def match_histogram(gray, target_cdf, bins=256):
    """Histogram specification: every gray level goes to the target level that
    has the same cumulative probability."""
    src_cdf = histogram_cdf(gray, bins)
    levels = (np.arange(bins) + 0.5) / bins
    mapping = np.interp(src_cdf, target_cdf, levels)
    # interpolate instead of using the bin index, so float images keep their detail
    return np.interp(gray, levels, mapping).astype(np.float32)


def pencil_tone(gray, strength=0.8, k=3.0):
    """Mix of the matched image and the original, so the photo keeps some of its own character."""
    matched = match_histogram(gray, pencil_target_cdf(k=k))
    return (strength * matched + (1.0 - strength) * gray).astype(np.float32)
