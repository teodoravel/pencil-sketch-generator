"""Conversion between sRGB and CIE Lab (D65 white), used by the colored pencil mode."""

import numpy as np

# sRGB (linear) to XYZ matrix and the D65 white point
RGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]])
XYZ_TO_RGB = np.linalg.inv(RGB_TO_XYZ)
WHITE = np.array([0.95047, 1.0, 1.08883])
DELTA = 6.0 / 29.0


def srgb_to_linear(c):
    """Undo the gamma curve of sRGB."""
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1.0 / 2.4) - 0.055)


def rgb_to_lab(rgb):
    """L goes from 0 (black) to 100 (white), a is green to red, b is blue to yellow."""
    xyz = srgb_to_linear(rgb.astype(np.float64)) @ RGB_TO_XYZ.T / WHITE
    f = np.where(xyz > DELTA ** 3, np.cbrt(xyz), xyz / (3 * DELTA ** 2) + 4.0 / 29.0)
    lab = np.empty_like(xyz)
    lab[..., 0] = 116.0 * f[..., 1] - 16.0
    lab[..., 1] = 500.0 * (f[..., 0] - f[..., 1])
    lab[..., 2] = 200.0 * (f[..., 1] - f[..., 2])
    return lab


def lab_to_rgb(lab):
    fy = (lab[..., 0] + 16.0) / 116.0
    f = np.stack([fy + lab[..., 1] / 500.0, fy, fy - lab[..., 2] / 200.0], axis=-1)
    xyz = np.where(f > DELTA, f ** 3, 3 * DELTA ** 2 * (f - 4.0 / 29.0)) * WHITE
    return linear_to_srgb(xyz @ XYZ_TO_RGB.T).astype(np.float32)
