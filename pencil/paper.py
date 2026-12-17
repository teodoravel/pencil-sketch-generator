"""Paper texture made in the frequency domain."""

import numpy as np

from .filters import gaussian_blur


def fractal_noise(h, w, beta, rng):
    """Noise with a 1/f^beta power spectrum. I make white noise, go to the
    frequency domain with the FFT, scale every frequency and go back.
    beta = 0 stays white noise, a bigger beta gives softer, cloudier noise."""
    white = rng.standard_normal((h, w))
    spectrum = np.fft.fft2(white)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    f = np.sqrt(fx * fx + fy * fy)
    f[0, 0] = 1.0
    spectrum /= f ** (beta / 2.0)  # amplitude ~ f^(-beta/2), so power ~ f^(-beta)
    spectrum[0, 0] = 0.0  # no constant part, so the mean is 0
    noise = np.real(np.fft.ifft2(spectrum))
    return ((noise - noise.mean()) / (noise.std() + 1e-9)).astype(np.float32)


def paper_texture(h, w, scale=1.0, seed=0):
    """Returns (paper, tooth). paper is the brightness of the empty sheet and
    tooth (0 to 1) is high on the small bumps where the graphite gets caught."""
    rng = np.random.default_rng(seed)
    clouds = fractal_noise(h, w, 2.2, rng)
    grain = gaussian_blur(fractal_noise(h, w, 0.6, rng), 0.6 * scale)
    grain /= grain.std() + 1e-9
    height = grain + 0.3 * clouds
    # light coming from the top left on the bumpy surface, like an emboss filter
    gy, gx = np.gradient(height)
    shade = -(gx + gy)
    shade /= shade.std() + 1e-9
    paper = 0.965 + 0.012 * shade + 0.008 * clouds
    tooth = 1.0 / (1.0 + np.exp(-1.6 * grain))
    return np.clip(paper, 0.0, 1.0).astype(np.float32), tooth.astype(np.float32)
