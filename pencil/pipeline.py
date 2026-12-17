"""All the steps together, from the photo to the finished sketch."""

from dataclasses import dataclass

import numpy as np

from .color import lab_to_rgb, rgb_to_lab
from .filters import gaussian_blur, guided_filter
from .flow import line_integral
from .hatching import hatch, hatching_field
from .lines import flow_xdog
from .orientation import orientation_field, orientation_to_color
from .paper import paper_texture
from .tonemap import pencil_tone
from .utils import resize_max_side, to_gray


@dataclass
class Settings:
    max_side: int = 1200        # working size (longer side in pixels)
    lines: float = 0.8          # darkness of the outlines, 0 to 1
    line_width: float = 1.0     # 1 is normal, bigger gives thicker outlines
    shading: float = 1.0        # amount of strokes, 0 to 2
    stroke_length: float = 1.0  # 1 is normal
    paper: bool = True          # paper grain on or off
    color: bool = False         # colored pencil instead of graphite
    seed: int = 1               # same seed gives the same strokes


def compose(lines, graphite, tone, paper, tooth, line_strength, scale):
    """Puts the layers on the paper. Every layer takes away some light, so the
    layers are multiplied, the same way graphite builds up on a real sheet.
    Returns the final gray image and the shading darkness (used for color)."""
    grip = 0.8 + 0.2 * tooth  # graphite sticks better to the bumps of the paper
    strokes = 1.0 - np.exp(-0.7 * graphite)
    # a soft graphite layer fills in the tone that the strokes did not reach,
    # like smudging with a finger, so the picture keeps its light and shadow
    target = gaussian_blur(1.0 - tone, max(0.5, scale))
    covered = gaussian_blur(strokes, 4.0 * scale)
    fill = 0.6 * np.clip((target - covered) / (1.0 - covered + 1e-6), 0.0, 1.0)
    # even the darkest graphite still reflects some light, so I stop at 0.88
    shade = 0.88 * (1.0 - (1.0 - strokes * grip) * (1.0 - fill * (0.9 + 0.1 * tooth)))
    line_dark = line_strength * (1.0 - lines) * (0.85 + 0.15 * tooth)
    sketch = paper * (1.0 - line_dark) * (1.0 - shade)
    return np.clip(sketch, 0.0, 1.0).astype(np.float32), shade


def colorize(sketch, shade, rgb, scale):
    """Colored pencil: the strokes carry the color of the photo and the empty
    paper stays white. Done in Lab, where L is the brightness and a, b are the
    color, so the drawing keeps exactly the brightness of the gray sketch."""
    lab = rgb_to_lab(gaussian_blur(rgb, 2.0 * scale))
    amount = np.clip(shade * 1.8, 0.0, 1.0) * 0.9
    lab[..., 0] = sketch * 100.0
    lab[..., 1] *= amount
    lab[..., 2] *= amount
    return np.clip(lab_to_rgb(lab), 0.0, 1.0)


def flow_picture(tx, ty, length=15, seed=0):
    """Classic LIC picture of a direction field: white noise smeared along the
    field. Only used to show the field."""
    rng = np.random.default_rng(seed)
    noise = rng.random(tx.shape).astype(np.float32)
    weights = np.ones(length + 1, dtype=np.float32)
    lic = line_integral(noise, tx, ty, weights) / (2 * length + 1)
    lic = (lic - lic.mean()) / (lic.std() + 1e-9)
    return np.clip(0.5 + 0.18 * lic, 0.0, 1.0)


def make_sketch(rgb, settings=None, progress=None, keep_steps=False):
    """Turn an RGB photo (float, 0 to 1) into a pencil sketch.

    progress is an optional function progress(fraction, text) for the GUI.
    Returns (sketch, steps). steps holds the in between images when
    keep_steps is True, so every stage can be looked at on its own.
    """
    st = settings or Settings()
    steps = {}

    def report(fraction, text):
        if progress is not None:
            progress(fraction, text)

    rgb = resize_max_side(rgb, st.max_side)
    h, w = rgb.shape[:2]
    s = max(h, w) / 1000.0  # all sizes below are meant for a 1000 px image

    report(0.05, "Smoothing")
    gray = to_gray(rgb)
    smooth = guided_filter(gray, gray, r=max(2, round(4 * s)), eps=0.004)

    report(0.15, "Finding directions")
    tx, ty, coherence, _ = orientation_field(smooth, sigma=max(1.0, 2.5 * s))

    report(0.25, "Drawing outlines")
    lines, _ = flow_xdog(smooth, tx, ty, sigma=max(0.6, st.line_width * s),
                         sigma_m=max(1.5, 3.0 * s), phi=60.0)

    report(0.4, "Mapping tones")
    tone = pencil_tone(smooth, strength=0.8, k=3.5)

    report(0.5, "Hatching")
    hx, hy, hcoh, hstrength = orientation_field(smooth, sigma=max(2.0, 6.0 * s))
    fx, fy = hatching_field(hx, hy, hcoh, hstrength, sigma=max(4.0, 9.0 * s),
                            wobble_deg=8.0, wobble_sigma=30.0 * s, seed=st.seed)
    graphite = hatch(tone, fx, fy, scale=s, density=0.08 * st.shading,
                     length=26 * st.stroke_length, seed=st.seed)

    report(0.85, "Paper")
    if st.paper:
        paper, tooth = paper_texture(h, w, scale=s, seed=st.seed)
    else:
        paper = np.ones((h, w), dtype=np.float32)
        tooth = np.full((h, w), 0.5, dtype=np.float32)

    report(0.92, "Putting it together")
    sketch, shade = compose(lines, graphite, tone, paper, tooth, st.lines, s)
    if st.color:
        sketch = colorize(sketch, shade, rgb, s)

    if keep_steps:
        steps["1_gray"] = gray
        steps["2_smoothed"] = smooth
        steps["3_orientation"] = orientation_to_color(tx, ty, coherence)
        steps["4_flow"] = flow_picture(fx, fy)
        steps["5_lines"] = lines
        steps["6_tone"] = tone
        steps["7_strokes"] = np.exp(-0.7 * graphite)
        # the paper is very light, so I stretch it to make the grain visible
        steps["8_paper"] = (paper - paper.min()) / (paper.max() - paper.min() + 1e-9)
        steps["9_sketch"] = sketch
    report(1.0, "Done")
    return sketch, steps
