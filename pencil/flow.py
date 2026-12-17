"""Walking along the direction field. Used for the outlines and for the strokes."""

import numpy as np


def sample_bilinear(img, x, y):
    """Value of img at float positions (x, y), mixed from the 4 nearest pixels.
    Positions outside the image are moved to the border."""
    h, w = img.shape
    x = np.clip(x, 0.0, w - 1.0)
    y = np.clip(y, 0.0, h - 1.0)
    # on the last row or column I use the pair before it, with weight 1 on the last pixel
    x0 = np.minimum(x.astype(np.int32), w - 2)
    y0 = np.minimum(y.astype(np.int32), h - 2)
    fx = x - x0
    fy = y - y0
    flat = img.ravel()
    i = y0 * w + x0
    top_left, top_right = flat[i], flat[i + 1]
    bottom_left, bottom_right = flat[i + w], flat[i + w + 1]
    top = top_left + fx * (top_right - top_left)
    bottom = bottom_left + fx * (bottom_right - bottom_left)
    return top + fy * (bottom - top)


def nearest_index(x, y, h, w):
    """Flat index of the nearest pixel."""
    xi = np.clip(np.rint(x).astype(np.int32), 0, w - 1)
    yi = np.clip(np.rint(y).astype(np.int32), 0, h - 1)
    return yi * w + xi


def line_integral(values, tx, ty, weights, mask=None, step=1.0):
    """Weighted sum of values along the streamline through every pixel.

    weights[0] is used for the pixel itself and weights[k] for the points k steps
    forward and k steps backward. All pixels move at the same time, so one loop
    step is a few array operations over the whole image.

    The field has no arrow (an edge going left is the same as one going right),
    so at every step I flip the new direction if it points back where I came from.

    If a mask is given only those pixels are computed, the others just get
    their own value times the sum of the weights.
    """
    h, w = values.shape
    if mask is None:
        rows, cols = np.mgrid[0:h, 0:w]
        rows, cols = rows.ravel(), cols.ravel()
    else:
        rows, cols = np.nonzero(mask)
    flat_tx, flat_ty = tx.ravel(), ty.ravel()
    start = rows * w + cols
    total = weights[0] * values.ravel()[start]
    for sign in (1.0, -1.0):
        x = cols.astype(np.float32)
        y = rows.astype(np.float32)
        dx = sign * flat_tx[start]
        dy = sign * flat_ty[start]
        for k in range(1, len(weights)):
            x += step * dx
            y += step * dy
            i = nearest_index(x, y, h, w)
            nx, ny = flat_tx[i], flat_ty[i]
            flip = (nx * dx + ny * dy) < 0
            dx = np.where(flip, -nx, nx)
            dy = np.where(flip, -ny, ny)
            total += weights[k] * sample_bilinear(values, x, y)
    out = values * (weights[0] + 2.0 * weights[1:].sum())
    out.ravel()[start] = total
    return out.astype(np.float32)
