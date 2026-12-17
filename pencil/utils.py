"""Helpers for loading, saving and converting images."""

import numpy as np
from PIL import Image, ImageOps


def load_image(path, max_side=None):
    """Load an image file as an RGB float32 array with values in [0, 1]."""
    img = Image.open(path)
    if max_side:
        # for big jpg files this lets the decoder skip most of the work
        img.draft("RGB", (max_side, max_side))
    # phone photos keep their rotation in the EXIF data, so I apply it here
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        # transparent parts become white paper
        img = img.convert("RGBA")
        white = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white, img)
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    if max_side:
        rgb = resize_max_side(rgb, max_side)
    return rgb


def resize_max_side(img, max_side):
    """Shrink the image so the longer side is max_side. Smaller images stay as they are."""
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return img
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    # the box filter averages all the pixels that fall into one new pixel,
    # which is the right thing when making an image smaller
    channels = img[..., None] if img.ndim == 2 else img
    out = [np.asarray(Image.fromarray(np.ascontiguousarray(channels[..., c], dtype=np.float32))
                      .resize(size, Image.Resampling.BOX))
           for c in range(channels.shape[2])]
    out = np.stack(out, axis=-1).astype(np.float32)
    return out[..., 0] if img.ndim == 2 else out


def to_gray(rgb):
    """Luminance with the Rec. 601 weights (the eye is most sensitive to green)."""
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def to_uint8(img):
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def save_image(path, img):
    """Save a float image (gray or RGB) as png or jpg."""
    out = Image.fromarray(to_uint8(img))
    if str(path).lower().endswith((".jpg", ".jpeg")):
        out.save(path, quality=95)
    else:
        out.save(path)
