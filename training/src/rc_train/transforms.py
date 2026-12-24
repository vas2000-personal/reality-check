"""Image normalization, training augmentation and robustness perturbations.

All PIL / NumPy so they are testable without torch. Training-time
augmentation targets the shortcuts a detector can learn from these sources
(format, compression and size differ between real and generated sets):
random JPEG recompression, down-up resizing, mild blur, random crops.
"""

from __future__ import annotations

import io
import random
from collections.abc import Callable

import numpy as np
from PIL import Image, ImageFilter, ImageOps

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
STORE_SHORT_SIDE = 256
STORE_MAX_ASPECT = 4 / 3


def normalize_for_storage(img: Image.Image, short_side: int = STORE_SHORT_SIDE) -> Image.Image:
    """EXIF-transpose, RGB, center-crop extreme aspect ratios, downscale short side.

    Images smaller than ``short_side`` are kept at their size (no upscaling).
    """
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    if max(w, h) / min(w, h) > STORE_MAX_ASPECT:
        if w > h:
            nw = round(h * STORE_MAX_ASPECT)
            img = img.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
        else:
            nh = round(w * STORE_MAX_ASPECT)
            img = img.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
        w, h = img.size
    s = min(w, h)
    if s > short_side:
        scale = short_side / s
        img = img.resize(
            (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS
        )
    return img


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False, compress_level=6)
    return buf.getvalue()


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out.convert("RGB")


def down_up(img: Image.Image, factor: float) -> Image.Image:
    w, h = img.size
    small = img.resize(
        (max(8, round(w * factor)), max(8, round(h * factor))), Image.Resampling.BILINEAR
    )
    return small.resize((w, h), Image.Resampling.BILINEAR)


def center_crop(img: Image.Image, frac: float) -> Image.Image:
    w, h = img.size
    cw, ch = round(w * frac), round(h * frac)
    left, top = (w - cw) // 2, (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch))


def squash(img: Image.Image, size: int) -> Image.Image:
    """Same as the API's preprocessing: squash-resize to size x size, bilinear."""
    return img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)


def to_chw(img: Image.Image, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    arr = np.asarray(img, np.float32) / np.float32(255.0)
    arr = (arr - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(arr.transpose(2, 0, 1), dtype=np.float32)


class TrainAugment:
    """Random crop + flip + degradations, then squash to ``size``."""

    def __init__(
        self,
        size: int,
        crop_scale: tuple[float, float] = (0.5, 1.0),
        p_flip: float = 0.5,
        p_jpeg: float = 0.5,
        jpeg_q: tuple[int, int] = (50, 95),
        p_resize: float = 0.3,
        resize_f: tuple[float, float] = (0.4, 0.9),
        p_blur: float = 0.1,
        blur_sigma: tuple[float, float] = (0.2, 1.5),
    ) -> None:
        self.size = size
        self.crop_scale = crop_scale
        self.p_flip, self.p_jpeg, self.jpeg_q = p_flip, p_jpeg, jpeg_q
        self.p_resize, self.resize_f = p_resize, resize_f
        self.p_blur, self.blur_sigma = p_blur, blur_sigma

    def __call__(self, img: Image.Image, rng: random.Random) -> Image.Image:
        img = img.convert("RGB")
        w, h = img.size
        area = rng.uniform(*self.crop_scale) * w * h
        aspect = rng.uniform(3 / 4, 4 / 3)
        cw = min(w, max(8, round((area * aspect) ** 0.5)))
        ch = min(h, max(8, round((area / aspect) ** 0.5)))
        left, top = rng.randint(0, w - cw), rng.randint(0, h - ch)
        img = img.crop((left, top, left + cw, top + ch))
        if rng.random() < self.p_flip:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if rng.random() < self.p_resize:
            img = down_up(img, rng.uniform(*self.resize_f))
        if rng.random() < self.p_blur:
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(*self.blur_sigma)))
        if rng.random() < self.p_jpeg:
            img = jpeg(img, rng.randint(*self.jpeg_q))
        return squash(img, self.size)


# Robustness suite: name -> deterministic perturbation applied before the
# predictor's own preprocessing.
PERTURBATIONS: dict[str, Callable[[Image.Image], Image.Image]] = {
    "clean": lambda im: im,
    "jpeg90": lambda im: jpeg(im, 90),
    "jpeg75": lambda im: jpeg(im, 75),
    "jpeg50": lambda im: jpeg(im, 50),
    "resize0.5": lambda im: down_up(im, 0.5),
    "crop0.8": lambda im: center_crop(im, 0.8),
    "resize0.5+jpeg75": lambda im: jpeg(down_up(im, 0.5), 75),
}
