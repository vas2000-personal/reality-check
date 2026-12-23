"""Upload decoding/validation and face cropping."""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from . import errors

ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")


def sniff_format(data: bytes) -> str | None:
    """Identify the image type from magic bytes; ignores filename and Content-Type."""
    if data.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    return None


@dataclass
class DecodedImage:
    image: Image.Image
    format: str
    width: int
    height: int


def decode_image(data: bytes, *, max_side: int, max_pixels: int) -> DecodedImage:
    fmt = sniff_format(data)
    if fmt is None:
        raise errors.unsupported_type()
    # Pillow's own bomb guard is a backstop; the explicit size check below
    # runs on the header before any pixel data is decoded.
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img = Image.open(io.BytesIO(data), formats=[fmt])
            w, h = img.size
            if max(w, h) > max_side or w * h > max_pixels:
                raise errors.dimensions_too_large(max_side, max_pixels)
            img.load()
    except errors.ApiError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise errors.dimensions_too_large(max_side, max_pixels) from exc
    except Exception as exc:  # truncated/corrupt files raise assorted errors
        raise errors.corrupt_image() from exc
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    return DecodedImage(rgb, fmt, rgb.width, rgb.height)


@dataclass
class FaceCrop:
    image: Image.Image
    found: bool
    applied: bool
    box: tuple[int, int, int, int] | None = None  # detected face, x, y, w, h
    crop_box: tuple[int, int, int, int] | None = None  # region fed to the model
    faces: int = 0
    warnings: list[str] = field(default_factory=list)


@lru_cache(maxsize=1)
def _cascade() -> Any:
    import cv2

    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"  # type: ignore[attr-defined]
    det = cv2.CascadeClassifier(path)
    if det.empty():
        raise RuntimeError(f"cannot load Haar cascade {path}")
    return det


def detect_faces(img: Image.Image) -> list[tuple[int, int, int, int]]:
    """Return face boxes (x, y, w, h) in original image coordinates."""
    import cv2

    scale = min(1.0, 1024 / max(img.size))
    small = (
        img
        if scale == 1.0
        else img.resize(
            (max(1, round(img.width * scale)), max(1, round(img.height * scale))),
            Image.Resampling.BILINEAR,
        )
    )
    gray = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2GRAY)
    min_size = max(24, int(min(small.size) * 0.08))
    found = _cascade().detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_size, min_size)
    )
    return [
        (round(x / scale), round(y / scale), round(w / scale), round(h / scale))
        for (x, y, w, h) in found
    ]


def square_crop_box(
    face: tuple[int, int, int, int], width: int, height: int, margin: float
) -> tuple[int, int, int, int]:
    """Square box centered on the face with ``margin`` on each side, kept in bounds.

    Returns (left, top, right, bottom). If the square would exceed the image it
    shrinks to the shorter image side and shifts to stay inside.
    """
    x, y, w, h = face
    side = min(round(max(w, h) * (1 + 2 * margin)), width, height)
    cx, cy = x + w / 2, y + h / 2
    left = int(min(max(cx - side / 2, 0), width - side))
    top = int(min(max(cy - side / 2, 0), height - side))
    return left, top, left + side, top + side


def face_crop(img: Image.Image, *, margin: float, enabled: bool = True) -> FaceCrop:
    if not enabled:
        return FaceCrop(img, found=False, applied=False)
    faces = detect_faces(img)
    if not faces:
        return FaceCrop(img, found=False, applied=False, warnings=["no_face_found"])
    face = max(faces, key=lambda f: f[2] * f[3])
    warn = ["multiple_faces"] if len(faces) > 1 else []
    box = square_crop_box(face, img.width, img.height, margin)
    return FaceCrop(
        img.crop(box),
        found=True,
        applied=True,
        box=face,
        crop_box=box,
        faces=len(faces),
        warnings=warn,
    )
