"""Render a Grad-CAM map as a PNG overlay."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

OVERLAY_SIZE = 256


def overlay_png_b64(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> str:
    """Blend a JET-colored CAM over the (squashed) model input; return base64 PNG."""
    import cv2

    size = (OVERLAY_SIZE, OVERLAY_SIZE)
    base = np.asarray(image.convert("RGB").resize(size, Image.Resampling.BILINEAR), np.float32)
    cam_u8 = (np.clip(cam, 0, 1) * 255).astype(np.uint8)
    cam_big = cv2.resize(cam_u8, size, interpolation=cv2.INTER_CUBIC)
    color = cv2.cvtColor(cv2.applyColorMap(cam_big, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    blended = (1 - alpha) * base + alpha * color.astype(np.float32)
    out = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    out.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")
