"""Large-pixel uploads are decoded at a bounded working size (memory DoS guard).

Before this, ten 8000x5000 JPEGs (~0.8 MB each) OOM-killed the 1 GB container.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from reality_api.preprocess import KEEP_SIDE, WORK_SIDE, decode_image, face_crop

from .conftest import REAL, image_bytes


def gradient(w: int, h: int) -> Image.Image:
    x = np.linspace(0, 255, w, dtype=np.float32)[None, :]
    y = np.linspace(0, 255, h, dtype=np.float32)[:, None]
    a = np.stack(
        [np.broadcast_to(x, (h, w)), np.broadcast_to(y, (h, w)), np.full((h, w), 99.0)], -1
    )
    return Image.fromarray(a.astype(np.uint8))


def post(client: TestClient, name: str, data: bytes, query: str = "") -> Any:
    r = client.post(f"/api/predict{query}", files=[("files", (name, data, "image/jpeg"))])
    assert r.status_code == 200
    return r.json()["results"][0]


def test_large_jpeg_decoded_at_working_size() -> None:
    data = image_bytes(gradient(6000, 4000), "JPEG", quality=80)
    d = decode_image(data, max_side=8000, max_pixels=40_000_000)
    assert max(d.image.size) <= WORK_SIDE
    assert (d.width, d.height) == (6000, 4000)
    assert abs(d.scale - 6000 / d.image.width) < 1e-9


def test_large_png_decoded_at_working_size() -> None:
    data = image_bytes(gradient(3000, 1000), "PNG")
    d = decode_image(data, max_side=8000, max_pixels=40_000_000)
    assert d.image.size == (WORK_SIDE, round(WORK_SIDE / 3))
    assert (d.width, d.height) == (3000, 1000)


def test_large_rotated_jpeg_reports_rotated_original_size() -> None:
    exif = Image.Exif()
    exif[0x0112] = 6
    data = image_bytes(gradient(3000, 2000), "JPEG", exif=exif.tobytes())
    d = decode_image(data, max_side=8000, max_pixels=40_000_000)
    assert (d.width, d.height) == (2000, 3000)
    assert d.image.height > d.image.width


def test_kept_image_is_capped() -> None:
    img = gradient(1500, 1000)
    assert max(face_crop(img, margin=0.6, enabled=False).image.size) == KEEP_SIDE
    assert max(face_crop(img, margin=0.6).image.size) == KEEP_SIDE  # no face found


def test_boxes_reported_in_original_coordinates(client: TestClient) -> None:
    small = Image.open(REAL[0]).convert("RGB")
    k = 12
    big = small.resize((small.width * k, small.height * k), Image.Resampling.LANCZOS)
    ref = post(client, "small.jpg", image_bytes(small, "JPEG", quality=95))
    res = post(client, "big.jpg", image_bytes(big, "JPEG", quality=90))
    assert (res["image"]["width"], res["image"]["height"]) == big.size
    assert res["label"] == ref["label"] == "real"
    tol = 0.05 * big.width
    for a, b in zip(res["face"]["box"], ref["face"]["box"], strict=True):
        assert abs(a - b * k) <= tol
    left, top, right, bottom = res["face"]["crop_box"]
    assert 0 <= left < right <= big.width and 0 <= top < bottom <= big.height


def test_batch_of_large_images(client: TestClient) -> None:
    data = image_bytes(gradient(8000, 5000), "JPEG", quality=85)
    files = [("files", (f"{i}.jpg", data, "image/jpeg")) for i in range(10)]
    r = client.post("/api/predict?crop=false", files=files)
    assert r.status_code == 200
    results = r.json()["results"]
    assert len(results) == 10
    assert all(x["image"]["width"] == 8000 for x in results)
