from __future__ import annotations

import io
import struct
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from reality_api.config import API_ROOT, Settings
from reality_api.main import create_app
from reality_api.model import TorchPredictor, load_predictor

FIXTURES = Path(__file__).parent / "fixtures"
REAL = sorted((FIXTURES / "real").glob("*.jpg"))
AI = sorted((FIXTURES / "ai").glob("*.jpg"))

MakeClient = Callable[..., TestClient]


@pytest.fixture(scope="session")
def predictor() -> TorchPredictor:
    return load_predictor(API_ROOT / "models" / "v0")


@pytest.fixture
def make_client(predictor: TorchPredictor) -> Iterator[MakeClient]:
    clients: list[TestClient] = []

    def make(**overrides: object) -> TestClient:
        settings = Settings(**overrides)  # type: ignore[arg-type]
        client = TestClient(create_app(settings, predictor=predictor))
        client.__enter__()
        clients.append(client)
        return client

    yield make
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(make_client: MakeClient) -> TestClient:
    return make_client()


def image_bytes(img: Image.Image, fmt: str = "PNG", **kw: object) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    return buf.getvalue()


def solid(
    size: tuple[int, int] = (200, 200), color: tuple[int, int, int] = (90, 140, 200)
) -> bytes:
    return image_bytes(Image.new("RGB", size, color))


def noise_png(side: int, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (side, side, 3), dtype=np.uint8)
    return image_bytes(Image.fromarray(arr))


def png_header_only(width: int, height: int) -> bytes:
    """A PNG whose header claims ``width`` x ``height`` (a decompression-bomb shape)."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00" * 64)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
