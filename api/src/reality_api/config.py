"""Runtime settings, read from environment variables prefixed with ``RC_``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# src/reality_api/config.py -> api/
API_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_ORIGINS = [
    "https://reality.vas-anbu.dev",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RC_", extra="ignore")

    model_dir: Path = API_ROOT / "models" / "v0"
    backend: Literal["numpy", "torch"] = "numpy"
    device: Literal["cpu", "cuda", "auto"] = "cpu"  # torch backend only
    num_threads: int = Field(default=2, ge=1, le=64)
    max_concurrent_inference: int = Field(default=2, ge=1, le=64)

    max_upload_mb: float = Field(default=10.0, gt=0)
    max_files: int = Field(default=10, ge=1, le=100)
    max_pixels: int = Field(default=40_000_000, ge=1)
    max_side: int = Field(default=8000, ge=16)

    face_crop: Literal["auto", "off"] = "auto"
    # Margin added on each side of the detected face box, as a fraction of the
    # box size. Wide (FFHQ-like) framing; tight crops hurt this model.
    face_margin: float = Field(default=0.6, ge=0, le=3)

    cors_origins: list[str] = Field(default_factory=lambda: list(DEFAULT_ORIGINS))
    legacy_endpoint: bool = True
    # Swagger UI and the OpenAPI schema; turn off on public deploys.
    docs_enabled: bool = True

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @property
    def max_body_bytes(self) -> int:
        # All files at their maximum plus room for multipart framing.
        return self.max_upload_bytes * self.max_files + 1024 * 1024
