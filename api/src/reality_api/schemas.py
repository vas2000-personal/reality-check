"""Response models (also drive the OpenAPI schema)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

DISCLAIMER = (
    "Experimental demo. This small model was trained on StyleGAN-era faces and is not "
    "reliable for modern generators (diffusion models, face swaps) or heavily edited "
    "photos. Its scores are not calibrated probabilities. Do not use it to make "
    "decisions about people."
)


class ModelOut(BaseModel):
    name: str
    version: str
    sha256: str


class HealthOut(BaseModel):
    status: Literal["ok"]
    model: ModelOut
    backend: str
    device: str
    face_detector: str


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorOut(BaseModel):
    error: ErrorDetail


class FaceOut(BaseModel):
    found: bool
    count: int
    box: list[int] | None  # detected face [x, y, w, h], original image pixels
    crop_box: list[int] | None  # region scored [left, top, right, bottom]


class ImageMeta(BaseModel):
    format: str
    width: int
    height: int


class PredictionOut(BaseModel):
    filename: str
    ok: Literal[True] = True
    label: Literal["ai", "real"]
    p_ai: float
    confidence: float
    verdict: Literal["very_likely", "likely", "uncertain"]
    explanation: str
    face: FaceOut
    image: ImageMeta
    heatmap_png_b64: str | None = None
    warnings: list[str]


class FileErrorOut(BaseModel):
    filename: str
    ok: Literal[False] = False
    status: int
    error: ErrorDetail


class PredictResponse(BaseModel):
    model: ModelOut
    disclaimer: str
    results: list[PredictionOut | FileErrorOut]


class LegacyOut(BaseModel):
    percent_ai: float
