"""FastAPI application: ``uvicorn reality_api.main:app``."""

from __future__ import annotations

import logging
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from functools import partial
from typing import Annotated, Any

import anyio
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import errors
from .config import Settings
from .gradcam import overlay_png_b64
from .model import Predictor, load_predictor
from .preprocess import FaceCrop, decode_image, face_crop
from .schemas import (
    DISCLAIMER,
    ErrorDetail,
    ErrorOut,
    FaceOut,
    FileErrorOut,
    HealthOut,
    ImageMeta,
    LegacyOut,
    ModelOut,
    PredictionOut,
    PredictResponse,
)

log = logging.getLogger("reality_api")

ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    s: {"model": ErrorOut} for s in (413, 415, 422, 500)
}


class BodySizeLimit:
    """Reject request bodies over ``limit`` bytes, by header and while streaming."""

    def __init__(self, app: ASGIApp, limit: int) -> None:
        self.app = app
        self.limit = limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    too_big = int(value) > self.limit
                except ValueError:
                    too_big = False
                if too_big:
                    resp = errors.error_response(
                        413, "request_too_large", "Request body too large."
                    )
                    await resp(scope, receive, send)
                    return
        seen = 0

        async def limited() -> Message:
            nonlocal seen
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > self.limit:
                    raise HTTPException(413, "Request body too large.")
            return msg

        await self.app(scope, limited, send)


def _verdict(confidence: float) -> str:
    if confidence >= 0.9:
        return "very_likely"
    if confidence >= 0.7:
        return "likely"
    return "uncertain"


def _explanation(label: str, verdict: str) -> str:
    what = "AI-generated" if label == "ai" else "a real photo"
    if verdict == "very_likely":
        return f"Very likely {what}."
    if verdict == "likely":
        return f"Likely {what}."
    return f"Uncertain: the model cannot tell (leans {what})."


def heatmap_b64(pred: Predictor, image: Image.Image) -> str:
    return overlay_png_b64(image, pred.gradcam(image))


async def _read_limited(upload: UploadFile, limit: int) -> bytes:
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise errors.file_too_large(limit / (1024 * 1024))
    return data


def create_app(settings: Settings | None = None, predictor: Predictor | None = None) -> FastAPI:
    cfg = settings or Settings()
    limiter = anyio.CapacityLimiter(cfg.max_concurrent_inference)
    state: dict[str, Predictor] = {}
    load_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if cfg.backend == "torch" and predictor is None:
            import torch

            torch.set_num_threads(cfg.num_threads)
        Image.MAX_IMAGE_PIXELS = cfg.max_pixels
        state["predictor"] = predictor or load_predictor(cfg.model_dir, cfg.backend, cfg.device)
        info = state["predictor"].info
        log.info("model %s %s loaded on %s", info.name, info.version, info.device)
        yield
        state.clear()

    app = FastAPI(
        title="reAlity|check API",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/api/docs" if cfg.docs_enabled else None,
        redoc_url=None,
        openapi_url="/api/openapi.json" if cfg.docs_enabled else None,
    )
    errors.install_handlers(app)
    app.add_middleware(BodySizeLimit, limit=cfg.max_body_bytes)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        allow_credentials=False,
        max_age=600,
    )

    def get_predictor() -> Predictor:
        # Serverless runtimes (Vercel) may not run the ASGI lifespan, so load
        # on first use when startup did not.
        # The lock makes simultaneous cold requests share one load.
        if "predictor" not in state:
            with load_lock:
                if "predictor" not in state:
                    Image.MAX_IMAGE_PIXELS = cfg.max_pixels
                    state["predictor"] = predictor or load_predictor(
                        cfg.model_dir, cfg.backend, cfg.device
                    )
        return state["predictor"]

    def model_out() -> ModelOut:
        info = get_predictor().info
        return ModelOut(name=info.name, version=info.version, sha256=info.sha256)

    async def run_cpu[T](fn: Callable[[], T]) -> T:
        return await anyio.to_thread.run_sync(fn, limiter=limiter)

    def prepare(data: bytes, crop: bool) -> tuple[FaceCrop, ImageMeta]:
        decoded = decode_image(data, max_side=cfg.max_side, max_pixels=cfg.max_pixels)
        fc = face_crop(
            decoded.image,
            margin=cfg.face_margin,
            enabled=crop,
            scale=decoded.scale,
            orig_size=(decoded.width, decoded.height),
        )
        meta = ImageMeta(format=decoded.format, width=decoded.width, height=decoded.height)
        if min(decoded.width, decoded.height) < get_predictor().input_size:
            fc.warnings.append("low_resolution")
        return fc, meta

    @app.get("/api/health", response_model=HealthOut)
    async def health() -> HealthOut:
        # A cold load reads and hashes the weights; keep it off the event loop.
        pred = await anyio.to_thread.run_sync(get_predictor)
        return HealthOut(
            status="ok",
            model=model_out(),
            backend=pred.info.backend,
            device=pred.info.device,
            face_detector="opencv-haar-frontalface",
        )

    @app.post("/api/predict", response_model=PredictResponse, responses=ERROR_RESPONSES)
    async def predict(
        files: Annotated[list[UploadFile], File(description="1..RC_MAX_FILES images")],
        heatmap: Annotated[bool, Query(description="Include a Grad-CAM overlay")] = False,
        crop: Annotated[
            bool | None, Query(description="Override face cropping (default: RC_FACE_CROP)")
        ] = None,
    ) -> PredictResponse:
        if not files:
            raise errors.ApiError(422, "no_files", "Upload at least one image.")
        if len(files) > cfg.max_files:
            raise errors.ApiError(
                422, "too_many_files", f"Upload at most {cfg.max_files} images per request."
            )
        use_crop = cfg.face_crop == "auto" if crop is None else crop
        prepared: list[tuple[str, FaceCrop, ImageMeta] | FileErrorOut] = []
        for up in files:
            name = (up.filename or "upload")[:255]
            try:
                data = await _read_limited(up, cfg.max_upload_bytes)
                fc, meta = await run_cpu(partial(prepare, data, use_crop))
                prepared.append((name, fc, meta))
            except errors.ApiError as exc:
                log.info("rejected %r: %s", name, exc.code)
                prepared.append(
                    FileErrorOut(
                        filename=name,
                        status=exc.status,
                        error=ErrorDetail(code=exc.code, message=exc.message),
                    )
                )
        ok = [p for p in prepared if isinstance(p, tuple)]
        pred = get_predictor()
        probs = await run_cpu(lambda: pred.predict_p_ai([fc.image for _, fc, _ in ok]))
        it = iter(probs)
        results: list[PredictionOut | FileErrorOut] = []
        for p in prepared:
            if isinstance(p, FileErrorOut):
                results.append(p)
                continue
            name, fc, meta = p
            p_ai = next(it)
            label = "ai" if p_ai >= 0.5 else "real"
            conf = max(p_ai, 1 - p_ai)
            verdict = _verdict(conf)
            hm = None
            if heatmap:
                hm = await run_cpu(partial(heatmap_b64, pred, fc.image))
            results.append(
                PredictionOut(
                    filename=name,
                    label=label,  # type: ignore[arg-type]
                    p_ai=round(p_ai, 6),
                    confidence=round(conf, 6),
                    verdict=verdict,  # type: ignore[arg-type]
                    explanation=_explanation(label, verdict),
                    face=FaceOut(
                        found=fc.found,
                        count=fc.faces,
                        box=list(fc.box) if fc.box else None,
                        crop_box=list(fc.crop_box) if fc.crop_box else None,
                    ),
                    image=meta,
                    heatmap_png_b64=hm,
                    warnings=fc.warnings,
                )
            )
        return PredictResponse(model=model_out(), disclaimer=DISCLAIMER, results=results)

    if cfg.legacy_endpoint:

        @app.post(
            "/predict",
            response_model=LegacyOut,
            responses=ERROR_RESPONSES,
            deprecated=True,
            summary="Legacy single-image endpoint used by the old CRA frontend",
        )
        async def legacy_predict(image: Annotated[UploadFile, File()]) -> LegacyOut:
            data = await _read_limited(image, cfg.max_upload_bytes)
            fc, _ = await run_cpu(partial(prepare, data, False))
            pred = get_predictor()
            (p_ai,) = await run_cpu(lambda: pred.predict_p_ai([fc.image]))
            return LegacyOut(percent_ai=p_ai)

    return app


app = create_app()
