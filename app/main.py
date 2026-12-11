from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Literal

import anyio
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.config import Settings
from app.detector import NsfwDetector
from app.media import (
    InvalidMediaError,
    MediaTimeoutError,
    MediaType,
    PayloadTooLargeError,
    UnsupportedMediaError,
    configure_pillow,
    extract_media_frames,
)

UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model: str


class ScoresResponse(BaseModel):
    nsfw: float
    sfw: float


class ModerateResponse(BaseModel):
    media_type: MediaType
    frames_evaluated: int
    scores: ScoresResponse
    processing_ms: float


async def _read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Read upload stream in chunks and abort early if max_bytes is exceeded."""
    chunks: list[bytes] = []
    total = 0
    while chunk := await upload.read(UPLOAD_CHUNK_SIZE):
        total += len(chunk)
        if total > max_bytes:
            raise PayloadTooLargeError(
                f"Uploaded file exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB"
            )
        chunks.append(chunk)
    return b"".join(chunks)


def create_app(
    settings: Settings | None = None,
    detector: NsfwDetector | None = None,
) -> FastAPI:
    """Create the FastAPI application."""
    cfg = settings or Settings()
    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger = logging.getLogger("nsfw_api")
    configure_pillow(cfg.max_image_pixels)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        app_instance.state.settings = cfg
        app_instance.state.semaphore = asyncio.Semaphore(cfg.max_concurrent_inferences)
        if detector is not None:
            app_instance.state.detector = detector
        else:
            logger.info("Loading model %s (local_files_only=%s)", cfg.model_id, cfg.local_files_only)
            app_instance.state.detector = await anyio.to_thread.run_sync(
                lambda: NsfwDetector(
                    model_id=cfg.model_id,
                    local_files_only=cfg.local_files_only,
                    torch_num_threads=cfg.torch_num_threads,
                )
            )
            logger.info("Model loaded and ready")
        yield

    application = FastAPI(
        title="NSFW Media Moderation API",
        version="0.1.0",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        loaded_detector: NsfwDetector | None = getattr(application.state, "detector", None)
        if loaded_detector is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        return HealthResponse(status="ok", model=loaded_detector.model_id)

    @application.post("/moderate", response_model=ModerateResponse)
    async def moderate(file: UploadFile = File(...)) -> ModerateResponse:
        started = time.perf_counter()
        loaded_detector: NsfwDetector | None = getattr(application.state, "detector", None)
        if loaded_detector is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        try:
            data = await _read_upload_limited(file, cfg.max_file_size_bytes)
            async with application.state.semaphore:
                extracted = await anyio.to_thread.run_sync(
                    lambda: extract_media_frames(
                        data,
                        filename=file.filename,
                        content_type=file.content_type,
                        sample_positions=cfg.sample_positions,
                        ffmpeg_timeout_seconds=cfg.ffmpeg_timeout_seconds,
                    )
                )
                result = await anyio.to_thread.run_sync(
                    lambda: loaded_detector.predict_images(extracted.frames)
                )
        except PayloadTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except UnsupportedMediaError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        except InvalidMediaError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except MediaTimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        finally:
            await file.close()

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return ModerateResponse(
            media_type=extracted.media_type,
            frames_evaluated=result.frames_evaluated,
            scores=ScoresResponse(nsfw=result.scores.nsfw, sfw=result.scores.sfw),
            processing_ms=elapsed_ms,
        )

    return application


app = create_app()
