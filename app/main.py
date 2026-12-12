from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

import anyio
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import Settings
from app.detector import NsfwDetector
from app.media import (
    InvalidMediaError,
    MediaError,
    MediaTimeoutError,
    PayloadTooLargeError,
    UnsupportedMediaError,
    configure_pillow,
    extract_media_frames,
)
from app.schemas import ApiResponse, ErrorResponse, HealthData, ModerateData, ScoresData

UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB

OPENAPI_DESCRIPTION = """
Internal HTTP API for NSFW scoring on images, animated GIF/WebP, and videos using `Marqo/nsfw-image-detection-384`.

### Response Envelope
All endpoints return a consistent JSON envelope:
- `success`: `true` on success, `false` on error
- `message`: human-readable summary
- `data`: endpoint payload on success, `null` on error
- `error`: `null` on success, `{"code": "...", "details": ...}` on error

### Scoring & Threshold
- **Static images**: evaluates the full image.
- **Animated GIF/WebP & videos**: samples frames (default `10%`, `50%`, `90%`) and returns the highest `nsfw` score.
- **`threshold`**: optional `multipart/form-data` field (`0.0`–`1.0`) to override the server `NSFW_THRESHOLD` default per request.
""".strip()

OPENAPI_TAGS = [
    {
        "name": "System",
        "description": "Service health and model readiness endpoints.",
    },
    {
        "name": "Moderation",
        "description": "NSFW media classification endpoints.",
    },
]

MEDIA_ERROR_MAP: tuple[tuple[type[MediaError], int, str], ...] = (
    (PayloadTooLargeError, 413, "PAYLOAD_TOO_LARGE"),
    (UnsupportedMediaError, 415, "UNSUPPORTED_MEDIA"),
    (InvalidMediaError, 400, "INVALID_MEDIA"),
    (MediaTimeoutError, 504, "MEDIA_TIMEOUT"),
)

HTTP_ERROR_CODES: dict[int, str] = {
    400: "BAD_REQUEST",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    413: "PAYLOAD_TOO_LARGE",
    415: "UNSUPPORTED_MEDIA",
    422: "VALIDATION_ERROR",
    500: "INTERNAL_ERROR",
    503: "SERVICE_UNAVAILABLE",
    504: "GATEWAY_TIMEOUT",
}


def _error_doc(description: str, code: str, message: str, details: Any | None = None) -> dict[str, Any]:
    return {
        "model": ErrorResponse,
        "description": description,
        "content": {
            "application/json": {
                "example": {
                    "success": False,
                    "message": message,
                    "data": None,
                    "error": {
                        "code": code,
                        "details": details,
                    },
                }
            }
        },
    }


ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: _error_doc("Invalid or corrupted media payload", "INVALID_MEDIA", "Uploaded file is empty"),
    413: _error_doc(
        "Uploaded file exceeds size limit",
        "PAYLOAD_TOO_LARGE",
        "Uploaded file exceeds maximum allowed size of 25 MB",
    ),
    415: _error_doc("Unsupported media format", "UNSUPPORTED_MEDIA", "Unsupported media format"),
    422: _error_doc(
        "Request validation failed",
        "VALIDATION_ERROR",
        "Request validation failed",
        details=[
            {
                "type": "less_than_equal",
                "loc": ["body", "threshold"],
                "msg": "Input should be less than or equal to 1",
                "input": "1.5",
            }
        ],
    ),
    503: _error_doc("Model is not ready", "MODEL_NOT_READY", "Model is not loaded"),
    504: _error_doc(
        "Media processing timed out",
        "MEDIA_TIMEOUT",
        "Video frame extraction timed out",
    ),
}


class ApiError(Exception):
    """Application HTTP error rendered with the standard ApiResponse envelope."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: Any | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details


def _error_json_response(
    status_code: int,
    code: str,
    message: str,
    details: Any | None = None,
) -> JSONResponse:
    payload = ApiResponse.fail(message=message, code=code, details=details).model_dump()
    return JSONResponse(status_code=status_code, content=payload)


def _resolve_media_error(exc: MediaError) -> tuple[int, str]:
    for error_cls, status_code, code in MEDIA_ERROR_MAP:
        if isinstance(exc, error_cls):
            return status_code, code
    return 400, "MEDIA_ERROR"


def _require_detector(app_instance: FastAPI) -> NsfwDetector:
    loaded_detector: NsfwDetector | None = getattr(app_instance.state, "detector", None)
    if loaded_detector is None:
        raise ApiError(
            status_code=503,
            code="MODEL_NOT_READY",
            message="Model is not loaded",
        )
    return loaded_detector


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


def _register_exception_handlers(application: FastAPI, logger: logging.Logger) -> None:
    @application.exception_handler(ApiError)
    async def handle_api_error(_request: Request, exc: ApiError) -> JSONResponse:
        return _error_json_response(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            details=exc.details,
        )

    @application.exception_handler(MediaError)
    async def handle_media_error(_request: Request, exc: MediaError) -> JSONResponse:
        status_code, code = _resolve_media_error(exc)
        return _error_json_response(status_code=status_code, code=code, message=str(exc))

    @application.exception_handler(StarletteHTTPException)
    async def handle_http_exception(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = HTTP_ERROR_CODES.get(exc.status_code, "HTTP_ERROR")
        message = exc.detail if isinstance(exc.detail, str) else "HTTP request failed"
        details = None if isinstance(exc.detail, str) else jsonable_encoder(exc.detail)
        return _error_json_response(
            status_code=exc.status_code,
            code=code,
            message=message,
            details=details,
        )

    @application.exception_handler(RequestValidationError)
    async def handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return _error_json_response(
            status_code=422,
            code="VALIDATION_ERROR",
            message="Request validation failed",
            details=jsonable_encoder(exc.errors()),
        )

    @application.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, _exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error during request")
        return _error_json_response(
            status_code=500,
            code="INTERNAL_ERROR",
            message="Internal server error",
        )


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
        description=OPENAPI_DESCRIPTION,
        version="0.1.0",
        openapi_tags=OPENAPI_TAGS,
        lifespan=lifespan,
    )
    _register_exception_handlers(application, logger)

    @application.get(
        "/health",
        tags=["System"],
        summary="Health Check",
        description="Verify that the API process is running and the NSFW detection model is loaded.",
        response_description="Service health status and loaded model identifier.",
        response_model=ApiResponse[HealthData],
        responses={
            200: {
                "description": "Service health status and loaded model identifier.",
                "content": {
                    "application/json": {
                        "example": {
                            "success": True,
                            "message": "Service is healthy",
                            "data": {
                                "status": "ok",
                                "model": "hf_hub:Marqo/nsfw-image-detection-384",
                            },
                            "error": None,
                        }
                    }
                },
            },
            503: ERROR_RESPONSES[503],
        },
    )
    async def health() -> ApiResponse[HealthData]:
        loaded_detector = _require_detector(application)
        return ApiResponse.ok(
            data=HealthData(status="ok", model=loaded_detector.model_id),
            message="Service is healthy",
        )

    @application.post(
        "/moderate",
        tags=["Moderation"],
        summary="Moderate Media",
        description=(
            "Analyze an uploaded image, animated GIF/WebP, or video and return NSFW/SFW probability "
            "scores along with a classification label based on the applied threshold."
        ),
        response_description="Moderation classification and probability scores.",
        response_model=ApiResponse[ModerateData],
        responses={
            200: {
                "description": "Moderation classification and probability scores.",
                "content": {
                    "application/json": {
                        "example": {
                            "success": True,
                            "message": "Media moderated successfully",
                            "data": {
                                "label": "sfw",
                                "is_nsfw": False,
                                "threshold": 0.5,
                                "media_type": "image",
                                "frames_evaluated": 1,
                                "scores": {
                                    "nsfw": 0.012345,
                                    "sfw": 0.987655,
                                },
                                "processing_ms": 45.2,
                            },
                            "error": None,
                        }
                    }
                },
            },
            **ERROR_RESPONSES,
        },
    )
    async def moderate(
        file: UploadFile = File(
            ...,
            description="Media file to inspect (image, animated GIF/WebP, or video).",
        ),
        threshold: float | None = Form(
            default=None,
            ge=0.0,
            le=1.0,
            description=(
                "Optional NSFW threshold override in [0.0, 1.0]. Marks media as `nsfw` when "
                "`scores.nsfw >= threshold`. Defaults to server `NSFW_THRESHOLD`."
            ),
            examples=[0.5],
        ),
    ) -> ApiResponse[ModerateData]:
        started = time.perf_counter()
        loaded_detector = _require_detector(application)
        applied_threshold = cfg.nsfw_threshold if threshold is None else threshold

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
        finally:
            await file.close()

        is_nsfw = result.scores.nsfw >= applied_threshold
        label: Literal["nsfw", "sfw"] = "nsfw" if is_nsfw else "sfw"
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

        return ApiResponse.ok(
            data=ModerateData(
                label=label,
                is_nsfw=is_nsfw,
                threshold=round(applied_threshold, 6),
                media_type=extracted.media_type,
                frames_evaluated=result.frames_evaluated,
                scores=ScoresData(
                    nsfw=round(result.scores.nsfw, 6),
                    sfw=round(result.scores.sfw, 6),
                ),
                processing_ms=elapsed_ms,
            ),
            message="Media moderated successfully",
        )

    return application


app = create_app()
