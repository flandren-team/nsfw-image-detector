from __future__ import annotations

from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from app.media import MediaType

T = TypeVar("T")


class ErrorDetail(BaseModel):
    """Structured error payload for failed API requests."""

    code: str = Field(..., description="Machine-readable error code.", examples=["UNSUPPORTED_MEDIA"])
    details: Any | None = Field(
        default=None,
        description="Optional structured error details (for example, field validation errors).",
    )


class ErrorResponse(BaseModel):
    """Standard error response envelope."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "success": False,
                "message": "Unsupported media format",
                "data": None,
                "error": {
                    "code": "UNSUPPORTED_MEDIA",
                    "details": None,
                },
            }
        }
    )

    success: Literal[False] = Field(default=False, description="Always false for failed requests.")
    message: str = Field(..., description="Human-readable error summary.")
    data: None = Field(default=None, description="Always null for failed requests.")
    error: ErrorDetail = Field(..., description="Structured error information.")


class ApiResponse(BaseModel, Generic[T]):
    """Standard API response envelope."""

    success: bool = Field(..., description="Indicates whether the request succeeded.")
    message: str = Field(..., description="Human-readable status message.")
    data: T | None = Field(default=None, description="Response payload when success is true.")
    error: ErrorDetail | None = Field(
        default=None,
        description="Structured error object when success is false; otherwise null.",
    )

    @classmethod
    def ok(cls, data: T, message: str = "Success") -> ApiResponse[T]:
        """Build a successful API response."""
        return cls(success=True, message=message, data=data, error=None)

    @classmethod
    def fail(
        cls,
        message: str,
        code: str,
        details: Any | None = None,
    ) -> ErrorResponse:
        """Build a failed API response."""
        return ErrorResponse(
            message=message,
            error=ErrorDetail(code=code, details=details),
        )


class HealthData(BaseModel):
    """Health check payload."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "ok",
                "model": "hf_hub:Marqo/nsfw-image-detection-384",
            }
        }
    )

    status: Literal["ok"] = Field(..., description="Service health status.")
    model: str = Field(..., description="Loaded Hugging Face / timm model identifier.")


class ScoresData(BaseModel):
    """NSFW/SFW probability scores."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "nsfw": 0.012345,
                "sfw": 0.987655,
            }
        }
    )

    nsfw: float = Field(..., ge=0.0, le=1.0, description="Predicted NSFW probability score (0.0 to 1.0).")
    sfw: float = Field(..., ge=0.0, le=1.0, description="Predicted SFW probability score (0.0 to 1.0).")


class ModerateData(BaseModel):
    """Media moderation result payload."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
            }
        }
    )

    label: Literal["nsfw", "sfw"] = Field(..., description="Classification label based on threshold.")
    is_nsfw: bool = Field(..., description="True when scores.nsfw >= threshold.")
    threshold: float = Field(..., ge=0.0, le=1.0, description="Effective NSFW threshold applied to this request.")
    media_type: MediaType = Field(..., description="Detected media category.")
    frames_evaluated: int = Field(..., ge=1, description="Number of frames scored by the model.")
    scores: ScoresData = Field(..., description="Worst-case NSFW/SFW probability scores across evaluated frames.")
    processing_ms: float = Field(..., ge=0.0, description="Total server-side processing time in milliseconds.")
