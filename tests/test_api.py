from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main as main_module
from app.config import Settings
from app.detector import DetectionResult, ModerationScores
from app.main import create_app
from app.media import MediaTimeoutError


class _FakeDetector:
    model_id = "hf_hub:Marqo/nsfw-image-detection-384"

    def __init__(self, nsfw: float = 0.125, sfw: float = 0.875) -> None:
        self._nsfw = nsfw
        self._sfw = sfw

    def predict_images(self, images: Sequence[Image.Image]) -> DetectionResult:
        return DetectionResult(
            scores=ModerationScores(nsfw=self._nsfw, sfw=self._sfw),
            frames_evaluated=len(images),
        )


def _png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (100, 100), color=(20, 40, 60)).save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_moderate_image() -> None:
    app = create_app(settings=Settings(), detector=_FakeDetector())  # type: ignore[arg-type]
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {
            "success": True,
            "message": "Service is healthy",
            "data": {
                "status": "ok",
                "model": "hf_hub:Marqo/nsfw-image-detection-384",
            },
            "error": None,
        }

        resp = client.post(
            "/moderate",
            files={"file": ("test.png", _png_bytes(), "image/png")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["success"] is True
        assert body["message"] == "Media moderated successfully"
        assert body["error"] is None
        data = body["data"]
        assert data["label"] == "sfw"
        assert data["is_nsfw"] is False
        assert data["threshold"] == 0.5
        assert data["media_type"] == "image"
        assert data["frames_evaluated"] == 1
        assert data["scores"] == {"nsfw": 0.125, "sfw": 0.875}
        assert data["processing_ms"] >= 0.0


def test_moderate_nsfw_threshold() -> None:
    app = create_app(
        settings=Settings(nsfw_threshold=0.7),
        detector=_FakeDetector(nsfw=0.75, sfw=0.25),  # type: ignore[arg-type]
    )
    with TestClient(app) as client:
        resp = client.post(
            "/moderate",
            files={"file": ("test.png", _png_bytes(), "image/png")},
        )
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["label"] == "nsfw"
        assert data["is_nsfw"] is True
        assert data["threshold"] == 0.7
        assert data["scores"] == {"nsfw": 0.75, "sfw": 0.25}


def test_moderate_threshold_payload_override_and_validation() -> None:
    app = create_app(
        settings=Settings(nsfw_threshold=0.5),
        detector=_FakeDetector(nsfw=0.35, sfw=0.65),  # type: ignore[arg-type]
    )
    with TestClient(app) as client:
        # Lowering threshold per request marks score 0.35 as NSFW
        lower = client.post(
            "/moderate",
            files={"file": ("test.png", _png_bytes(), "image/png")},
            data={"threshold": "0.35"},
        )
        assert lower.status_code == 200
        lower_data = lower.json()["data"]
        assert lower_data["label"] == "nsfw"
        assert lower_data["is_nsfw"] is True
        assert lower_data["threshold"] == 0.35

        # Raising threshold per request keeps score 0.35 as SFW
        higher = client.post(
            "/moderate",
            files={"file": ("test.png", _png_bytes(), "image/png")},
            data={"threshold": "0.8"},
        )
        assert higher.status_code == 200
        higher_data = higher.json()["data"]
        assert higher_data["label"] == "sfw"
        assert higher_data["is_nsfw"] is False
        assert higher_data["threshold"] == 0.8

        # Out-of-range or non-numeric threshold triggers standard 422 validation error
        for bad_value in ("1.5", "-0.1", "not-a-number"):
            invalid = client.post(
                "/moderate",
                files={"file": ("test.png", _png_bytes(), "image/png")},
                data={"threshold": bad_value},
            )
            assert invalid.status_code == 422
            body = invalid.json()
            assert body["success"] is False
            assert body["data"] is None
            assert body["error"]["code"] == "VALIDATION_ERROR"
            assert isinstance(body["error"]["details"], list)


def test_openapi_schema_documents_threshold_and_errors() -> None:
    app = create_app(settings=Settings(), detector=_FakeDetector())  # type: ignore[arg-type]
    with TestClient(app) as client:
        resp = client.get("/openapi.json")
        assert resp.status_code == 200
        schema = resp.json()

        moderate_op = schema["paths"]["/moderate"]["post"]
        assert moderate_op["tags"] == ["Moderation"]
        body_ref = moderate_op["requestBody"]["content"]["multipart/form-data"]["schema"]["$ref"]
        body_name = body_ref.split("/")[-1]
        body_props = schema["components"]["schemas"][body_name]["properties"]
        assert "file" in body_props
        assert "threshold" in body_props
        assert schema["components"]["schemas"][body_name]["required"] == ["file"]
        assert (
            moderate_op["responses"]["415"]["content"]["application/json"]["schema"]["$ref"]
            == "#/components/schemas/ErrorResponse"
        )


def test_moderate_error_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app(
        settings=Settings(max_file_size_mb=1),
        detector=_FakeDetector(),  # type: ignore[arg-type]
    )
    with TestClient(app) as client:
        empty = client.post(
            "/moderate",
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert empty.status_code == 400
        assert empty.json() == {
            "success": False,
            "message": "Uploaded file is empty",
            "data": None,
            "error": {"code": "INVALID_MEDIA", "details": None},
        }

        unsupported = client.post(
            "/moderate",
            files={"file": ("doc.txt", b"just plain text", "text/plain")},
        )
        assert unsupported.status_code == 415
        assert unsupported.json() == {
            "success": False,
            "message": "Unsupported media format",
            "data": None,
            "error": {"code": "UNSUPPORTED_MEDIA", "details": None},
        }

        oversized = client.post(
            "/moderate",
            files={"file": ("big.bin", b"a" * (1024 * 1024 + 1), "application/octet-stream")},
        )
        assert oversized.status_code == 413
        assert oversized.json() == {
            "success": False,
            "message": "Uploaded file exceeds maximum allowed size of 1 MB",
            "data": None,
            "error": {"code": "PAYLOAD_TOO_LARGE", "details": None},
        }

        missing_file = client.post("/moderate")
        assert missing_file.status_code == 422
        missing_body = missing_file.json()
        assert missing_body["success"] is False
        assert missing_body["message"] == "Request validation failed"
        assert missing_body["data"] is None
        assert missing_body["error"]["code"] == "VALIDATION_ERROR"
        assert isinstance(missing_body["error"]["details"], list)

        not_found = client.get("/does-not-exist")
        assert not_found.status_code == 404
        assert not_found.json() == {
            "success": False,
            "message": "Not Found",
            "data": None,
            "error": {"code": "NOT_FOUND", "details": None},
        }

        def _raise_timeout(*_args, **_kwargs):
            raise MediaTimeoutError("Video frame extraction timed out")

        monkeypatch.setattr(main_module, "extract_media_frames", _raise_timeout)
        timed_out = client.post(
            "/moderate",
            files={"file": ("clip.mp4", b"fake", "video/mp4")},
        )
        assert timed_out.status_code == 504
        assert timed_out.json() == {
            "success": False,
            "message": "Video frame extraction timed out",
            "data": None,
            "error": {"code": "MEDIA_TIMEOUT", "details": None},
        }

        app.state.detector = None
        not_ready = client.get("/health")
        assert not_ready.status_code == 503
        assert not_ready.json() == {
            "success": False,
            "message": "Model is not loaded",
            "data": None,
            "error": {"code": "MODEL_NOT_READY", "details": None},
        }
