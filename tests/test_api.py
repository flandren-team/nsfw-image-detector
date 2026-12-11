from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.detector import DetectionResult, ModerationScores
from app.main import create_app


class _FakeDetector:
    model_id = "hf_hub:Marqo/nsfw-image-detection-384"

    def predict_images(self, images: Sequence[Image.Image]) -> DetectionResult:
        return DetectionResult(
            scores=ModerationScores(nsfw=0.125, sfw=0.875),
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
        assert health.json()["status"] == "ok"

        resp = client.post(
            "/moderate",
            files={"file": ("test.png", _png_bytes(), "image/png")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["media_type"] == "image"
        assert body["frames_evaluated"] == 1
        assert body["scores"] == {"nsfw": 0.125, "sfw": 0.875}
        assert body["processing_ms"] >= 0.0


def test_moderate_error_responses() -> None:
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

        unsupported = client.post(
            "/moderate",
            files={"file": ("doc.txt", b"just plain text", "text/plain")},
        )
        assert unsupported.status_code == 415

        oversized = client.post(
            "/moderate",
            files={"file": ("big.bin", b"a" * (1024 * 1024 + 1), "application/octet-stream")},
        )
        assert oversized.status_code == 413
