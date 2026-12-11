from __future__ import annotations

import pytest
import torch
from PIL import Image

from app import detector as detector_module
from app.detector import NsfwDetector


class _StubModel(torch.nn.Module):
    def __init__(self, label_names: list[str], logits_sequence: list[list[float]]) -> None:
        super().__init__()
        self.pretrained_cfg = {"label_names": label_names}
        self._logits_sequence = logits_sequence

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        return torch.tensor(self._logits_sequence[: batch.shape[0]], dtype=torch.float32)


def _patch_timm(monkeypatch: pytest.MonkeyPatch, model: _StubModel) -> None:
    monkeypatch.setattr(detector_module.timm, "create_model", lambda *_a, **_kw: model)
    monkeypatch.setattr(detector_module.timm.data, "resolve_model_data_config", lambda _m: {})
    monkeypatch.setattr(
        detector_module.timm.data,
        "create_transform",
        lambda **_kw: (lambda img: torch.zeros((3, 384, 384), dtype=torch.float32)),
    )


def test_detector_respects_nsfw_first_label_order_and_worst_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Marqo/nsfw-image-detection-384 uses ["NSFW", "SFW"] (index 0 = NSFW, index 1 = SFW)
    stub = _StubModel(
        label_names=["NSFW", "SFW"],
        logits_sequence=[
            [-3.0, 3.0],  # frame 0: low NSFW
            [2.5, -2.5],  # frame 1: high NSFW (worst)
            [-1.0, 1.0],  # frame 2: low NSFW
        ],
    )
    _patch_timm(monkeypatch, stub)

    det = NsfwDetector()
    images = [Image.new("RGB", (64, 64)) for _ in range(3)]
    result = det.predict_images(images)

    assert result.frames_evaluated == 3
    assert result.scores.nsfw > 0.99
    assert result.scores.sfw < 0.01
    assert result.scores.nsfw + result.scores.sfw == pytest.approx(1.0, abs=1e-5)


def test_detector_handles_reversed_label_order(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = _StubModel(
        label_names=["SFW", "NSFW"],
        logits_sequence=[[-2.0, 2.0]],  # index 1 = NSFW is high
    )
    _patch_timm(monkeypatch, stub)

    det = NsfwDetector()
    result = det.predict_images([Image.new("RGB", (64, 64))])

    assert result.frames_evaluated == 1
    assert result.scores.nsfw > 0.98
    assert result.scores.sfw < 0.02
