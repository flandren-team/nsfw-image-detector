from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import huggingface_hub.constants
import timm
import torch
from PIL import Image


@dataclass(frozen=True, slots=True)
class ModerationScores:
    """NSFW/SFW probability scores."""

    nsfw: float
    sfw: float


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """Aggregated scoring result across one or more frames."""

    scores: ModerationScores
    frames_evaluated: int


class NsfwDetector:
    """Wrapper around Marqo/nsfw-image-detection-384 via timm."""

    def __init__(
        self,
        model_id: str = "hf_hub:Marqo/nsfw-image-detection-384",
        *,
        local_files_only: bool = False,
        torch_num_threads: int = 0,
    ) -> None:
        self.model_id = model_id
        if local_files_only:
            os.environ["HF_HUB_OFFLINE"] = "1"
            huggingface_hub.constants.HF_HUB_OFFLINE = True
        if torch_num_threads > 0:
            torch.set_num_threads(torch_num_threads)

        self.device = torch.device("cpu")
        self.model = timm.create_model(model_id, pretrained=True)
        self.model.eval()
        self.model.to(self.device)

        label_names = (self.model.pretrained_cfg or {}).get("label_names")
        if not label_names:
            raise RuntimeError(f"Model {model_id} is missing label_names in pretrained_cfg")

        normalized = [str(name).strip().lower() for name in label_names]
        if "nsfw" not in normalized or "sfw" not in normalized:
            raise RuntimeError(
                f"Expected 'NSFW' and 'SFW' in model label_names, got: {label_names}"
            )

        self.nsfw_index = normalized.index("nsfw")
        self.sfw_index = normalized.index("sfw")

        data_config = timm.data.resolve_model_data_config(self.model)
        self.transform = timm.data.create_transform(**data_config, is_training=False)

    def predict_images(self, images: Sequence[Image.Image]) -> DetectionResult:
        """Run batch inference on RGB PIL images and return worst-case NSFW scores."""
        if not images:
            raise ValueError("At least one image is required for inference")

        tensors = [self.transform(img) for img in images]
        batch = torch.stack(tensors, dim=0).to(self.device)

        with torch.inference_mode():
            logits = self.model(batch)
            probs = torch.softmax(logits, dim=-1).cpu()

        frame_scores = [
            ModerationScores(
                nsfw=float(row[self.nsfw_index].item()),
                sfw=float(row[self.sfw_index].item()),
            )
            for row in probs
        ]
        # Use the highest-NSFW frame as the overall score for multi-frame media.
        worst = max(frame_scores, key=lambda s: s.nsfw)
        return DetectionResult(scores=worst, frames_evaluated=len(frame_scores))
