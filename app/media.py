from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Literal

from PIL import Image, ImageOps, UnidentifiedImageError

MediaType = Literal["image", "animated_image", "video"]

VIDEO_EXTENSIONS = {".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi", ".flv", ".ogv", ".ts"}


class MediaError(Exception):
    """Base exception for media parsing and validation failures."""


class PayloadTooLargeError(MediaError):
    """Raised when uploaded payload exceeds configured size limits."""


class UnsupportedMediaError(MediaError):
    """Raised when the uploaded payload is not a supported image or video."""


class InvalidMediaError(MediaError):
    """Raised when a supported media container cannot be decoded."""


class MediaTimeoutError(MediaError):
    """Raised when video probing or frame extraction times out."""


@dataclass(frozen=True, slots=True)
class ExtractedMedia:
    """Decoded RGB frames ready for model inference."""

    media_type: MediaType
    frames: list[Image.Image]


def configure_pillow(max_image_pixels: int) -> None:
    """Configure Pillow decompression bomb threshold."""
    Image.MAX_IMAGE_PIXELS = max_image_pixels


def sample_frame_indices(n_frames: int, positions: Sequence[float]) -> list[int]:
    """Map normalized [0..1] positions to unique, ordered frame indices."""
    if n_frames <= 1:
        return [0]

    indices = [
        min(n_frames - 1, max(0, round(pos * (n_frames - 1))))
        for pos in positions
    ]
    return list(dict.fromkeys(indices))


def sample_timestamps(duration: float | None, positions: Sequence[float]) -> list[float]:
    """Compute unique seek timestamps in seconds for a video duration."""
    if duration is None or duration <= 0.0:
        return [0.0]
    if duration < 0.3:
        return [0.0]

    safe_end = max(0.0, duration - 0.05)
    timestamps = [
        round(min(max(0.0, pos * duration), safe_end), 3)
        for pos in positions
    ]
    return list(dict.fromkeys(timestamps))


def _looks_like_video(
    data: bytes,
    filename: str | None,
    content_type: str | None,
) -> bool:
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return True
    if data.startswith(b"\x1a\x45\xdf\xa3"):  # EBML: WebM / MKV
        return True
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"AVI ":
        return True
    if data.startswith((b"FLV", b"OggS")):
        return True
    if content_type and content_type.split(";")[0].strip().lower().startswith("video/"):
        return True
    if filename and Path(filename).suffix.lower() in VIDEO_EXTENSIONS:
        return True
    return False


def _extract_image_frames(
    data: bytes,
    sample_positions: Sequence[float],
) -> ExtractedMedia:
    try:
        with Image.open(BytesIO(data)) as img:
            is_animated = bool(getattr(img, "is_animated", False))
            n_frames = int(getattr(img, "n_frames", 1))

            if is_animated and n_frames > 1:
                target_indices = sample_frame_indices(n_frames, sample_positions)
                target_set = set(target_indices)
                frames: list[Image.Image] = []
                for idx in range(target_indices[-1] + 1):
                    img.seek(idx)
                    if idx in target_set:
                        frames.append(ImageOps.exif_transpose(img).convert("RGB"))
                if not frames:
                    raise InvalidMediaError("No frames could be extracted from animated image")
                return ExtractedMedia(media_type="animated_image", frames=frames)

            if img.format == "JPEG":
                # Enable fast libjpeg IDCT downscaling on large JPEGs before resize.
                img.draft("RGB", (384, 384))
            frame = ImageOps.exif_transpose(img).convert("RGB")
            return ExtractedMedia(media_type="image", frames=[frame])
    except Image.DecompressionBombError as exc:
        raise PayloadTooLargeError("Image pixel dimensions exceed safety limit") from exc
    except UnidentifiedImageError:
        raise
    except MediaError:
        raise
    except Exception as exc:
        raise InvalidMediaError("Failed to decode image") from exc


def _probe_video_duration(video_path: Path, timeout: float) -> float | None:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaTimeoutError("Video duration probe timed out") from exc
    except FileNotFoundError as exc:
        raise RuntimeError("ffprobe binary not found in container/host PATH") from exc

    if proc.returncode != 0:
        raise InvalidMediaError("Failed to probe video container")

    raw = proc.stdout.strip()
    if not raw or raw == "N/A":
        return None
    try:
        value = float(raw)
        return value if value > 0.0 else None
    except ValueError:
        return None


def _extract_single_video_frame(
    video_path: Path,
    timestamp: float,
    timeout: float,
) -> Image.Image | None:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{timestamp:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "bmp",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaTimeoutError("Video frame extraction timed out") from exc
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg binary not found in container/host PATH") from exc

    if proc.returncode != 0 or not proc.stdout:
        return None

    try:
        with Image.open(BytesIO(proc.stdout)) as frame:
            return frame.convert("RGB")
    except Exception:
        return None


def _extract_video_frames(
    data: bytes,
    filename: str | None,
    sample_positions: Sequence[float],
    ffmpeg_timeout_seconds: float,
) -> ExtractedMedia:
    suffix = Path(filename).suffix.lower() if filename else ".mp4"
    if suffix not in VIDEO_EXTENSIONS:
        suffix = ".mp4"

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)

        duration = _probe_video_duration(tmp_path, timeout=ffmpeg_timeout_seconds)
        timestamps = sample_timestamps(duration, sample_positions)

        frames: list[Image.Image] = []
        for ts in timestamps:
            frame = _extract_single_video_frame(tmp_path, ts, timeout=ffmpeg_timeout_seconds)
            if frame is not None:
                frames.append(frame)

        if not frames and timestamps != [0.0]:
            fallback = _extract_single_video_frame(tmp_path, 0.0, timeout=ffmpeg_timeout_seconds)
            if fallback is not None:
                frames.append(fallback)

        if not frames:
            raise InvalidMediaError("No video frames could be decoded")

        return ExtractedMedia(media_type="video", frames=frames)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def extract_media_frames(
    data: bytes,
    *,
    filename: str | None = None,
    content_type: str | None = None,
    sample_positions: Sequence[float] = (0.1, 0.5, 0.9),
    ffmpeg_timeout_seconds: float = 15.0,
) -> ExtractedMedia:
    """Decode an uploaded image, animated image, or video into RGB frames."""
    if not data:
        raise InvalidMediaError("Uploaded file is empty")

    try:
        return _extract_image_frames(data, sample_positions)
    except UnidentifiedImageError:
        if not _looks_like_video(data, filename, content_type):
            raise UnsupportedMediaError("Unsupported media format")
        return _extract_video_frames(
            data,
            filename=filename,
            sample_positions=sample_positions,
            ffmpeg_timeout_seconds=ffmpeg_timeout_seconds,
        )
