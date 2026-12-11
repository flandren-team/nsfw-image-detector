from __future__ import annotations

import shutil
import subprocess
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from app.media import (
    InvalidMediaError,
    UnsupportedMediaError,
    extract_media_frames,
    sample_frame_indices,
    sample_timestamps,
)


def _make_jpeg_bytes(size: tuple[int, int] = (800, 600), orientation: int | None = None) -> bytes:
    img = Image.new("RGB", size, color=(120, 180, 90))
    buf = BytesIO()
    if orientation is not None:
        exif = img.getexif()
        exif[0x0112] = orientation
        img.save(buf, format="JPEG", exif=exif.tobytes())
    else:
        img.save(buf, format="JPEG")
    return buf.getvalue()


def _make_animated_gif_bytes(frame_count: int = 10) -> bytes:
    frames = [
        Image.new("RGB", (64, 64), color=(i * 20 % 255, 50, 100))
        for i in range(frame_count)
    ]
    buf = BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
    )
    return buf.getvalue()


def test_sample_frame_indices_edge_cases() -> None:
    assert sample_frame_indices(1, (0.1, 0.5, 0.9)) == [0]
    assert sample_frame_indices(2, (0.1, 0.5, 0.9)) == [0, 1]
    assert sample_frame_indices(10, (0.1, 0.5, 0.9)) == [1, 4, 8]


def test_sample_timestamps_edge_cases() -> None:
    assert sample_timestamps(None, (0.1, 0.5, 0.9)) == [0.0]
    assert sample_timestamps(0.2, (0.1, 0.5, 0.9)) == [0.0]
    assert sample_timestamps(10.0, (0.1, 0.5, 0.9)) == [1.0, 5.0, 9.0]


def test_extract_static_jpeg_and_exif_transpose() -> None:
    # Orientation 6 rotates 90 degrees CW, flipping 800x600 -> 600x800 (or draft scaled).
    data = _make_jpeg_bytes(size=(800, 600), orientation=6)
    extracted = extract_media_frames(data, filename="photo.jpg", content_type="image/jpeg")
    assert extracted.media_type == "image"
    assert len(extracted.frames) == 1
    assert extracted.frames[0].mode == "RGB"
    assert extracted.frames[0].height > extracted.frames[0].width


def test_extract_animated_gif_samples_three_frames() -> None:
    data = _make_animated_gif_bytes(frame_count=10)
    extracted = extract_media_frames(data, filename="anim.gif", content_type="image/gif")
    assert extracted.media_type == "animated_image"
    assert len(extracted.frames) == 3
    assert all(frame.mode == "RGB" for frame in extracted.frames)


def test_extract_empty_and_unsupported_media() -> None:
    with pytest.raises(InvalidMediaError):
        extract_media_frames(b"")

    with pytest.raises(UnsupportedMediaError):
        extract_media_frames(b"not an image or video", filename="notes.txt", content_type="text/plain")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_extract_video_samples_three_frames(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.mp4"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=2:size=320x240:rate=10",
            "-pix_fmt",
            "yuv420p",
            str(video_path),
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode()

    extracted = extract_media_frames(
        video_path.read_bytes(),
        filename="sample.mp4",
        content_type="video/mp4",
    )
    assert extracted.media_type == "video"
    assert len(extracted.frames) == 3
    assert all(frame.mode == "RGB" for frame in extracted.frames)
