# NSFW Media Moderation API

Internal HTTP scoring API for image, animated GIF/WebP, and video moderation using [`Marqo/nsfw-image-detection-384`](https://huggingface.co/Marqo/nsfw-image-detection-384).

## Features

- **Stateless scoring only**: returns `nsfw` and `sfw` probabilities directly so your bot owns all threshold/policy decisions.
- **Lightweight multi-frame sampling**: static images run 1 inference pass; animated GIF/WebP and videos sample 3 points (`10%`, `50%`, `90%`) via Pillow `seek()` or `ffmpeg` fast-seek and return the worst-case frame score.
- **No external runtime dependencies**: model weights are baked into the Docker image at build time (`LOCAL_FILES_ONLY=true`).
- **Basic resource guards**: streaming upload size limit (`MAX_FILE_SIZE_MB`), Pillow decompression bomb cap (`MAX_IMAGE_PIXELS`), `ffmpeg` timeout, and bounded inference concurrency (`MAX_CONCURRENT_INFERENCES`).

## Endpoints

### `GET /health`

```json
{
  "status": "ok",
  "model": "hf_hub:Marqo/nsfw-image-detection-384"
}
```

### `POST /moderate`

Send media as `multipart/form-data` with field `file`:

```bash
curl -X POST http://localhost:8000/moderate -F "file=@sample.jpg"
```

Response:

```json
{
  "media_type": "image",
  "frames_evaluated": 1,
  "scores": {
    "nsfw": 0.004215,
    "sfw": 0.995785
  },
  "processing_ms": 48.12
}
```

## Local Development

```bash
uv sync
uv run uvicorn app.main:app --reload --port 8000
```

Run tests:

```bash
uv run pytest
```

## Container Usage

```bash
docker build -t nsfw-image-detector .
docker run --rm -p 8000:8000 nsfw-image-detector
```
