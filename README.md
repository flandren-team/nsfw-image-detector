# NSFW Image Detector

Internal HTTP API for image, GIF, and video NSFW scoring using `Marqo/nsfw-image-detection-384`.

## Endpoints

### `GET /health`

```json
{
  "status": "ok",
  "model": "hf_hub:Marqo/nsfw-image-detection-384"
}
```

### `POST /moderate`

Upload a file as `multipart/form-data` (`file` field):

```bash
curl -X POST http://localhost:8000/moderate -F "file=@image.jpg"
```

Response:

```json
{
  "media_type": "image",
  "frames_evaluated": 1,
  "scores": {
    "nsfw": 0.01,
    "sfw": 0.99
  },
  "processing_ms": 45.2
}
```

- Images: evaluates the full image.
- Animated GIF/WebP & Video: samples 3 frames (`10%`, `50%`, `90%`) and returns the highest `nsfw` score.

## Run with Docker

```bash
docker build -t nsfw-image-detector .
docker run --rm -p 8000:8000 nsfw-image-detector
```

## Run Locally

```bash
uv sync
uv run uvicorn app.main:app --port 8000
```

Run tests:

```bash
uv run pytest
```
