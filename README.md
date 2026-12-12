# NSFW Image Detector

Internal HTTP API for image, animated GIF/WebP, and video NSFW scoring using `Marqo/nsfw-image-detection-384`.

## Interactive API Docs

Once the server is running, OpenAPI documentation is available at:

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`
- **OpenAPI JSON**: `http://localhost:8000/openapi.json`

## Response Format

All endpoints return a consistent JSON envelope:

**Success (`200`)**

```json
{
  "success": true,
  "message": "...",
  "data": {},
  "error": null
}
```

**Error (`4xx` / `5xx`)**

```json
{
  "success": false,
  "message": "Unsupported media format",
  "data": null,
  "error": {
    "code": "UNSUPPORTED_MEDIA",
    "details": null
  }
}
```

## Endpoints

### `GET /health`

Checks service availability and verifies the model is loaded.

```bash
curl http://localhost:8000/health
```

**Response (`200 OK`)**

```json
{
  "success": true,
  "message": "Service is healthy",
  "data": {
    "status": "ok",
    "model": "hf_hub:Marqo/nsfw-image-detection-384"
  },
  "error": null
}
```

---

### `POST /moderate`

Scores an uploaded media file and classifies it as `nsfw` or `sfw`.

#### Request Body (`multipart/form-data`)

| Field       | Type   | Required | Default          | Description |
| ----------- | ------ | -------- | ---------------- | ----------- |
| `file`      | file   | Yes      | —                | Static image, animated GIF/WebP, or video (`.mp4`, `.m4v`, `.mov`, `.webm`, `.mkv`, `.avi`, `.flv`, `.ogv`, `.ts`). |
| `threshold` | float  | No       | `NSFW_THRESHOLD` (`0.5`) | Custom NSFW threshold in `[0.0, 1.0]`. Marks `is_nsfw: true` when `scores.nsfw >= threshold`. |

#### Examples

Default server threshold:

```bash
curl -X POST http://localhost:8000/moderate \
  -F "file=@image.jpg"
```

Custom per-request threshold:

```bash
curl -X POST http://localhost:8000/moderate \
  -F "file=@image.jpg" \
  -F "threshold=0.7"
```

#### Response (`200 OK`)

```json
{
  "success": true,
  "message": "Media moderated successfully",
  "data": {
    "label": "sfw",
    "is_nsfw": false,
    "threshold": 0.5,
    "media_type": "image",
    "frames_evaluated": 1,
    "scores": {
      "nsfw": 0.012345,
      "sfw": 0.987655
    },
    "processing_ms": 45.2
  },
  "error": null
}
```

#### Response Fields (`data`)

| Field              | Type   | Description |
| ------------------ | ------ | ----------- |
| `label`            | string | `"nsfw"` or `"sfw"` based on `scores.nsfw >= threshold`. |
| `is_nsfw`          | bool   | `true` if flagged as NSFW, otherwise `false`. |
| `threshold`        | float  | Effective threshold applied to the request. |
| `media_type`       | string | `"image"`, `"animated_image"`, or `"video"`. |
| `frames_evaluated` | int    | Number of frames scored (`1` for static images; up to 3 sampled at `10%`, `50%`, `90%` for animated images/videos). |
| `scores.nsfw`      | float  | Highest NSFW probability (`0.0`–`1.0`) across evaluated frames. |
| `scores.sfw`       | float  | Corresponding SFW probability (`0.0`–`1.0`). |
| `processing_ms`    | float  | Total server-side processing time in milliseconds. |

## Error Codes

| HTTP Status | `error.code`        | Meaning |
| ----------- | ------------------- | ------- |
| `400`       | `INVALID_MEDIA`     | Empty file or corrupted/unreadable media container. |
| `404`       | `NOT_FOUND`         | Route does not exist. |
| `413`       | `PAYLOAD_TOO_LARGE` | File exceeds `MAX_FILE_SIZE_MB` (default `25` MB). |
| `415`       | `UNSUPPORTED_MEDIA` | Unsupported file type or non-media payload. |
| `422`       | `VALIDATION_ERROR`  | Missing `file` or invalid `threshold` (must be in `[0.0, 1.0]`). |
| `500`       | `INTERNAL_ERROR`    | Unexpected server error. |
| `503`       | `MODEL_NOT_READY`   | Model has not finished loading or is unavailable. |
| `504`       | `MEDIA_TIMEOUT`     | Video probing or frame extraction exceeded `FFMPEG_TIMEOUT_SECONDS`. |

## Configuration

Settings can be configured via environment variables or `.env` (see [`.env.example`](.env.example)):

| Variable                    | Default                              | Description |
| --------------------------- | ------------------------------------ | ----------- |
| `MODEL_ID`                  | `hf_hub:Marqo/nsfw-image-detection-384` | Model identifier loaded via `timm`. |
| `LOCAL_FILES_ONLY`          | `false`                              | Disable Hugging Face Hub network access and load from local cache only. |
| `MAX_FILE_SIZE_MB`          | `25`                                 | Maximum upload size in MB. |
| `MAX_IMAGE_PIXELS`          | `25000000`                           | Maximum decoded image pixels (Pillow limit). |
| `SAMPLE_POSITIONS`          | `[0.1,0.5,0.9]`                      | Normalized frame positions sampled for animated images and videos. |
| `FFMPEG_TIMEOUT_SECONDS`    | `15.0`                               | Timeout for `ffprobe`/`ffmpeg` video processing. |
| `MAX_CONCURRENT_INFERENCES` | `4`                                  | Maximum concurrent media decoding/inference requests. |
| `TORCH_NUM_THREADS`         | `0`                                  | PyTorch CPU thread count (`0` keeps PyTorch default). |
| `NSFW_THRESHOLD`            | `0.5`                                | Default NSFW threshold when `threshold` is omitted in `/moderate`. |
| `LOG_LEVEL`                 | `INFO`                               | Application log level. |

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
