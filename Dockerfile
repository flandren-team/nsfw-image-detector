FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12.13 /uv /usr/local/bin/uv

COPY pyproject.toml ./
RUN uv venv /app/.venv \
    && uv pip install --no-cache --torch-backend=cpu -r pyproject.toml

ENV PATH="/app/.venv/bin:$PATH"

# Bake Marqo/nsfw-image-detection-384 weights into /app/model so container startup
# makes zero outbound network calls in internal networks.
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('Marqo/nsfw-image-detection-384', local_dir='/app/model', allow_patterns=['config.json', 'model.safetensors'])"

COPY app ./app

RUN useradd --create-home --shell /bin/sh appuser \
    && chown -R appuser:appuser /app

USER appuser

ENV MODEL_ID=local-dir:/app/model \
    LOCAL_FILES_ONLY=true \
    HF_HUB_OFFLINE=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
