# Optional BYO Google Cloud GPU Worker for Portrait Craft (NVIDIA L4 / T4 / A100)
# Build from repository root:
#   docker build -f deploy/gcp-gpu-worker/Dockerfile -t portrait-craft-gpu-worker .
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    PORTRAIT_CRAFT_COMMERCIAL_ONLY=1 \
    PORTRAIT_CRAFT_MODELS_DIR=/var/cache/portrait-craft/models

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3-pip \
    ca-certificates \
    curl \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --break-system-packages uv

WORKDIR /app
COPY backend/pyproject.toml backend/uv.lock backend/README.md /app/backend/
COPY backend/src /app/backend/src

WORKDIR /app/backend
RUN uv sync --frozen --no-dev && \
    uv pip uninstall --python .venv/bin/python onnxruntime && \
    uv pip install --python .venv/bin/python --no-cache-dir onnxruntime-gpu

RUN mkdir -p "${PORTRAIT_CRAFT_MODELS_DIR}"

EXPOSE 8080

# Runs the Bearer-token-authenticated /v1/* cloud GPU inference API.
# Set PORTRAIT_CRAFT_WORKER_TOKEN as a Cloud Run secret / environment variable.
CMD ["sh", "-c", "exec .venv/bin/uvicorn portrait_craft.api.cloud_worker:create_cloud_worker_app --factory --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]
