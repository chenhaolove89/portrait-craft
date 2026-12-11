FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface

COPY cloud_worker/requirements.txt /app/cloud_worker/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/cloud_worker/requirements.txt

COPY cloud_worker /app/cloud_worker

EXPOSE 8765

# Pass PORTRAIT_CRAFT_CLOUD_TOKEN and optional CLOUD_WORKER_COMMERCIAL_ONLY=1 at runtime.
CMD ["python", "-m", "cloud_worker.server", "--host", "0.0.0.0", "--port", "8765"]
