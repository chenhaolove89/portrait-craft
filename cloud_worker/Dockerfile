FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface

COPY cloud_worker/requirements.txt /app/cloud_worker/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/cloud_worker/requirements.txt

COPY backend/src/portrait_craft/core/service_auth.py /app/backend/src/portrait_craft/core/service_auth.py
COPY cloud_worker /app/cloud_worker

EXPOSE 8765

# Pass PORTRAIT_CRAFT_CLOUD_TOKEN and optional PORTRAIT_CRAFT_COMMERCIAL_ONLY=0 at runtime.
CMD ["python", "-m", "cloud_worker.server", "--host", "0.0.0.0", "--port", "8765"]
