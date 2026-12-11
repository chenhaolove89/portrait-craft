#!/usr/bin/env bash
set -euo pipefail

# One-command deployment of your private Portrait Craft GPU Worker to Google Cloud Run (NVIDIA L4).
# Scales to zero when idle ($0 compute when not retouching).
#
# Usage:
#   PROJECT_ID=my-gcp-project REGION=us-central1 ./deploy/gcp-gpu-worker/deploy_cloud_run_gpu.sh

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
REGION="${REGION:-us-central1}"
SERVICE_NAME="${SERVICE_NAME:-portrait-craft-gpu}"
REPO_NAME="${REPO_NAME:-portrait-craft}"
WORKER_TOKEN="${PORTRAIT_CRAFT_WORKER_TOKEN:-$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')}"

if [[ -z "${PROJECT_ID}" ]]; then
  echo "Error: Set PROJECT_ID or run 'gcloud config set project <PROJECT_ID>' first." >&2
  exit 1
fi

IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/${SERVICE_NAME}:latest"

echo "==> Ensuring Artifact Registry repository (${REPO_NAME}) exists in ${REGION}..."
gcloud artifacts repositories describe "${REPO_NAME}" \
  --project="${PROJECT_ID}" \
  --location="${REGION}" >/dev/null 2>&1 || \
gcloud artifacts repositories create "${REPO_NAME}" \
  --project="${PROJECT_ID}" \
  --repository-format=docker \
  --location="${REGION}" \
  --description="Portrait Craft private BYO GPU worker images"

echo "==> Building GPU container image via Cloud Build: ${IMAGE_URI}"
gcloud builds submit \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --config=- . <<EOF
steps:
  - name: 'gcr.io/cloud-builders/docker'
    args: ['build', '-f', 'deploy/gcp-gpu-worker/Dockerfile', '-t', '${IMAGE_URI}', '.']
images:
  - '${IMAGE_URI}'
EOF

echo "==> Deploying to Google Cloud Run with 1x NVIDIA L4 GPU (scales to 0 when idle)..."
gcloud run deploy "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --image="${IMAGE_URI}" \
  --gpu=1 \
  --gpu-type=nvidia-l4 \
  --cpu=4 \
  --memory=16Gi \
  --min-instances=0 \
  --max-instances=1 \
  --concurrency=2 \
  --timeout=300 \
  --no-cpu-throttling \
  --allow-unauthenticated \
  --set-env-vars="PORTRAIT_CRAFT_WORKER_TOKEN=${WORKER_TOKEN},PORTRAIT_CRAFT_COMMERCIAL_ONLY=${PORTRAIT_CRAFT_COMMERCIAL_ONLY:-1}"

SERVICE_URL="$(gcloud run services describe "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --format='value(status.url)')"

echo ""
echo "================================================================="
echo " Portrait Craft 私有 Google Cloud L4 GPU 节点部署成功！"
echo "-----------------------------------------------------------------"
echo " 服务地址 (Endpoint URL): ${SERVICE_URL}"
echo " 访问密钥 (Bearer Token): ${WORKER_TOKEN}"
echo "-----------------------------------------------------------------"
echo " 打开 Portrait Craft 桌面端 -> AI 模型中心 -> 可选自带云算力："
echo "   1. 选择「Google Cloud Run L4」"
echo "   2. 粘贴上方 URL 与 Bearer Token"
echo "   3. 点击「测试连通性」并按需开启（不用时随时关闭回到纯本地模式）"
echo "================================================================="
