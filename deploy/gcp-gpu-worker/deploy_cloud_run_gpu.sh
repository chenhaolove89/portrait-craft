#!/usr/bin/env bash
set +x
set -euo pipefail

# Run from the repository root. Requires a pinned Secret Manager version.
# Cloud Run IAM is private by default. PUBLIC_INGRESS=1 opts into public routing
# for direct desktop use, still protected by the application's own Bearer token.

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
REGION="${REGION:-us-central1}"
SERVICE_NAME="${SERVICE_NAME:-portrait-craft-gpu}"
REPO_NAME="${REPO_NAME:-portrait-craft}"
SECRET="${WORKER_TOKEN_SECRET:?Set WORKER_TOKEN_SECRET to a Secret Manager secret name}"
VERSION="${WORKER_TOKEN_VERSION:?Pin WORKER_TOKEN_VERSION to a numeric version}"
COMMERCIAL_ONLY="${PORTRAIT_CRAFT_COMMERCIAL_ONLY:-1}"

if [[ ! "$SECRET" =~ ^[a-zA-Z0-9_-]+$ || ! "$VERSION" =~ ^[1-9][0-9]*$ ||
      ! "$COMMERCIAL_ONLY" =~ ^[01]$ || ! "$PROJECT_ID" =~ ^[a-z0-9-]+$ ||
      ! "$SERVICE_NAME" =~ ^[a-z0-9-]+$ || ! "$REGION" =~ ^[a-z0-9-]+$ ||
      ! "$REPO_NAME" =~ ^[a-z0-9_-]+$ ]]; then
  echo "Invalid deployment identifiers, secret version or license flag." >&2
  exit 2
fi
case "${PUBLIC_INGRESS:-0}" in
  0) access=--no-allow-unauthenticated ;;
  1) access=--allow-unauthenticated
     echo "Warning: public routing can incur GPU charges. Enforce edge quotas." >&2 ;;
  *) echo "PUBLIC_INGRESS must be 0 or 1." >&2; exit 2 ;;
esac

# Validate the exact bytes Cloud Run will mount. No token in argv, stdout or build context.
if ! gcloud secrets versions access "$VERSION" --secret="$SECRET" --project="$PROJECT_ID" \
    --format='get(payload.data)' | python3 -c '
import base64, sys
from backend.src.portrait_craft.core.service_auth import strong_token
try:
    value = base64.urlsafe_b64decode(sys.stdin.buffer.read(256).strip()).decode("ascii")
except ValueError:
    sys.exit(1)
sys.exit(0 if strong_token(value) else 1)
'; then
  echo "Cannot read a strong Worker token from the requested Secret Manager version." >&2
  exit 1
fi
unset PORTRAIT_CRAFT_WORKER_TOKEN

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
  --ignore-file=deploy/gcp-gpu-worker/gcloudignore \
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
  --invoker-iam-check "$access" \
  --set-secrets="PORTRAIT_CRAFT_WORKER_TOKEN=${SECRET}:${VERSION}" \
  --set-env-vars="PORTRAIT_CRAFT_COMMERCIAL_ONLY=${COMMERCIAL_ONLY}"

SERVICE_URL="$(gcloud run services describe "${SERVICE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --format='value(status.url)')"

echo "Cloud Run endpoint: ${SERVICE_URL}"
echo "Worker credential: Secret Manager ${SECRET} version ${VERSION}."
if [[ "$access" == --no-allow-unauthenticated ]]; then
  echo "Private IAM routing. Verify invoker bindings and supply a Google identity token via X-Serverless-Authorization."
fi
