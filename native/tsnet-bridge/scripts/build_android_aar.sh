#!/usr/bin/env bash
set -euo pipefail

# Build portrait_tsnet.aar (arm64-v8a) via gomobile bind for Portrait Craft Mobile.
# Outputs to apps/mobile/android-bridge/libs/portrait_tsnet.aar so
# apps/mobile/scripts/prepare_android_project.mjs automatically bundles it into Gradle.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BRIDGE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${BRIDGE_DIR}/../.." && pwd)"
OUT_DIR="${REPO_ROOT}/apps/mobile/android-bridge/libs"
OUT_AAR="${OUT_DIR}/portrait_tsnet.aar"

mkdir -p "${OUT_DIR}"

export PATH="$(go env GOPATH)/bin:${PATH}"

if ! command -v gomobile >/dev/null 2>&1; then
  echo "==> Installing golang.org/x/mobile/cmd/gomobile..."
  go install golang.org/x/mobile/cmd/gomobile@latest
  go install golang.org/x/mobile/cmd/gobind@latest
fi

echo "==> Initializing gomobile toolchain..."
gomobile init

echo "==> Building portrait_tsnet.aar (android/arm64, API 24+)..."
(
  cd "${BRIDGE_DIR}"
  # Ensure golang.org/x/mobile/bind is present in module graph during bind
  go get golang.org/x/mobile/bind >/dev/null 2>&1 || true
  gomobile bind \
    -target=android/arm64 \
    -androidapi 24 \
    -javapkg=tsnetbridge \
    -ldflags="-s -w" \
    -o "${OUT_AAR}" \
    ./android
)

if [[ ! -s "${OUT_AAR}" ]]; then
  echo "Failed to produce ${OUT_AAR}" >&2
  exit 1
fi

ls -lh "${OUT_AAR}"
echo "==> Built ${OUT_AAR} successfully."
