#!/usr/bin/env bash
set -euo pipefail

# Build standalone macOS (Apple Silicon / Intel) offline DMG installer with bundled Python sidecar.
# Mirrors scripts/build_offline_installer.ps1 for macOS hosts and GitHub Actions macos-latest.

SIDECAR_ONLY=0
SKIP_SELF_TEST=0
TARGET_TRIPLE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sidecar-only)
      SIDECAR_ONLY=1
      shift
      ;;
    --skip-self-test)
      SKIP_SELF_TEST=1
      shift
      ;;
    --target-triple)
      TARGET_TRIPLE="${2:-}"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BACKEND_DIR="${REPO_ROOT}/backend"
DESKTOP_DIR="${REPO_ROOT}/apps/desktop"
TAURI_BINARIES_DIR="${DESKTOP_DIR}/src-tauri/binaries"
SPEC_PATH="${BACKEND_DIR}/portrait_craft_sidecar.spec"


if [[ -z "${TARGET_TRIPLE}" ]]; then
  TARGET_TRIPLE="$(rustc -vV | awk '/^host:/ {print $2}')"
  if [[ -z "${TARGET_TRIPLE}" ]]; then
    echo "Could not parse host target triple from rustc -vV." >&2
    exit 1
  fi
fi

BINARY_BASE_NAME="portrait-craft-backend-${TARGET_TRIPLE}"
TARGET_BINARY_PATH="${TAURI_BINARIES_DIR}/${BINARY_BASE_NAME}"

echo "==> Target triple: ${TARGET_TRIPLE}"
echo "==> Ensuring Apache-2.0 MediaPipe foundation models are bundled..."

FOUNDATION_MODELS_DIR="${BACKEND_DIR}/src/portrait_craft/models"
mkdir -p "${FOUNDATION_MODELS_DIR}"

verify_or_download() {
  local name="$1"
  local url="$2"
  local expected_sha="$3"
  local dest="${FOUNDATION_MODELS_DIR}/${name}"

  if [[ -f "${dest}" ]]; then
    local existing_sha
    existing_sha="$(shasum -a 256 "${dest}" | awk '{print tolower($1)}')"
    if [[ "${existing_sha}" == "${expected_sha}" ]]; then
      echo "    [OK] ${name} verified."
      return 0
    fi
  fi

  echo "    Downloading ${name} from Google MediaPipe CDN..."
  local part="${dest}.part"
  curl -fsSL --retry 3 --retry-delay 2 -o "${part}" "${url}"
  local actual_sha
  actual_sha="$(shasum -a 256 "${part}" | awk '{print tolower($1)}')"
  if [[ "${actual_sha}" != "${expected_sha}" ]]; then
    rm -f "${part}"
    echo "SHA-256 mismatch for ${name}: expected ${expected_sha}, got ${actual_sha}" >&2
    exit 1
  fi
  mv -f "${part}" "${dest}"
  echo "    [OK] ${name} downloaded and verified."
}

verify_or_download \
  "pose_landmarker_full.task" \
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task" \
  "4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad"

verify_or_download \
  "selfie_multiclass_256x256.tflite" \
  "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite" \
  "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"

verify_or_download \
  "face_landmarker.task" \
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task" \
  "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"

verify_or_download \
  "hand_landmarker.task" \
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" \
  "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"

verify_or_download \
  "hair_segmenter.tflite" \
  "https://storage.googleapis.com/mediapipe-models/image_segmenter/hair_segmenter/float32/latest/hair_segmenter.tflite" \
  "2628cf3ce5f695f604cbea2841e00befcaa3624bf80caf3664bef2656d59bf84"

echo "==> Building standalone Python sidecar binary via PyInstaller..."
mkdir -p "${TAURI_BINARIES_DIR}"
if [[ "${TARGET_TRIPLE}" == "aarch64-apple-darwin" ]]; then
  bash "${REPO_ROOT}/native/apple-metal/build.sh"
fi

TELEMETRY_DEFAULTS_PATH="${BACKEND_DIR}/src/portrait_craft/core/telemetry_defaults.json"
PREPARE_TELEMETRY_SCRIPT="${REPO_ROOT}/scripts/prepare_telemetry_defaults.py"
TELEMETRY_INJECTED_BY_BUILD=0

cleanup_telemetry_defaults() {
  if [[ "${TELEMETRY_INJECTED_BY_BUILD}" -eq 1 ]]; then
    rm -f "${TELEMETRY_DEFAULTS_PATH}"
    TELEMETRY_INJECTED_BY_BUILD=0
  fi
}
trap cleanup_telemetry_defaults EXIT

if [[ -n "${PORTRAIT_CRAFT_TELEMETRY_KEY:-}" ]]; then
  (
    cd "${BACKEND_DIR}"
    uv run python "${PREPARE_TELEMETRY_SCRIPT}" --output "${TELEMETRY_DEFAULTS_PATH}"
  )
  if [[ -f "${TELEMETRY_DEFAULTS_PATH}" ]]; then
    TELEMETRY_INJECTED_BY_BUILD=1
  fi
fi

(
  cd "${BACKEND_DIR}"
  PORTRAIT_CRAFT_SIDECAR_NAME="${BINARY_BASE_NAME}" \
    uv run --with pyinstaller pyinstaller \
      --noconfirm \
      --clean \
      --distpath "${TAURI_BINARIES_DIR}" \
      "${SPEC_PATH}"
)
EXPECT_TELEMETRY_CONFIGURED="${TELEMETRY_INJECTED_BY_BUILD}"
cleanup_telemetry_defaults
trap - EXIT

if [[ ! -f "${TARGET_BINARY_PATH}" ]]; then
  echo "Expected sidecar binary not found at: ${TARGET_BINARY_PATH}" >&2
  exit 1
fi

chmod +x "${TARGET_BINARY_PATH}"
echo "==> Sidecar built: ${TARGET_BINARY_PATH}"

if [[ "${SKIP_SELF_TEST}" -eq 0 ]]; then
  echo "==> Running sidecar --self-test smoke verification..."
  TMP_DATA_DIR="$(mktemp -d "${TMPDIR:-/tmp}/portrait-craft-sidecar-selftest.XXXXXX")"
  trap 'cleanup_telemetry_defaults; rm -rf "${TMP_DATA_DIR}"' EXIT
  SELF_TEST_JSON="$(env -u PORTRAIT_CRAFT_TELEMETRY_URL -u PORTRAIT_CRAFT_TELEMETRY_KEY "${TARGET_BINARY_PATH}" --self-test --data-dir "${TMP_DATA_DIR}")"
  echo "${SELF_TEST_JSON}"
  if [[ "${EXPECT_TELEMETRY_CONFIGURED}" -eq 1 ]]; then
    if ! printf '%s' "${SELF_TEST_JSON}" | grep -q '"telemetry_configured": true'; then
      echo "Sidecar self-test failed: bundled telemetry_defaults.json was not loaded." >&2
      exit 1
    fi
  fi
  rm -rf "${TMP_DATA_DIR}"
  trap cleanup_telemetry_defaults EXIT
  echo "==> Sidecar --self-test passed."
fi

echo "==> Building embedded Tailscale (tsnet) sidecar binary via Go..."
TSNET_BRIDGE_DIR="${REPO_ROOT}/native/tsnet-bridge"
TSNET_TARGET_PATH="${TAURI_BINARIES_DIR}/portrait-craft-tsnet-${TARGET_TRIPLE}"
(
  cd "${TSNET_BRIDGE_DIR}"
  go build -trimpath -ldflags="-s -w" -o "${TSNET_TARGET_PATH}" ./cmd/portrait-craft-tsnet
)
if [[ ! -f "${TSNET_TARGET_PATH}" ]]; then
  echo "Expected tsnet sidecar binary not found at: ${TSNET_TARGET_PATH}" >&2
  exit 1
fi
chmod +x "${TSNET_TARGET_PATH}"
echo "==> Embedded Tailscale sidecar built: ${TSNET_TARGET_PATH}"

if [[ "${SKIP_SELF_TEST}" -eq 0 ]]; then
  echo "==> Running tsnet sidecar --self-test smoke verification..."
  "${TSNET_TARGET_PATH}" --self-test
  echo "==> tsnet sidecar --self-test passed."
fi

if [[ "${SIDECAR_ONLY}" -eq 1 ]]; then
  echo "==> --sidecar-only specified; skipping Tauri desktop DMG build."
  exit 0
fi

echo "==> Building Tauri macOS DMG installer with bundled externalBin sidecar..."
(
  cd "${DESKTOP_DIR}"
  npx tauri build --config src-tauri/tauri.sidecar.conf.json --bundles dmg
)

echo "==> macOS offline installer build completed successfully!"
