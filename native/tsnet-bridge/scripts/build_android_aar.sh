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
  # Note: ./android already declares `package tsnetbridge`, so omitting -javapkg
  # produces Java class `tsnetbridge.Tsnetbridge` matching PortraitCraftAndroidBridge.kt.
  # Passing `-javapkg=tsnetbridge` would double-prefix it as `tsnetbridge.tsnetbridge.Tsnetbridge`.
  gomobile bind \
    -target=android/arm64 \
    -androidapi 24 \
    -ldflags="-s -w" \
    -o "${OUT_AAR}" \
    ./android
)

if [[ ! -s "${OUT_AAR}" ]]; then
  echo "Failed to produce ${OUT_AAR}" >&2
  exit 1
fi

echo "==> Verifying tsnetbridge/Tsnetbridge.class inside ${OUT_AAR}..."
if command -v python3 >/dev/null 2>&1; then
  python3 - "${OUT_AAR}" <<'PY'
import io
import sys
import zipfile

aar_path = sys.argv[1]
with zipfile.ZipFile(aar_path, "r") as aar:
    classes_jar = aar.read("classes.jar")
with zipfile.ZipFile(io.BytesIO(classes_jar), "r") as jar:
    entries = set(jar.namelist())
if "tsnetbridge/Tsnetbridge.class" not in entries:
    candidates = sorted(name for name in entries if "Tsnetbridge" in name)
    sys.stderr.write(
        f"ERROR: expected tsnetbridge/Tsnetbridge.class in {aar_path} classes.jar, found: {candidates}\n"
    )
    sys.exit(1)
PY
elif command -v unzip >/dev/null 2>&1 && command -v jar >/dev/null 2>&1; then
  if ! unzip -p "${OUT_AAR}" classes.jar | jar tf /dev/stdin | grep -qx 'tsnetbridge/Tsnetbridge.class'; then
    echo "ERROR: expected tsnetbridge/Tsnetbridge.class in ${OUT_AAR} classes.jar" >&2
    exit 1
  fi
elif command -v unzip >/dev/null 2>&1; then
  TMP_CLASSES_JAR="$(mktemp)"
  trap 'rm -f "${TMP_CLASSES_JAR}"' EXIT
  unzip -p "${OUT_AAR}" classes.jar > "${TMP_CLASSES_JAR}"
  if ! unzip -l "${TMP_CLASSES_JAR}" | awk '{print $NF}' | grep -qx 'tsnetbridge/Tsnetbridge.class'; then
    echo "ERROR: expected tsnetbridge/Tsnetbridge.class in ${OUT_AAR} classes.jar" >&2
    exit 1
  fi
  rm -f "${TMP_CLASSES_JAR}"
  trap - EXIT
else
  echo "ERROR: unable to inspect ${OUT_AAR} classes.jar (install python3 or unzip)" >&2
  exit 1
fi

ls -lh "${OUT_AAR}"
echo "==> Built ${OUT_AAR} successfully."
