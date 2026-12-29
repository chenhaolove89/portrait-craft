#!/usr/bin/env bash
# Internal Apple Silicon preview only. No Developer ID or notarization credentials.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root/apps/desktop"
test "$(uname -s)-$(uname -m)" = Darwin-arm64
version="$(node -p "require('./package.json').version")"
npx --no-install tauri build --bundles app --config src-tauri/tauri.sidecar.conf.json \
  --config src-tauri/tauri.mac-preview.conf.json
app="src-tauri/target/release/bundle/macos/Portrait Craft Preview.app"
test -d "$app"
mkdir -p "$app/Contents/Resources"
git rev-parse --verify HEAD > "$app/Contents/Resources/portrait-craft-revision.txt"
for binary in portrait-craft-backend portrait-craft-tsnet; do
  test -x "$app/Contents/MacOS/$binary"
  codesign --force --sign - --timestamp=none "$app/Contents/MacOS/$binary"
done
codesign --force --sign - --timestamp=none "$app"
codesign --verify --strict --deep --verbose=2 "$app"
uv run --project "$root/backend" --frozen --with pyinstaller python "$root/scripts/audit_mac_bundle.py" "$app"
out="$root/release-mac"
mkdir -p "$out"
stage="$(mktemp -d "${TMPDIR:-/tmp}/pc-preview.XXXXXX")"
ditto "$app" "$stage/Portrait Craft Preview.app"
ln -s /Applications "$stage/Applications"
install -m 755 "$root/scripts/check_mac_models.command" "$stage/Check AI Models.command"
install -m 644 "$root/docs/mac-preview-test.txt" "$stage/README.zh-CN.txt"
install -m 644 "$root/docs/mac-preview-test.txt" "$out/README.zh-CN.txt"
if [[ "${GITHUB_REF_NAME:-}" == "codex/mac-mlx-preview" || "${GITHUB_REF_NAME:-}" == "codex/mac-mlx-rc" || "${GITHUB_REF_NAME:-}" == "codex/mac-mlx-zoom" ]]; then
  version="$version-metal-$(git rev-parse --short=8 HEAD)"
fi
name="Portrait-Craft-Preview-${version}-arm64.dmg"
# Disk Arbitration can transiently reject creation on clean hosted runners.
# Each attempt uses a new path. Only verify and expose the completed image.
if [[ -e "$out/$name" ]]; then
  echo "Refusing to replace $name" >&2
  exit 1
fi
scratch="$(mktemp -d "${TMPDIR:-/tmp}/pc-image.XXXXXX")"
for attempt in 1 2 3; do
  image="$scratch/preview-$attempt.dmg"
  if hdiutil create -format UDZO -fs HFS+ -volname "Portrait Craft Preview" \
      -srcfolder "$stage" "$image" && hdiutil verify "$image"; then
    mv "$image" "$out/$name"
    break
  fi
  if [[ $attempt == 3 ]]; then
    echo "Failed to create a verified Apple disk image" >&2
    exit 1
  fi
  sleep "$((attempt * 5))"
done
cd "$out"
hdiutil verify "$name"
shasum -a 256 "$name" | tee SHA256SUMS.txt
