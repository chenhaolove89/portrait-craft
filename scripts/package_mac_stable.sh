#!/usr/bin/env bash
# Apple Silicon personal edition, stable releases only. No Developer ID or notarization credentials.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root/apps/desktop"
test "$(uname -s)-$(uname -m)" = Darwin-arm64
version="$(node -p "require('./package.json').version")"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
VITE_BACKEND_MODE=local_sidecar npx --no-install tauri build --bundles app \
  --config src-tauri/tauri.sidecar.conf.json \
  --config src-tauri/tauri.mac-stable.conf.json
app="src-tauri/target/release/bundle/macos/Portrait Craft Personal.app"
test -d "$app"
for binary in portrait-craft-backend portrait-craft-tsnet; do
  test -x "$app/Contents/MacOS/$binary"
  codesign --force --sign - --timestamp=none "$app/Contents/MacOS/$binary"
done
codesign --force --sign - --timestamp=none "$app"
codesign --verify --strict --deep --verbose=2 "$app"
uv run --project "$root/backend" --frozen --with pyinstaller python "$root/scripts/audit_mac_bundle.py" "$app"
out="$root/release-mac"
mkdir -p "$out"
stage="$(mktemp -d "${TMPDIR:-/tmp}/pc-stable.XXXXXX")"
ditto "$app" "$stage/Portrait Craft Personal.app"
ln -s /Applications "$stage/Applications"
name="Portrait-Craft-Personal-${version}-arm64.dmg"
hdiutil create -quiet -format UDZO -fs HFS+ -volname "Portrait Craft Personal" \
    -srcfolder "$stage" "$out/$name"
cd "$out"
hdiutil verify "$name"
shasum -a 256 "$name" | tee SHA256SUMS_macOS.txt
