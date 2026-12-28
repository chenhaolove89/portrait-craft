#!/usr/bin/env bash
# Build the opt-in Metal CLI separately from the application and from personal weights.
set -euo pipefail
test "$(uname -s)-$(uname -m)" = Darwin-arm64
cd "$(dirname "$0")/.."
lab="$PWD/backend/build/apple-lab"
src="$lab/sd-src"
build="$lab/sd-build"
dest="$lab/gguf/runtime/metal"
test "$(git -C "$src" rev-parse HEAD)" = '1f843098c1f25f432846aa7e4fc11011b53ff51c'
test "$(git -C "$src/ggml" rev-parse HEAD)" = '5db9ef67837ac4595b7d1470ef8070bf6c69b0f3'
cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DSD_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_NATIVE=OFF \
  -DSD_BUILD_SHARED_LIBS=OFF -DSD_BUILD_SHARED_GGML_LIB=OFF -DBUILD_SHARED_LIBS=OFF \
  -DSD_OPENSSL=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF
cmake --build "$build" --target sd-cli -j 3
mkdir -p "$dest/licenses"
install -m 755 "$build/bin/sd-cli" "$dest/sd-cli"
graph="seedvr2-3b-image-upscale.dgl"
cp "$src/dgl-templates/seedvr2/$graph" "$dest/$graph"
cp "$src/LICENSE" "$dest/licenses/stable-diffusion.cpp.txt"
cp "$src/ggml/LICENSE" "$dest/licenses/ggml.txt"
cp "$src/thirdparty/LICENSE.darts_clone.txt" "$dest/licenses/"
cp "$src/thirdparty/utf8proc/LICENSE.md" "$dest/licenses/utf8proc.txt"
cli="$dest/sd-cli"
codesign --force --sign - --timestamp=none "$cli"
codesign --verify --strict "$cli"
lipo "$cli" -verify_arch arm64
otool -L "$cli"
if otool -L "$cli" | tail -n +2 | grep -vE '^[[:space:]]+(/usr/lib/|/System/Library/)' ; then
  echo "Found an unbundled runtime dependency" >&2
  exit 1
fi
xcrun vtool -show-build "$cli" | tee "$lab/sd-arch.txt"
grep -Eq 'minos 14\.0(\.0)?$' "$lab/sd-arch.txt"
"$cli" --list-devices 2>&1 | tee "$lab/sd-devices.txt"
grep -Ei 'metal' "$lab/sd-devices.txt"
"$cli" --backend metal --params-backend disk --max-vram 6.00 --max-ram 2.00 \
  --mmap --vae-tiling --attn-type auto --list-devices
"$cli" -M dgl --script "$dest/$graph" --check --backend metal --params-backend disk \
  --max-vram 6.00 --max-ram 2.00 --mmap --vae-tiling --attn-type auto --dgl-arg factor=2
python3 - "$dest" <<'PY'
import hashlib
import json
import pathlib
import sys
sys.path.insert(0, 'backend/src/portrait_craft/ai_runtime')
from apple_cli import compatible_apple_cli
folder = pathlib.Path(sys.argv[1])
tool = folder / "sd-cli"
assert compatible_apple_cli(tool)
graph = folder / "seedvr2-3b-image-upscale.dgl"
graph_sha = hashlib.sha256(graph.read_bytes()).hexdigest()
assert graph_sha == "c176cfce7c3bbd954f16d33df1a160459c21e9efc2a6b243d2898f656781ae8d"
payload = {"platform": "macos-arm64", "min_macos": "14.0",
           "revision": "1f843098c1f25f432846aa7e4fc11011b53ff51c",
           "files": {"sd-cli": hashlib.sha256(tool.read_bytes()).hexdigest(), graph.name: graph_sha}}
print(payload)
(folder / "runtime_manifest.json").write_text(json.dumps(payload, indent=2) + "\n")
PY
tar -czf "$lab/portrait-sd-metal-arm64.tar.gz" -C "$lab/gguf" runtime
