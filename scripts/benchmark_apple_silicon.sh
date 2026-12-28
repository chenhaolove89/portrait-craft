#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "需要原生运行的 Apple Silicon Mac。CPU 基线可单独使用 --cpu-only。" >&2
  exit 2
fi
bash "$root/native/apple-metal/build.sh"
uv run --project "$root/backend" --frozen --no-dev python \
  -m portrait_craft.ai_runtime.apple_benchmark \
  --output "$root/backend/build/apple-metal/benchmark.json" "$@"
