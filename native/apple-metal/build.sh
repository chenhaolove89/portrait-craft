#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="$here/../../backend/build/apple-metal"
mkdir -p "$out"
xcrun --sdk macosx clang++ -std=c++17 -arch arm64 -mmacosx-version-min=14.0 -fobjc-arc \
  -fblocks -O3 -dynamiclib "$here/portrait_metal.mm" -framework Foundation -framework Metal \
  -install_name @rpath/libPortraitCraftMetal.dylib -o "$out/libPortraitCraftMetal.dylib"
