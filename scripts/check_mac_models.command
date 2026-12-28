#!/bin/bash
# Finder launcher for the preview's offline checks. It only uses the bundled sample.
set -eu
cd "$(dirname "$0")"
if [ "$(uname -s)-$(uname -m)" != Darwin-arm64 ]; then
  echo "需要使用 M 系列 Mac，以原生模式打开终端。"
  exit 2
fi

app="${PC_TEST_APP:-/Applications/Portrait Craft Preview.app}"
engine="$app/Contents/MacOS/portrait-craft-backend"
if [ ! -x "$engine" ]; then
  echo "请先把 Portrait Craft Preview 安装到应用程序目录。"
  exit 2
fi
reference="./Portrait Craft Preview.app/Contents/MacOS/portrait-craft-backend"
if [ -x "$reference" ] && ! cmp -s "$reference" "$engine"; then
  echo "已安装的应用与此磁盘映像版本不同，请先安装映像内的版本。"
  exit 2
fi
ram_bytes="$(sysctl -n hw.memsize)"
ram_gb=$((ram_bytes / 1073741824))
tier="${1:-auto}"
if [ "$tier" = auto ]; then
  if [ "$ram_gb" -ge 32 ]; then tier=ultra; else tier=pro; fi
fi
if [ "$tier" != pro ] && [ "$tier" != ultra ]; then
  echo "请选择 pro 或 ultra。"
  exit 2
fi
if [ "$ram_gb" -lt 16 ] || { [ "$tier" = ultra ] && [ "$ram_gb" -lt 32 ]; }; then
  echo "本次验收建议 Pro 至少 16 GB、Ultra 至少 32 GB 统一内存。当前为 $ram_gb GB。"
  exit 2
fi
umask 077
out="$(mktemp -d "$HOME/Desktop/Portrait-Craft-$tier.XXXXXX")"
echo "正在测试 $tier 档。请保持接通电源，并关闭其他高负载应用。"
echo "包含两轮模型对照和 2400 万像素样片测试，可能需要较长时间。"
echo "报告保存在 $out"
unset PORTRAIT_CRAFT_APPLE_BACKEND PORTRAIT_CRAFT_METAL_LUT
ok=1
"$engine" --apple-benchmark --mlx --fixed-crops --edge 512 --runs 3 --output "$out/builtin.json" || ok=0
"$engine" --apple-model-check --tier "$tier" --cycles 2 --device-check --output "$out/models.json" || ok=0
if [ "$ok" -eq 1 ]; then
  echo "设备检测通过。仍需检查实际照片的画质和导出结果。"
else
  echo "验证未通过。请在模型中心核对 $tier 档的已安装模型，并查看报告中的 errors 和 limitations。"
fi
open "$out"
exit $((1 - ok))
