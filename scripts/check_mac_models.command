#!/bin/bash
# Finder launcher for the preview's offline checks. It only uses the bundled sample.
set -eu
cd "$(dirname "$0")"
if [ "$(uname -s)-$(uname -m)" != Darwin-arm64 ]; then
  echo "需要使用 M 系列 Mac，以原生模式打开终端。"
  exit 2
fi

system_version="$(sw_vers -productVersion)"
major="${system_version%%.*}"
tail_version="${system_version#*.}"
minor="${tail_version%%.*}"
if [ "$major" -lt 14 ] || { [ "$major" -eq 14 ] && [ "$minor" -lt 5 ]; }; then
  echo "此预览版需要 macOS 14.5 或更高版本。"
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
  if [ "$ram_gb" -ge 32 ]; then
    tier=ultra
  elif [ "$ram_gb" -ge 24 ]; then
    tier=pro_max
  else
    tier=pro
  fi
fi
case "$tier" in
  pro) minimum=16 ;;
  pro_max) minimum=24 ;;
  ultra) minimum=32 ;;
  *) echo "请选择 pro、pro_max 或 ultra。"; exit 2 ;;
esac
if [ "$ram_gb" -lt "$minimum" ]; then
  echo "验收 $tier 档至少需 $minimum GB 统一内存。当前为 $ram_gb GB。"
  exit 2
fi
umask 077
out="$(mktemp -d "$HOME/Desktop/Portrait-Craft-$tier.XXXXXX")"
echo "正在测试 $tier 档。请保持接通电源，并关闭其他高负载应用。"
echo "包含两轮模型对照和 2400 万像素样片测试，可能需要较长时间。"
echo "报告和内置样片的处理结果保存在 $out"
unset PORTRAIT_CRAFT_APPLE_BACKEND PORTRAIT_CRAFT_METAL_LUT
ok=1
"$engine" --apple-benchmark --mlx --fixed-crops --edge 512 --runs 3 --output "$out/builtin.json" || ok=0
"$engine" --apple-model-check --tier "$tier" --cycles 2 --device-check --save-samples --output "$out/models.json" || ok=0
if [ -s "$out/builtin.json" ] && [ -s "$out/models.json" ]; then
  archive="$out/Portrait-Craft-$tier.zip"
  if (unset ZIPOPT ZIP && cd "$out" && zip -q -X "$archive" builtin.json models.json); then
    echo "可回传 Portrait-Craft-$tier.zip。仅含两份检测报告，分享前请核对设备信息和错误摘要。"
  else
    echo "报告未压缩，请保留 builtin.json 和 models.json。"
  fi
else
  echo "检测报告不完整，请保留已生成的文件。"
  ok=0
fi
if [ "$ok" -eq 1 ]; then
  echo "设备检测通过。仍需检查实际照片的画质和导出结果。"
else
  echo "验证未通过。请在模型中心核对 $tier 档的已安装模型，并查看报告中的 errors 和 limitations。"
fi
open "$out"
exit $((1 - ok))
