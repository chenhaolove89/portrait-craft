# Apple Silicon 图像计算和性能验证

目标环境为 M 系列 Mac、macOS 14 及以上、原生 arm64 Python 3.12。当前先验证修图计算，Intel Mac、安装包公证和 Windows 专用的 BeautyGRPO 模型包不在这轮范围内。

## 安装 Mac 正式版

适用于 Apple M 系列芯片，最低系统要求为 macOS 14。不支持 Intel Mac。

1. 从 [v0.4.1 发布页](https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.4.1) 下载以 `arm64.dmg` 结尾的安装包，使用同页的 `SHA256SUMS_macOS.txt` 核对文件。
2. 打开磁盘映像，把 **Portrait Craft Personal** 拖进“应用程序”，再从那里启动。它和测试版 **Portrait Craft Preview** 使用不同的应用名称与数据目录。
3. 应用采用本地临时签名，尚无 Apple Developer ID 签名和公证。如果系统无法验证开发者，请先确认来源及校验值，再按 [Apple 官方说明](https://support.apple.com/zh-cn/102445) 在“系统设置 → 隐私与安全性”中对本应用选择“仍要打开”。若提示文件损坏、含恶意软件或校验值不符，请停止安装。

此版本基于 v0.4.1 正式版源码，另行集成 Apple Silicon 计算和打包支持。建议首次试用时使用照片副本。模型加速不可用时会尝试回退到 CPU。

## 用已安装的正式版测速

首次打开 Portrait Craft Personal 后退出。随后在终端执行以下命令，无须安装 Python 或 Xcode。

```bash
"/Applications/Portrait Craft Personal.app/Contents/MacOS/portrait-craft-backend" --apple-benchmark --runs 3 --output "$HOME/Portrait-Craft-GPU.json"
```

默认只跑合成输入和内置模型，不读取照片。报告保存在个人主目录。工具不会自动上传报告。若有项目需要排查，程序可能以非零状态退出，仍请查看 JSON 的 `issues` 和 `review`。公开分享前请检查报告中的本机路径。

## 在源码目录运行

准备好 Xcode Command Line Tools 和 uv，在仓库根目录执行以下命令。首次运行会安装 Python 依赖，基准工具只使用本地权重和合成输入。

```bash
bash scripts/benchmark_apple_silicon.sh --edge 256 --runs 5
```

报告默认写入 `backend/build/apple-metal/benchmark.json`。脚本先编译 arm64 Metal 动态库，再运行全部内置模型和 3D LUT。可用 `--output` 指定不同的 JSON 文件保存多次结果。建议在相同电源、温度和内存条件下重复测量。不要在跑其他测试时采集性能数据。

单独测本地模型时可使用以下命令，将文件路径替换为已安装的 ONNX 权重。可以重复传入 `--onnx`，只选择需要检查的文件。建议每次测一个大模型。

```bash
bash scripts/benchmark_apple_silicon.sh \
  --onnx "$HOME/.local/share/PortraitCraft/models/yunet-face-detector/face_detection_yunet_2026may.onnx" \
  --edge 512 --runs 5 --output backend/build/apple-metal/yunet.json
```

外部模型支持单批次 NCHW 图像和掩膜，输入类型为 float32、float16 或 uint8。优先使用图中固定尺寸和模型清单的 `input_hw`。对于其余动态宽高，使用 `--edge` 指定的边长。复杂多阶段模型还需分别验证后处理、辅助模型和组合流程。

## 读懂实测报告

| 字段 | 如何判断 |
| --- | --- |
| `cpu` | 同一台机器上 ONNX Runtime CPU 的参考输出和计时 |
| `CPUAndGPU` | Core ML 可调度 CPU、GPU，禁用神经网络引擎 |
| `ALL` | 允许 CPU、GPU、神经网络引擎共同参与，由系统分配 |
| `*_fixed` | 仅针对可变宽高的内置图像模型，固定和动态两次使用相同尺寸、相同输入 |
| `load_ms`、`first_ms`、`median_ms` | 初始化、首次执行、后续多次执行的中位耗时，单位毫秒 |
| `speedup` | 本机 CPU 中位耗时除以候选路径中位耗时，大于 1 表示更快 |
| `optimization` | `basic_retry` 表示默认图优化失败后改用基础优化，仍保留原计算设备配置 |
| `ort_kernel_calls` | 独立采样一次执行，列出各执行提供程序的调用次数。融合子图可能只算一次，不能换算成 GPU 占用率 |
| `plan_preferred_devices` | 从 Core ML 计算计划中解析的首选设备。系统或日志不支持时为空。实际 GPU 活动可用 Instruments 的 Metal System Trace 复核 |
| `max_abs`、`mean_abs` | 与本机 CPU 输出的最大和平均绝对误差 |
| `lut.metal.last_command_buffers_ms` | 最后一次执行中各 Metal 命令缓冲的 GPU 时间之和。与包含数据复制的端到端 `median_ms` 分别看待 |

工具将模型缺失、无 Core ML 算子执行、非有限输出、数值超限和 Metal 失败记录在 `issues` 中并返回非零退出码。没有 GPU 首选设备记录、缺少时间戳、候选模型慢于 CPU 等情况列入 `review`。数值筛查使用模型输出绝对误差 0.002 加相对误差 1%，LUT 最大绝对误差 0.000002。这些阈值用于定位问题。画质验收仍需真人照片、细节裁片和 16 位导出对照。

## 桌面端的计算选择

- ONNX 默认使用 Core ML 的 MLProgram 和 `ALL`。设置 `PORTRAIT_CRAFT_COREML_UNITS=CPUAndGPU` 可单独观察允许 GPU、排除神经网络引擎后的表现。修改后重启后端。
- `PORTRAIT_CRAFT_COREML_EXACT_CROPS=1` 可试用固定裁片。每个模型最多额外保留一种尺寸，仅匹配已有的 128、256、384 或 512 像素正方形输入。不会为命中缓存改变图像尺寸。其他输入继续使用动态图。获得真机内存、误差和耗时数据前默认关闭。
- 3D LUT 对至少 65,536 像素的输入尝试使用 Metal。首次执行先跑独立数值检查，失败后回到 CPU。设置 `PORTRAIT_CRAFT_METAL_LUT=0` 可关闭应用中的加速路径。基准测试始终直接调用 Metal，以便发现错误。
- GPU 预算采用 Metal 推荐工作集与统一内存 65% 中较小的值。当前进程已分配量不能反映全系统内存压力。模型上限、并行度和大图批量导出要在 8、16、24 和 32 GB 以上设备分别检查。

## 在 Windows 上先筛查

在仓库根目录运行以下 PowerShell 命令。离线图分析使用独立的 uv 环境，按 Mac 锁定的 ONNX Runtime 1.32.0 检查 MLProgram 算子列表。首次运行需要下载分析工具依赖。

```powershell
uv run --python 3.12 scripts/audit_coreml_graphs.py --installed "$env:LOCALAPPDATA/PortraitCraft/models"
uv run --project backend --frozen python -m portrait_craft.ai_runtime.apple_benchmark --cpu-only --runs 3 --output backend/build/apple-metal/windows-cpu.json
```

未安装额外权重时省略 `--installed`。静态报告位于 `backend/build/apple-metal/coreml-graphs.json`。内置模型先做基础图优化，外部模型只读取原始计算图，两类分段估计不能直接横向排名。静态检查不验证所有算子参数、实际分配设备或速度。

本轮检查中，面部塑形、去皱和皮肤病灶分割在动态宽高下均估计为 21 个候选分区，固定 256×256 后均为 1 个，去雾从 21 个降到 2 个。优先验证这些模型，再检查 LaMa、SCUNet、量化人体分割的 CPU 回退和传输成本。对于小模型，若整体耗时更高，保留 CPU 路径。

参考 [ONNX Runtime Core ML 执行提供程序](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html) 和 [Apple Metal 推荐工作集](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize)。
