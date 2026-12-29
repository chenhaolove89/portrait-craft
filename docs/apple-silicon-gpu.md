# M 系列 Mac 的本地 AI 推理与验收

本页适用于文件名带 `-metal-<提交号>-arm64.dmg` 的 Portrait Craft Preview 候选包。目标为 Apple Silicon、macOS 14.5 及以上、原生 arm64。官网旧包没有这一整套 MLX 路径和检测工具。当前候选包使用本地临时签名，尚未使用 Developer ID 签名或经过 Apple 公证。

当前依赖的 MediaPipe 0.10.21 在 arm64 上有三个原生组件声明最低系统为 14.5。安装包构建时会检查主程序、桥接程序和引擎内的原生库。`40aa13ef` 早期候选包自身标记的 14.0 低于组件要求，该包也请使用 14.5 或更高版本。

## 选哪个模型包

Windows 档位按独立显存划分。Mac 的 CPU、GPU 和应用共用统一内存。下表是工程建议，最低可用配置和交互速度仍需在相应容量的实体机上测量。

| 推荐包 | 对应 Windows 档位 | Mac 建议统一内存 | 额外权重 | 原生抠图输入 | 降噪模型 |
| --- | --- | --- | --- | --- | --- |
| T2 专业 Pro | 8 GB 显存 | 16 GB | 2.60 GiB | BiRefNet Portrait 1024² | SCUNet |
| T3 专业进阶 Pro Max | 12 GB 显存 | 24 GB | 4.37 GiB | BiRefNet Portrait 1024² | NAFNet SIDD |
| T4 旗舰 Ultra | 16 GB 显存 | 32 GB | 5.00 GiB | BiRefNet HR 2048² | NAFNet SIDD |

- 8 GB 统一内存的 Mac 默认进入轻量档。手动调高档位不会增加可用内存。
- 数字按当前个人版“质量优先”清单统计，包含辅助文件。下载前还要给模型转换、应用缓存和导出留空间。已有相同权重可以复用。原始权重独立下载并校验，安装包不包含推荐包。
- 人脸解析 SegFormer 和人脸特征 InsightFace 使用非商用权重。商用模式会过滤或替换模型。不要为通过检测而更改授权设置。下文的 14 项验收针对个人版的原始清单。
- CodeFormer、SeedVR2 等选装项、云端模型和需要 CUDA 的 BeautyGRPO 不计入这 14 项。现有 SeedVR2 GGUF 不兼容此版 Mac 运行库，文件即使已经下载也不会作为可用的本地修复模型。模型已下载、实际执行了 MLX、速度更快是三项独立检查。

## 在实体 Mac 上运行

1. 确认来源与 SHA-256。挂载 DMG，将 `Portrait Craft Preview.app` 拖入“应用程序”。若同名测试版已存在，请先确认要替换的版本。系统拦截时，只有确认来源可信才使用 macOS“隐私与安全性”里的单项许可，不需要关闭系统安全保护。
2. 打开测试版。在“AI 模型中心”选择“质量优先”和对应硬件档位，点击“一键下载”推荐包。等 14 项完成并校验。保留默认的严格串行模式。模型中心按已加载的会话显示 MLX、Core ML 或 CPU。
3. 完全退出应用，接通电源并关闭其他高负载应用。双击同一 DMG 中的 `Check AI Models.command`。工具比较已安装引擎和 DMG 内引擎，再调用包内 Python 引擎，不需要 Xcode、Python 环境或用户照片。
4. 等到检测结束。第一次加载大模型会有较长停顿。脚本会打开桌面上的 `Portrait-Craft-档位.随机字符` 文件夹。新候选包自动把 `builtin.json` 和 `models.json` 压缩到 `Portrait-Craft-档位.zip`，只含这两份检测报告。压缩失败时请保留原 JSON，检测中断时也请保留部分报告。`models-samples` 内含项目原样片、透明度蒙版、换底合成、深度图及加噪和降噪前后的六张 PNG。工具不会自动上传。报告含硬件型号、系统版本、构建信息和错误摘要，外发前请核对。
5. 重新打开应用，用有权限使用的实拍照片检查发丝、深色衣物、暗部、肤色与噪点。在同一张图上比较预览和导出，再连续导出多张。记录芯片、内存、图片尺寸、格式、耗时、内存压力及任何卡顿或错误。自动检测使用放大样片，无法替代实际画质评审。

双击时，16 至 23 GB 自动测试 Pro，24 至 31 GB 测试 Pro Max，32 GB 及以上测试 Ultra。在更高内存设备上单独测较低档位时，先在模型中心装好对应推荐包，再从终端指定档位。请替换实际挂载路径。

```bash
bash "/Volumes/Portrait Craft Preview/Check AI Models.command" pro
bash "/Volumes/Portrait Craft Preview/Check AI Models.command" pro_max
bash "/Volumes/Portrait Craft Preview/Check AI Models.command" ultra
```

同一台大内存机器能够检查多个模型包的功能。要确认 16 GB 和 32 GB 的最低配置，还需要分别在对应容量的设备上运行。

## 判读结果

| 检查 | 通过条件或含义 |
| --- | --- |
| 身份与设备 | 从实际安装包读取完整 Git 提交号、版本、引擎 SHA-256。要求原生 M 系列实体设备、默认计算路径和可用的 Metal 设备 |
| 整套推荐包 | 14 项功能共 16 个 ONNX 文件，按档位验证权重。每项用两张曝光略有差异的样片连续运行，首轮将加速结果与同机 CPU 输出比较 |
| GPU 证据 | 记录 MLX 提供程序的首轮实际算子调用。融合子图可能只算一次。MLX 参与不能推导 GPU 占用率或所有算子都在 GPU 上 |
| 画质 | 按任务分别检查遮罩、发丝边缘、法线角误差、嵌入向量相似度等。首轮降噪对照干净原片，要求 PSNR 改善至少 3 dB |
| 大图 | 将项目样片放大并裁成 4000 × 6000。连续处理深度、抠图、分块降噪。检查原图不变、输出尺寸、局部失真、缓存二次读取逐字节一致且不重新推理 |
| 内存 | 记录进程峰值、卸载后读数、回退和内存溢出。当前初筛要求进程峰值不超过统一内存的 65%。另查活动监视器的内存压力和交换情况 |
| 内置模型 | 13 个内置小模型与 CPU 对照。另测固定 512 像素裁片和原生 Metal 3D LUT。LUT 最大绝对误差上限为 0.000002 |

报告中的 `complete` 只表示脚本执行到末尾。请检查 `errors`、`issues`、`summary.limitations` 和 `summary.device_check_passed`。物理设备、覆盖范围、内存、对照或大图检查缺失均不能通过实体机验收。内置模型的 `review` 还会列出慢于 CPU 的候选路径。

### 在 Windows 复核实机报告

在包含此版复核工具的仓库根目录运行。参数可以是检测工具生成的 ZIP，也可以是同一次检测生成的两个 JSON 所在的目录。工具只在本地读取指定文件，无需解压。用打包提交和包内引擎的 SHA-256 替换示例参数。引擎摘要与整个 DMG 的摘要不同，取自同一构建的 `packaged-builtin.json` 中的 `build.engine_sha256`。

只收到一份时用 `--single`，适用于 Pro、Pro Max 或 Ultra。结果中的 `device_passed` 仅表示这台机器的自动检查结论。

```powershell
uv run --project backend --frozen python scripts/assess_mac_reports.py --single "D:\验证\Portrait-Craft-pro_max.zip" --revision "<40位提交号>" --engine-sha256 "<64位小写引擎摘要>"
```

同时复核两档优先测试的机型时使用 `--pro` 和 `--ultra`。

```powershell
uv run --project backend --frozen python scripts/assess_mac_reports.py --pro "D:\验证\Portrait-Craft-pro.zip" --ultra "D:\验证\Portrait-Craft-ultra.zip" --revision "<40位提交号>" --engine-sha256 "<64位小写引擎摘要>"
```

工具重新核对实际硬件、模型、文件、分块大小、执行精度、内存读数和引擎身份。大图尺寸按机器真实内存判读，低内存虚拟机能通过分块检查，仍会被排除在实体机验收之外。若省略可选的 `--engine-sha256`，只校验两个设备的报告是否来自相同引擎和指定提交。同一提交重新打包可能生成不同的引擎。退出码 0 表示所选检查通过，1 表示存在不通过项，2 表示参数或报告不完整。`tested_at_target_memory` 表示两档都恰好在目标内存容量上通过。这里只审核报告的一致性，不对文件来源做远程认证。发布前仍要复核实拍照片和完整的安装流程。

## 开发与复测

### 计算路径

Mac 通过 ONNX Runtime 的 MLX 执行提供程序调用 Metal。模型池按模型 ID 和权重身份选择计算路径。未覆盖的图可以用 Core ML，加载或执行失败可回退 CPU。重模型串行处理，16 GB 机器限制为一个模型会话。更高内存档位也按 Metal 推荐工作集和统一内存的 65% 中较小的值限制预算。

Pro、Pro Max 和 Ultra 各有 12 项优先使用 MLX，这 12 项共用到 14 个 ONNX 文件。其余 2 个文件走 CPU，分别为 YuNet 人脸检测和 SCHP INT8 人体解析。YuNet 在当前对照中由 CPU 执行更快，SCHP 的 MLX 结果未达到精度要求。默认只在实测收益明确的三个内置模型上启用 MLX，包括皮肤修饰、眼镜去反光和面部修复。拍摄场景、分辨率和芯片会影响加载与运行时间。

| 处理 | Pro | Pro Max | Ultra |
| --- | --- | --- | --- |
| 抠图 | BiRefNet Portrait | BiRefNet Portrait | BiRefNet HR |
| 单目深度 | DA3 Mono Large Q4F16 | DA3 Mono Large FP16 | DA3 Mono Large FP16 |
| 表面法线 | Metric3D ViT-S | Metric3D ViT-L | Metric3D ViT-L |
| 选片向量 | SigLIP 2 Base | SigLIP 2 Large | SigLIP 2 SO400M |
| 分块降噪 | SCUNet | NAFNet SIDD | NAFNet SIDD |

三档共用的 MLX 功能包括 FairFace 年龄和性别、SegFormer 人脸解析、InsightFace 人脸特征、ViTPose 姿态、UPerNet 场景、SAM 2.1 交互分割和 LaMa 修复。

- 大图深度模型使用 728 × 728 分支，输出恢复至原图尺寸。抠图对投影层作等价变换，减少高分辨率临时张量。原始文件按目录清单校验后只读，临时图和工作权重独立生成。
- 降噪保留原图分辨率，按统一内存限制分块大小，重叠区做余弦混合。SCUNet 依据局部高频噪声能量限制过强的降噪，防止抹掉编织纹理。NAFNet SIDD 遇到高噪声、暗部或数值异常时先保护输入和校验输出，再写入缓存。高噪声处理只对颜色分量追加引导滤波。
- 检查 15 × 15 区域每个通道的平均绝对差，避免零散橙斑被整张照片的低平均误差掩盖。低噪声输入超过 0.06 时，NAFNet 在同一设备上对该块做可逆的亮度变换再试。新缓存键会隔离旧结果。鼻孔保护区采用与脸宽和亮度相关的过渡，保留暗部核心。
- 统一内存不足 16 GB 时，降噪块边长上限为 256。16 至 23 GB 上限为 384，24 GB 及以上为 512。MLX 只在 SCUNet 的 384 以及 NAFNet 的 512 输入、可回收内存和 Metal 剩余工作集均达到 3584 MiB 时，允许复用最多 512 MiB 空闲缓冲。其余情况保留 128 MiB 上限。卸载时恢复上限并回收空闲缓冲。
- 两档在 256、384 和 512 的方形 RGB 分块上启用实测计算精度。Pro 的 SCUNet 在临时图内部使用 FP16，外部输入输出仍为 FP32。Ultra 和 Pro Max 的 NAFNet 只在每个归一化模块内的部分卷积使用 FP16。方差、残差、通道注意力输出投影和上下采样等路径保留 FP32。小图、非正方形和未验证尺寸保留原图精度。
- 原始模型只读。精度转换或计算失败时，同一线程重开原始权重，在 MLX 上重试一次。内存不足交给现有分块缩减逻辑。验收逐块核对输入尺寸、精度和回退情况。模型池只在分块成功后提供 `last_tile`，包含当前输入尺寸、精度和本轮已完成的调用数。它不包含图片内容。
- [WebKit 长请求复现与对照](https://github.com/chenhaolove89/portrait-craft/actions/runs/52426003540/attempts/2)使用 75 秒才返回的本地请求。旧请求在 61.01 秒失败，桌面预览的新请求在 75.19 秒成功。仅对 Mac 原生桌面访问本地引擎的预览 POST 使用可取消、超时为 25 分钟的 XMLHttpRequest，其他平台及远程请求沿用 fetch。
- `PORTRAIT_CRAFT_APPLE_BACKEND` 默认为 `auto`。开发时可分别设置 `cpu`、`mlx` 或 `coreml`，改动后重启后端。Core ML 通过 `PORTRAIT_CRAFT_COREML_UNITS` 区分 `ALL` 和 `CPUAndGPU`。设置 `PORTRAIT_CRAFT_METAL_LUT=0` 可单独关闭应用中的 Metal LUT。
- `--apple-benchmark` 默认探测 Core ML。选择 `--mlx --fixed-crops --edge 512` 才会同时测量 MLX 动态和固定裁片。输出中的 `median_ms` 是预热后的推理中位耗时，`speedup` 为 CPU 中位耗时除以该值。整套工具报告的 `total_ms` 包含预处理、加载、后处理等耗时，两者口径不同。

### 源码测试

在 arm64 Mac 上准备 Xcode 命令行工具和 uv，从仓库根目录执行。第一条只测内置模型与 LUT，后两条针对已安装的推荐包。用 `--large-photo` 额外运行完整 2400 万像素工作负载。实验室模式允许在虚拟机上测量，报告仍会标记设备条件。

```bash
bash scripts/benchmark_apple_silicon.sh --mlx --edge 512 --fixed-crops --runs 3
uv run --project backend --frozen python -m portrait_craft.ai_runtime.apple_check --tier pro --portrait --compare-cpu --cycles 2 --denoise-control --large-photo --output backend/build/apple-lab/pro.json
uv run --project backend --frozen python -m portrait_craft.ai_runtime.apple_check --tier ultra --portrait --compare-cpu --cycles 2 --denoise-control --large-photo --output backend/build/apple-lab/ultra.json
```

使用独立实验目录时，`scripts/apple_vision_smoke.py` 的 `--download` 会按清单下载到 `backend/build/apple-lab/models`。对单个模型排查可用 `--slot restore --portrait --noise-sigma 28 --compare-cpu --require-mlx`。完整大图模式不接收单项过滤参数。不要把个人照片、模型权重或本机配置加入 CI 附件。

在 Windows 上检查 CPU 参考路径、设备报告和 Core ML 图分区。离线静态分析无法证明 GPU 已执行。最后一条仅在有本地权重时指定 `--installed`。

```powershell
uv run --project backend --frozen python -m pytest -q backend/tests/test_apple_check.py backend/tests/test_apple_cli.py backend/tests/test_apple_silicon_gpu.py backend/tests/test_heavy_ai_v42.py
uv run --project backend --frozen python -m portrait_craft.ai_runtime.apple_benchmark --cpu-only --runs 3 --output backend/build/apple-metal/windows-cpu.json
uv run --python 3.12 scripts/audit_coreml_graphs.py --installed "$env:LOCALAPPDATA/PortraitCraft/models"
```

### 安装包复验方式

- `mac-preview.yml` 从构建的 DMG 校验 arm64 组件、系统版本、临时签名、桌面启动和内置模型，测试推荐包和选装人脸修复。测试数据与安装包分开，不上传权重。
- `mac-export-lab.yml` 按打包分支的提交、DMG 校验文件和报告中的引擎摘要选包。用该包的引擎安装 Pro 再升级 Ultra，重启引擎后通过 WKWebView 调用编译自桌面代码的预览请求，解码前后帧、修改曝光、核对缓存，再由任务接口导出原尺寸 JPEG。导出后同一进程再连续处理 576 × 768 和 768 × 1024 两张不同输入。用 `scripts/compare_mac_exports.py` 核对 macOS 15 和当前系统的引擎、权重和输入，再比较 JPEG 解码得到的整张 RGB 图像摘要。此处把画面和容器元数据分开检查。窗口中手动操作以及 Gatekeeper 首次安装另行验收。
- `mac-model-lab.yml` 在当前 macOS 上用三档推荐包完成两轮对照和 2400 万像素测试。仅在产品源码和依赖相同且安装包工件仍可用时加载已验证 DMG。若无匹配包，记录为源码检查。已选定包的校验失败会终止包内测试。
- `mac-photo-lab.yml` 用同一台运行器对照两个源码版本的整图降噪。固定相同的模型、样片与依赖，核对版本、顺序、工作集设置、实际分块、缓存复读及整张浮点输出。
- `mac-inference-lab.yml` 在源码环境分别测量目标分块、预热后速度和缓存卸载。指定目标尺寸时不篡改硬件读数。精度实验独立运行，不会更改已安装文件和默认计算路径。

### 安装包 fe01e665

[同一份临时签名 DMG 的构建与验收](https://github.com/chenhaolove89/portrait-craft/actions/runs/52455555192)使用 macOS 15.8.3 上的 M1 虚拟机，统一内存 7168 MiB。应用标记最低 macOS 14.5，540 个原生组件均有 arm64 支持，声明的最低系统均不高于 14.5。模型文件另行下载。自测尚未覆盖 14.5 首次安装、实体机持续运行和实拍照片。

- 打包提交为 `fe01e66591de3d36535b337cab063f9eb3f14396`，引擎 SHA-256 为 `971a3c0f4c5e91baf47ad37eab873fc0a8bf288110ce3dbd33d336cd5ae1704e`。
- 13 个内置模型、原生 Metal LUT、选装的两种精度 CodeFormer 和 Pro Max 的选片模型都通过对照。Pro 和 Ultra 各 14 项、16 个文件、两轮。12 项观察到 MLX 算子并通过 CPU 对照，其余 2 项在 CPU 执行。没有记录到内存溢出和意外回退。
- 以下整图测量使用项目内置人像样片放大后裁切的 4000 × 6000 输入。两档均采用 256 像素分块，记录完整的 486 个网格区域。Ultra 另有 30 次同设备暗块重试。各步骤均复读了缓存，原图未改变。进程峰值包含 CPU 对照，超出虚拟机的物理内存，不能据此认定目标机型的余量。

| 推荐包 | 深度秒数 | 抠图秒数 | 降噪秒数 | 上版降噪秒数 | 进程峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pro | 10.36 | 37.91 | 381.66 | 708.71 | 7414 |
| Ultra | 8.17 | 97.94 | 763.05 | 614.90 | 11222 |

上版 `ed64ddbf` 与此包在不同实例上运行，Ultra 此次整图降噪更慢。单块计时和单次整图计时都不足以确认同机加速比。

### 同一个 DMG 的双系统编辑器对照

[macOS 15.8.3 与 26.7.3 的测试](https://github.com/chenhaolove89/portrait-craft/actions/runs/52464888181)均从空目录开始。首次安装 Pro 的 14 项，下载 2.60 GiB。升级到 Ultra 复用 9 项，新增 5 项共 3.51 GiB。两套系统的权重校验一致。首次预览使用桌面端的请求模块，计时包含请求和 WebKit 解码。对同一张照片调曝光时，预览复用了抠图与降噪缓存。

| macOS | 档位 | 首次预览秒数 | 调曝光秒数 | 整图 JPEG 秒数 | 追加两张合计秒数 |
| --- | --- | ---: | ---: | ---: | ---: |
| 15.8.3 | Pro | 124.43 | 0.79 | 629.79 | 171.64 |
| 15.8.3 | Ultra | 184.75 | 0.99 | 860.59 | 272.33 |
| 26.7.3 | Pro | 120.78 | 1.10 | 584.06 | 149.42 |
| 26.7.3 | Ultra | 223.64 | 1.54 | 837.70 | 276.48 |

- 使用鲜明人像预设，曝光 +0.25 EV，降噪强度 70，细节保留 40。主体测试导出 4000 × 6000 JPEG，质量 95。相同进程继续处理 576 × 768 和 768 × 1024 两张输入。未修改原片，没有导出警告、报告的内存溢出和意外回退。
- 对两档分别跨系统核对。JPEG 文件摘要有差异，但六对导出图像的完整解码 RGB 摘要全部一致。预览、导出缩图及鼻翼、毛衣的三处原尺寸局部也逐像素一致。早期版本在毛衣上的两处红蓝通道差异第 99 百分位为 20 和 14.4 个色阶，当前两处均为 2。
- 这些计时来自 7 GiB 的 M1 虚拟机，首次预览和导出等待较长。仍需由 16 GB 和 32 GB 实体机分别确认系统内存压力、首次启动、长时间批量处理、实际照片观感和操作速度。

### macOS 26 三档推荐包复测

[macOS 26.7.3 上的安装包复验](https://github.com/chenhaolove89/portrait-craft/actions/runs/52470417621/attempts/3)使用同一份 DMG，在 7168 MiB 的 M1 虚拟机上校验引擎摘要后运行。每档 14 项、16 个模型文件、两轮，12 项记录了 MLX 运算并通过同机 CPU 对照，其余 2 项按预期由 CPU 执行。每档另跑一张 4000 × 6000 的样片。三档均以 256 像素分块，复读缓存后得到相同输出，没有记录到内存溢出或意外回退。各项耗时独立测量，进程峰值含 CPU 对照。超出物理内存时可能发生分页。

| 推荐包 | 深度秒数 | 抠图秒数 | 降噪秒数 | 分块实际调用数 | 进程峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pro | 9.76 | 39.62 | 362.27 | 486 | 7523 |
| Pro Max | 9.59 | 34.31 | 591.53 | 516 | 7574 |
| Ultra | 8.80 | 115.54 | 509.49 | 516 | 11112 |

Pro Max 使用与 Pro 相同的 1024 像素抠图模型以及与 Ultra 相同的 NAFNet 降噪模型。Pro Max 的复验针对模型调用和大图处理。上文的双系统编辑器连续导出只覆盖 Pro 与 Ultra。

### 2400 万像素降噪的同机交叉复测

[对照实验](https://github.com/chenhaolove89/portrait-craft/actions/runs/52466876349/attempts/3)只比较降噪。在同一台托管 M1 虚拟机上，使用同一份权重和原图，分别检出旧版 `ed64ddbf` 和新版 `fe01e665`。每组都按旧、新、新、旧的顺序，在独立进程中运行四次。分块和空闲缓存上限由实验指定，不更改硬件读数。下表列出两次整图耗时，用两次均值计算变化。最后一列为新旧版本完整浮点输出间的最大绝对差，换算成 8 位色阶。

| 档位 | 分块 | 缓存上限 MiB | 旧版秒数 | 新版秒数 | 用时变化 | 最大通道差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pro | 384 | 512 | 282.95 / 280.85 | 139.34 / 141.97 | -50.1% | 0.206 |
| Ultra | 512 | 512 | 386.77 / 391.18 | 235.02 / 235.39 | -39.5% | 0.473 |
| Ultra | 512 | 128 | 540.90 / 635.68 | 433.67 / 450.54 | -24.8% | 0.473 |
| Ultra | 256 | 128 | 785.60 / 499.60 | 371.88 / 353.52 | -43.6% | 0.622 |

同组两次相同版本的浮点输出摘要一致。对同一版本，Ultra 的两组 512 分块输出也完全一致。空闲缓存上限为 512 MiB 时，Pro 的进程峰值由 3057 降至 2212 MiB，Ultra 由 3598 降至 2918 MiB，均取两次的较高值。两档都通过项目已有的整图降噪误差检查。Ultra 的 256 分块没有复现不同运行器上出现的变慢。每组各版本仅有两次测量。实际应用会根据可用内存调整缓存上限。这里没有测量实体 Mac 的性能，也没有计入完整编辑器的加载、抠图和编码时间。

### 已有测量的范围

- [两档三种分块的精度对照](https://github.com/chenhaolove89/portrait-craft/actions/runs/52449628355)对每种组合使用 13 个裁片，包括曝光变化、高噪声和暗色衣物。每组先跑 CPU，再交叉测试两轮 MLX 原精度与降精度。Pro 和 Ultra 在所有样片上与 CPU 的最大绝对差分别为 0.22、0.37 个 8 位色阶以内。采用当前分块策略时，384 像素 Pro 与 512 像素 Ultra 的两轮预热后单块中位耗时都下降。
- [2400 万像素目标尺寸复测](https://github.com/chenhaolove89/portrait-craft/actions/runs/52449622528)只指定分块尺寸，未改变设备和内存探测。Pro 384 分块用时 155.56 秒，峰值 2229 MiB。Ultra 512 分块用时 431.53 秒，峰值 2611 MiB。两档使用的空闲缓存上限分别为 512 和 128 MiB。对照[旧版同尺寸实验](https://github.com/chenhaolove89/portrait-craft/actions/runs/52432906336/attempts/2)的 323.12 秒和 431.02 秒，Ultra 此次的整图时间接近旧版。不同运行器的结果不能代替同一设备上的提速对照。
- [失败实验](https://github.com/chenhaolove89/portrait-craft/actions/runs/52445909275)把 NAFNet 全部卷积转换为 FP16，导致整图降噪触发精度回退。对照原始权重后发现两处暗块的上采样中间值超过 26 万和 31 万。当前转换限定在实测的 180 个卷积，按现有权重校验值和节点路径选择。两个暗块已加入回归样本。
- [YuNet 与 SCHP 原始张量对照](https://github.com/chenhaolove89/portrait-craft/actions/runs/52356560603)使用同一项目样片。YuNet 在 CPU 上预热后中位耗时 70.45 毫秒，固定形状 MLX 为 273.24 毫秒。SCHP 分别为 587.12 和 609.28 毫秒，MLX 的最大绝对误差约 0.465，未通过原始输出对照。
- [原精度候选包](https://github.com/chenhaolove89/portrait-craft/actions/runs/52433276475)的[双系统检查](https://github.com/chenhaolove89/portrait-craft/actions/runs/52443312072)已覆盖首次安装与 4000 × 6000 导出。两套系统的预览、导出缩图和三处原尺寸局部逐像素一致。该版本没有记录整图解码摘要。

### 早期验证记录

- [macOS 15.8.3 安装包验证](https://github.com/chenhaolove89/portrait-craft/actions/runs/52392377556/attempts/2)使用 `40aa13ef` 的临时签名 DMG。Pro 和 Ultra 各跑 14 项、两轮，12 项通过同机 CPU 对照，0 次意外回退，0 次报告的内存溢出。两档的 2400 万像素深度、原生尺寸抠图、256 像素分块降噪和缓存复读均通过。初次人像预览分别为 48.36 和 140.08 秒，二次曝光调整为 0.16 和 0.43 秒。整图降噪分别用时 617 和 574 秒。机器为 7 GiB 的 M1 虚拟机，分块尺寸和耗时均不能代替实机结果。
- [macOS 26.7.3 源码验证](https://github.com/chenhaolove89/portrait-craft/actions/runs/52387420239/attempts/2)覆盖三档各 14 项、两轮及首轮 CPU 对照。Pro、Ultra 另跑完整大图，Pro Max 未单独跑大图。单独测试了目标尺寸的 384 像素 SCUNet 和 512 像素 NAFNet 输入。两者均记录了 MLX 算子，预热后三轮中位数分别为同机 CPU 的 1.30 倍和 1.69 倍速度。这两组数值仅反映虚拟机的单块推理。

- [完整推荐包首轮](https://github.com/chenhaolove89/portrait-craft/actions/runs/52364215973)在 GitHub 的 Apple M1 虚拟机上完成。Pro 用自动路径，Ultra 在实验中指定 MLX。各 14 项、每项两轮，12 项加速结果与本机 CPU 对照通过。该版本早于暗部降噪修复。
- [原生 2048 抠图对照](https://github.com/chenhaolove89/portrait-craft/actions/runs/52371919523)使用相同的紧凑图和项目样片。预热后单次 CPU 451 秒、MLX 81 秒，最大绝对误差约 0.000014。这一次测量不能外推到实体机。
- [安装包整套模型验证](https://github.com/chenhaolove89/portrait-craft/actions/runs/52380728569)在挂载后的 DMG 中检查了 Pro 和 Ultra 各 14 项、两轮的默认计算路径，以及模型中心、预览和批量导出。该版本早于 SCUNet 低噪纹理保护，未包含完整大图测试。
- [Pro Max 选片验证](https://github.com/chenhaolove89/portrait-craft/actions/runs/52382289304)覆盖普通、加噪、较大尺寸的输入。三组首轮输出的归一化选片向量与 CPU 余弦相似度均超过 0.999999。该结论仅针对编辑器使用的向量，不适用于原始序列特征。
- [安装包专项验证](https://github.com/chenhaolove89/portrait-craft/actions/runs/52374568676)覆盖 13 个内置模型、Metal LUT、样片预览、两档降噪和导出、中文路径及 WebKit 启动。独立模型对照以编辑器最终输出和干净样片为准。
- 以上机器仅报告 7168 MiB 统一内存。进程峰值可能超过物理内存，耗时受分页影响。主机能运行或自动构建成功都不足以确认真实用户体验。

参考 [ONNX Runtime Core ML](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)、[Apple MLX](https://github.com/ml-explore/mlx) 和 [Apple Metal 推荐工作集](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize)。
