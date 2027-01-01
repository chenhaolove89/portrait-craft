# Portrait Craft 架构与使用指南

本页对应 2026-12-31 合入的 [main · 9dbab24](https://github.com/chenhaolove89/portrait-craft/commit/9dbab24a18b9a28c7741785857f8974b71936d1c)。截至 2027-01-01，该提交未发版。安装包、平台和历史变动见[下载说明](../README.md)与[更新记录](../CHANGELOG.md)。

## 先选运行方式

| 需要 | 入口 | 运行位置 |
| --- | --- | --- |
| 完成一组照片的选片、精修和交付 | [桌面工作台](../apps/desktop) | React 18、TypeScript、Vite 6 和 Tauri 2。Rust 壳管理本地引擎、文件访问、深度链接与手机连接。 |
| 手机调色、联机拍摄或借用电脑算力 | [Android 客户端](../apps/mobile/README.md) | WebGL2 处理端侧调色。Kotlin 桥接 USB 与 FTP。远程精修会把照片发往配对的工作站。 |
| 批量任务或脚本自动化 | [Typer CLI](../backend/src/portrait_craft/cli/main.py) | Python 3.12 进程可直接巡检、选片和导出。 |
| 本机服务、协作与进度订阅 | [FastAPI 应用](../backend/src/portrait_craft/api/app.py) | `serve` 默认监听 `127.0.0.1:8765`，同时处理 REST 和 WebSocket。 |
| 外部 AI 客户端 | [FastMCP](../backend/src/portrait_craft/mcp_server/server.py) | 单独启动 stdio 或 streamable HTTP 服务，与应用内代理复用 [PortraitTools](../backend/src/portrait_craft/agent/tools.py)。 |

桌面用户通常无需手动启动 `serve`。[Rust 启动代码](../apps/desktop/src-tauri/src/lib.rs)会发现随包引擎、管理回环端口与会话令牌。独立版首选 8765，Store 配置首选 8766，占用时可协商其他端口。调试时以实际连接信息为准。

## 版本和仓库边界

[edition.py](../backend/src/portrait_craft/core/edition.py) 中的 `resolve_edition()` 固定返回 `("personal", False)`，`is_commercial_edition()` 返回 `False`。个人路由、个人清单、FiveK 相关微模型及实验性生成流程均获版本策略允许。模型许可筛选、文件就绪、硬件条件与服务端鉴权仍各自生效。部署角色 `local`、`all-in-one`、`api`、`worker` 与产品版本独立。私有仓 `portrait-craft-commercial` 的分发规则不在本仓定义。

| 版本来源 | 值 |
| --- | --- |
| 桌面与移动端的 package.json、Cargo.toml、tauri.conf.json | `0.4.2-beta.2` |
| [Python 项目](../backend/pyproject.toml)与[运行时](../backend/src/portrait_craft/__init__.py) | `0.4.2b2`，同一版本的 Python 写法 |
| [tsnet 桥](../native/tsnet-bridge/cmd/portrait-craft-tsnet/main.go)和[官网](../website/package.json) | `0.4.2-beta.2` |
| [官网反馈 Worker](../website/worker/package.json) | 独立版本 `1.0.0` |

## 一张照片从导入到导出

1. **导入和选片**。[适配器](../backend/src/portrait_craft/adapters)用 rawpy/LibRaw 处理相机 RAW，可对接 darktable、PhotoCraft 和 LightCraft。[选片模块](../backend/src/portrait_craft/culling)负责同组照片、闭眼和清晰度评分。工作台允许人工修改留片决定。[连拍换眼接口](../backend/src/portrait_craft/api/face_swap_routes.py)另行生成结果文件。
2. **项目和版本**。[运行时容器](../backend/src/portrait_craft/runtime.py)装配路径保护、资源访问、项目、预设、调度和计算服务。默认基础目录取显式数据目录、`PORTRAIT_CRAFT_DATA_DIR` 或工作目录的 `.portrait-craft`。[项目服务](../backend/src/portrait_craft/core/projects.py)管理工作区、版本、导入、重连和手机照片归档。保存项目不能代替备份原片。
3. **配方和渲染**。[处理管线](../backend/src/portrait_craft/core/pipeline.py)调用[计算提供方](../backend/src/portrait_craft/compute)和[精修模块](../backend/src/portrait_craft/retouch)。精修结合人脸与皮肤分析、局部保护、工程算法、内置神经算子和选装模型。支持分人调整、衣物与背景、光影、笔刷，以及 [LAB 和 3D LUT 仿色](../backend/src/portrait_craft/retouch/color_match.py)。早期[配对皮肤训练](skin-model/README.md)已暂停。
4. **预览**。拖动期间的 WebGL2 快览用于比较趋势，松手后检查精修结果。高清局部预览涉及[原尺寸裁片](../backend/src/portrait_craft/core/pipeline_roi.py)、[预览缓存](../backend/src/portrait_craft/core/preview_cache.py)及人像保护。首次打开、放大、切换模型或缓存淘汰后可能重新计算。需要判断肤质或色差时，请同时检查原尺寸导出。
5. **交付**。[任务管理](../backend/src/portrait_craft/core/jobs.py)与[交付清单](../backend/src/portrait_craft/core/delivery.py)处理队列、取消、重试、缺失项和文件校验。可生成 JPEG、PNG、TIFF、WebP、证件照排版及校样。16 位交付选用 PNG 或 TIFF。分层 PSD 交接需要 PhotoCraft。导出使用独立目录，[PathGuard](../backend/src/portrait_craft/core/security.py)限制读写根和源文件覆盖。

## 预设、模型与设备

[传统预设](../backend/src/portrait_craft/core/presets.py)的 `BUILTIN_PRESETS` 有 16 项，供 `batch --preset` 等入口按名称选择。

| 常用场景 | 名称 |
| --- | --- |
| 家庭、自然人像与逆光 | `natural_family`、`natural_portrait`、`child_safe`、`backlit_warm` |
| 棚拍与通透风格 | `studio_portrait`、`commercial_portrait`、`cool_glow_portrait`、`vivid_portrait` |
| 婚纱、韩系与日系 | `bridal_luminous`、`korean_studio`、`japanese_airy`、`forest_fresh` |
| 胶片与夜景 | `film_editorial`、`vintage_hk`、`night_neon_portrait`、`monochrome_editorial` |

**只有传统预设 `child_safe` 默认开启儿童保护**。该模式禁止液化、脸型及身形重塑，磨皮上限为 0.35，细纹与笑纹各为 0.45，美白为 0.25。全局与单人覆盖都会校验。请根据拍摄对象主动确认所用模式。

[v2 预设](../backend/src/portrait_craft/core/builtin_presets_v2.py)和[扩展定义](../backend/src/portrait_craft/core/builtin_presets_v2_extra.py)合计 74 项，其中人像 18、场景 36、组合 20。[测试](../backend/tests/test_preset_v2.py)单独约束这三组数量。[预设库](../backend/src/portrait_craft/core/preset_library.py)处理导入、导出和迁移。[外部格式导入器](../backend/src/portrait_craft/importers)与[色卡、双图和面板迁移](../backend/src/portrait_craft/migration)可以近似转换部分效果，建议用同一原片复核肤色、局部调整和高光。

- [内置文件](../backend/src/portrait_craft/models/README.md)为 13 个 ONNX 和一个 NPZ，共 12,427,805 字节。桌面构建另取 5 个 MediaPipe 基础文件。三份可选清单分别有 35、28、14 条记录，含精度变体、跨表同名 ID、辅助文件和云端配方。具体限制见[许可表](../THIRD_PARTY_LICENSES.md)。
- [模型管理器](../backend/src/portrait_craft/ai_runtime/manager.py)负责按清单下载和校验文件。[硬件探测](../backend/src/portrait_craft/ai_runtime/hardware.py)区分本地 T0–T4 与云端高显存 T5–T6。[模型池](../backend/src/portrait_craft/ai_runtime/pool.py)管理推理会话。安装、选中和实际执行是三种状态。
- Windows 默认依赖 ONNX Runtime GPU 和 CUDA 12 组件。Apple Silicon 使用 Metal、MLX、Core ML 与 CPU。质量档 Pro、Pro Max、Ultra 各有 14 项推荐功能，已发布测试版观察到 12 项使用 MLX，2 项使用 CPU。详见 [Mac 实测和待验收范围](apple-silicon-gpu.md)。

## CLI 和 MCP

安装方式见[根目录说明](../README.md)。从 `backend` 目录执行以下命令，把输入、输出与参考图替换成自己的路径。各子命令支持 `--help`。

```powershell
uv sync --frozen --dev
uv run portrait-craft doctor
uv run portrait-craft inspect D:\Photos\Shoot --recursive
uv run portrait-craft cull D:\Photos\Shoot --apply --strategy best_per_burst --json --output D:\Exports\cull.json
uv run portrait-craft batch D:\Photos\Shoot D:\Exports\Matched --preset natural_portrait --reference D:\Photos\Reference.jpg --match-strength 0.75 --protect-skin
uv run portrait-craft benchmark D:\Photos\Shoot --preset commercial_portrait --session-tone-consistency --json --output D:\Exports\benchmark.json
uv run portrait-craft beautygrpo-preview --help
```

`cull --apply` 计算留片策略，原片保持不变。`batch` 可选 `--recipe`、`--compute local|cloud|hybrid`、`--format` 与 `--bit-depth`。`benchmark` 可加 `--baseline` 和 `--fail-on-regression`。`beautygrpo-preview` 需要单独准备经校验的研究包、获授权的成人照片和新的输出路径，使用前确认非商用限制。

以下服务按需分别启动。`--read-root` 和 `--write-root` 可以重复指定。

```powershell
uv run portrait-craft serve --host 127.0.0.1 --port 8765 --read-root D:\Photos --write-root D:\Exports
uv run portrait-craft mcp --read-root D:\Photos --write-root D:\Exports
uv run portrait-craft mcp --transport streamable-http --host 127.0.0.1 --port 8766
```

以 stdio 连接时可将下列配置写入客户端，替换为实际绝对路径。

```json
{
  "mcpServers": {
    "portrait-craft": {
      "command": "uv",
      "args": ["--directory", "D:/portrait-craft/backend", "run", "portrait-craft", "mcp",
               "--read-root", "D:/Photos", "--write-root", "D:/Exports"]
    }
  }
}
```

MCP 注册 8 个工具，分别为 `inspect_folder`、`list_presets`、`prepare_edit`、`retouch_batch`、`get_job_status`、`retouch_single`、`open_in_editor` 和 `smart_cull`。MCP HTTP 在非回环地址必须使用至少 32 字符的令牌，可通过 `PORTRAIT_CRAFT_MCP_TOKEN` 配置。客户端发送 Bearer 或 `X-MCP-Token`。若 Store 版已占用 8766，请另选端口。

## 服务接口与数据去向

下表列出常用入口。方法和参数以 [FastAPI 注册代码](../backend/src/portrait_craft/api/app.py)及对应子模块为准。`serve` 绑定非回环地址时必须提供至少 32 字符的 `PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN`，通过 `X-Review-Admin-Token` 或 Bearer 传递。反向代理场景使用 HTTPS 并在后端加 `--require-admin-token`。该开关本身不会生成令牌。

| 功能 | 入口举例 |
| --- | --- |
| 健康、版本和策略 | `GET /health`、`GET /api/edition`、`GET /api/system/compliance` |
| 项目和工作区 | `GET /projects`、`POST /projects`、`GET /projects/{project_id}/workspace`、`PUT /projects/{project_id}/workspace` |
| 选片与精修 | `POST /inspect/paths`、`POST /api/culling/analyze`、`POST /api/edit/autopilot`、`POST /api/edit/preview`、`POST /api/edit/sample-local-color` |
| 模型和预设 | `GET /api/models`、`GET /api/models/foundation`、`POST /api/models/install-recommended`、`GET /presets`、`GET /api/presets/v2` |
| 交付 | `POST /jobs`、`GET /jobs/{job_id}`、`POST /deliveries`、`GET /deliveries/{job_id}/verify`、`POST /api/id-photo/export-sheet`、`POST /api/color-match/export-lut` |
| 联机与客户选片 | `POST /tether/sessions`、`POST /tether/ftp/start`、`POST /reviews`、`GET /share/{token}`。客户页读取桌面前端构建产物，可通过 `PORTRAIT_CRAFT_WEB_DIST` 指定。 |
| WebSocket | `/ws/jobs/{job_id}`、`/ws/tether/{session_id}`、`/ws/agent`、`/collaboration/ws/projects/{project_id}` |

- [手机接口](../backend/src/portrait_craft/api/remote_mobile.py)支持分片上传、WebP 预览、成片下载和项目同步。`PCM3:` 统一配对支持直连、[内嵌 tsnet](../native/tsnet-bridge) 与 iroh 备用通道。移动网关按[允许列表](../native/tsnet-bridge/internal/policy/route_allowlist.go)开放能力。请像保护口令一样保护配对码。
- [协作服务](../backend/src/portrait_craft/api/collaboration.py)通过 `--collaboration-db` 启用。共享原片使用 `--object-dir` 或 `--object-s3-bucket` 二选一，可配 `--object-s3-prefix`、`--object-s3-region` 和 `--object-s3-endpoint`。[存储实现](../backend/src/portrait_craft/core/original_storage.py)使用 boto3，仓内 [S3 测试](../backend/tests/test_original_storage.py)使用模拟客户端。真实桶的权限、连接和生命周期仍待联调。
- [云算力提供方](../backend/src/portrait_craft/compute/cloud_provider.py)读取 `PORTRAIT_CRAFT_CLOUD_URL` 和 `PORTRAIT_CRAFT_CLOUD_TOKEN` 或本地设置。启用后可能发送图像、蒙版和参数。区分[独立 PyTorch Worker](../cloud_worker/README.md)与[后端 GPU 服务](../deploy/gcp-gpu-worker/README.md)的令牌、请求格式和可用接口。
- [代理](../backend/src/portrait_craft/agent/runner.py)可配置 `PORTRAIT_CRAFT_AGENT_BASE_URL`、`PORTRAIT_CRAFT_AGENT_API_KEY`、`PORTRAIT_CRAFT_AGENT_MODEL`。配置远端前确认数据去向。[遥测](../deploy/oracle-telemetry/README.md)默认为关闭，启用后仅发送限定字段的导出统计，不采集照片、配方、路径或 EXIF。
- [官网](../website)展示各平台安装包与社区预设。[反馈 Worker](../website/worker/src/index.ts)接收 `POST /api/feedback` 并可向 GitHub 提交 issue。请勿在反馈中提供密钥或私人照片。

## 构建与测试基线

[工作流目录](../.github/workflows)在 `9dbab24` 有 22 份 YAML，含 18 份手动 Mac 工作流，以及 CI、Windows/Android 发布、独立 APK 和 Pages 各一份。Windows 和 macOS 的打包入口见[根目录构建说明](../README.md)，Android 见[移动端构建流程](../apps/mobile/README.md)。Store 走[独立 MSIX 流程](windows-store.md)。[CI](../.github/workflows/ci.yml) 对 main 和 beta 的推送及目标为这两条分支的 PR 执行 7 个任务，没有单独的 Markdown 检查。

以下结果来自 [9dbab24 的 Linux CI 日志](https://github.com/chenhaolove89/portrait-craft/actions/runs/52939615773)。文件数按该提交统计。测试定义、参数化收集项与执行结果分开计数。

| 测试范围 | 源码规模 | 该次 CI 结果或命令 |
| --- | --- | --- |
| Python 后端 | `backend/tests` 有 121 个 `test_*.py`，静态统计 1,254 个 `test_` 函数及方法 | Ruff 通过。pytest 收集 1,996 项，收集时另跳过 1 项。最终 1,941 通过、56 跳过、3 条警告。 |
| 桌面 / 移动前端 | 86 / 2 个 Vitest 文件 | 各目录 `npm ci`、`npm run typecheck`、`npm test`、`npm run build`。分别 561 / 44 项通过。 |
| Tauri Rust | 桌面 4 个、移动 1 个含测试的 Rust 文件 | 在两个 `src-tauri` 目录分别执行 `cargo test --lib`，22 / 3 项通过。 |
| Android 协议 | 1 个 [Kotlin 测试文件](../apps/mobile/android-bridge-tests/CameraProtocolAndFtpTests.kt)，6 组 | JVM 协议及 FTP 检查通过，未覆盖全套真机和相机组合。 |
| Go tsnet | 4 个 `_test.go` 文件 | 在 `native/tsnet-bridge` 运行 `go test -v ./...`，15 项通过，另构建并自检侧车。 |
| 官网与反馈 Worker | 两个 npm 项目 | 官网构建、Worker 类型检查通过。官网另有 [8 项下载规则测试](../website/scripts/downloads.test.mjs)，需在 `website` 手动执行 `npm test`。 |

另外两套独立检查从仓库根目录执行。它们验证选包与 MSIX 校验逻辑。安装、公证、上架和实体设备验收仍需对应环境。

```powershell
python -m unittest discover -s .github -p test_prepare_mac_preview.py
python -m unittest discover -s scripts -p test_package_windows_store.py
```

## 历史规划

[商业对标](commercial-benchmark-roadmap.md)、[多通道联机](embedded-tailscale-tsnet-roadmap.md)、[多品牌相机](multi-camera-tether-roadmap.md)、[预设生态](open-preset-ecosystem-roadmap.md)与[项目工作流](project-workflow-roadmap.md)保留原阶段目标和验收设想。查阅时请先看各页开头的现状说明。
