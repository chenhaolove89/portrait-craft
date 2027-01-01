[English](README.md) | 简体中文 | [日本語](README.ja.md)

# Portrait Craft

[![Release](https://img.shields.io/github/v/release/chenhaolove89/portrait-craft)](https://github.com/chenhaolove89/portrait-craft/releases/latest)
[![CI](https://github.com/chenhaolove89/portrait-craft/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/chenhaolove89/portrait-craft/actions/workflows/ci.yml)
[![License Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

Portrait Craft 是一款**默认本地处理的非破坏性人像精修工具**，支持 Windows、Apple 芯片 Mac 和 Android。导入整组照片，比较连拍、逐人精修，再将成片批量导出到独立目录。Android 可以在设备上编辑，也能配对桌面电脑处理高负载任务。重复工作可用 [CLI 或 MCP](#引擎与自动化) 自动执行。

[官网下载](https://chenhaolove89.github.io/portrait-craft/zh-CN/#download) · [GitHub 发布页](https://github.com/chenhaolove89/portrait-craft/releases) · [获取帮助](SUPPORT.md#简体中文) · [参与贡献](CONTRIBUTING.md#简体中文)

[![Portrait Craft 肤质宣传片中的窗边人像](website/public/assets/window-light.jpg)](website/public/videos/promo-trueskin.mp4)

*取自仓库内的[原版宣传片](website/public/videos/promo-trueskin.mp4)。* 如果它帮你完成了一组交付，欢迎给仓库点一颗 Star。

## 下载与安装

官网和 README 提供英文、简体中文和日文。**下列桌面与 Android 发布版目前以简体中文界面为主**，客户端的其他语言仍在完善。

| 发布渠道（2027-01-01） | Windows x64 | Apple 芯片 Mac | Android arm64 |
| --- | --- | --- | --- |
| [稳定版 v0.4.1](https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.4.1) | NSIS EXE 或 MSI | Personal DMG，macOS 14.0 以上 | APK |
| [测试版 v0.4.2-beta.2](https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.4.2-beta.2) | NSIS EXE | 见独立预览版 | APK |
| [独立 Mac Metal 预览版 b7b9d2e4](https://github.com/chenhaolove89/portrait-craft/releases/tag/mac-metal-0.4.2-beta.2-b7b9d2e4) | — | Preview DMG，macOS 14.5 以上 | — |

- **Windows** — 选一个安装程序，内含引擎和 Go 桥接程序。用真实文件名替换示例，执行 `Get-FileHash .\installer.exe -Algorithm SHA256`，与同版 `SHA256SUMS.txt` 核对后安装。
- **Mac** — [稳定版](https://github.com/chenhaolove89/portrait-craft/blob/mac-stable-0.4.1/docs/apple-silicon-gpu.md)用 `SHA256SUMS_macOS.txt` 核对。测试人像滑块时，从**同一个 Metal 预览发布页**下载 DMG 和 `SHA256SUMS.txt`，在下载目录执行 `shasum -a 256 -c SHA256SUMS.txt`，再把应用拖入“应用程序”。两个版本均为临时签名，未经 Developer ID 签名或 Apple 公证。来源不明或校验不符时请停止安装。详见 [Mac 预览版说明](docs/apple-silicon-gpu.md)。
- **Android** — 下载带版本号的 `arm64-v8a.apk`，核对 SHA-256 后安装。另一份 APK 是便捷下载别名。跨端编辑时请同时更新两端，测试前备份项目并使用副本。

[更新日志](CHANGELOG.md)记录开发进展，`main` 可能包含尚未发布的改动。[Microsoft Store 打包](docs/windows-store.md)仍在准备中。

## 从拍摄到交付

| 环节 | 功能 |
| --- | --- |
| 整理 | 导入文件或目录，关联 RAW，分组连拍，检查清晰度和闭眼，比较人脸、评分并保存项目版本。 |
| 调整 | 用 rawpy/LibRaw 显影，组合预设与个人配方，结合画笔和区域蒙版调整肤质、光线、衣物与背景。`child_safe` 限制塑形和磨皮。 |
| 检查 | 对比原图、交互预览和渲染结果。拖动时的预览是近似效果，导出前请查看原生分辨率局部。 |
| 输出 | 批量同步、参考追色、导出 3D LUT、排版证件照。队列支持 JPEG、PNG、TIFF、WebP，16 位输出请用 PNG 或 TIFF。可查看交付清单并补齐缺失文件。 |
| 联机 | [Android](apps/mobile/README.md) 支持移动项目、USB 相机适配和 FTP 导入。可选配对桌面、审片链接和账号协作。请先确认相机、固件与连接方式。 |

桌面端使用 React 18、WebGL2、Tauri 2 和 Python 3.12。可选 PhotoCraft 分层 PSD 交接或 darktable 外部 RAW/XMP 处理，自定义路径使用 `PHOTOCRAFT_CLI` 和 `DARKTABLE_CLI`。详见[架构与使用指南](docs/architecture-and-usage.md)。

## 模型与许可

本仓库构建开源[个人版](backend/src/portrait_craft/core/edition.py)。个人模型、FiveK 相关算子与实验性生成路径仍需要合适的硬件、运行时、权重和使用授权。

| 来源 | 内容（`9dbab24` 快照） |
| --- | --- |
| [随仓库提供的权重](backend/src/portrait_craft/models/README.md) | 13 个 ONNX 微模型和 1 个 SigLIP 2 IQA 头，合计 11.85 MiB |
| [MediaPipe 基础资源](backend/src/portrait_craft/retouch/foundation_models.py) | 桌面打包脚本另行下载并校验 5 个文件 |
| [基础清单](backend/src/portrait_craft/ai_runtime/models_manifest.json) | 35 项，标记为 `commercial_safe` |
| [个人清单](backend/src/portrait_craft/ai_runtime/personal_models_manifest.json) | 28 项，含有条件许可、非商业与云端选项 |
| [扩展 ONNX](backend/src/portrait_craft/ai_runtime/extended_onnx_manifest.json) | 14 项，标记为 `personal_non_commercial` |

在桌面模型中心检查硬件并安装推荐包。清单包含变体及重叠 ID，部分模型需要多个文件或独立运行时。Apple 芯片预览测试中，Pro、Pro Max、Ultra 各覆盖 14 项功能，其中 12 项用 MLX，2 项用 CPU。测试使用 7 GiB 内存的 GitHub M1 虚拟机，实体 16 GB、32 GB 设备仍待验证。

代码适用 [Apache-2.0](LICENSE)。使用或分发权重前请查阅[第三方条款](THIRD_PARTY_LICENSES.md)与[模型声明](backend/src/portrait_craft/models/NOTICE.md)。[配对肤质模型实验](docs/skin-model/README.md)已暂停。

## 源码开发

准备 Python 3.12、[uv](https://docs.astral.sh/uv/)、Node.js 22、npm、稳定版 Rust 和 [Tauri 依赖](https://v2.tauri.app/start/prerequisites/)。打包另需 [go.mod](native/tsnet-bridge/go.mod) 指定的 Go 版本。以下命令从仓库根目录开始，按需替换照片路径。

### 引擎与自动化

```powershell
cd backend
uv sync --frozen --dev
uv run portrait-craft doctor
uv run portrait-craft inspect D:\Photos\Shoot --recursive
uv run portrait-craft cull D:\Photos\Shoot --apply --strategy best_per_burst --json
uv run portrait-craft batch D:\Photos\Shoot D:\Exports\Shoot --preset natural_family --compute local --format tiff --bit-depth 16
uv run portrait-craft benchmark D:\Photos\Shoot --preset commercial_portrait --json
```

复用导出的配方可用 `batch --recipe`，参考追色可用 `--reference` 搭配 `--match-strength 0.75 --protect-skin`。将成片写入源目录以外的位置。桌面端自行管理后端连接，独立服务或 MCP 客户端可在 `backend` 中按需运行以下一条命令。

```powershell
uv run portrait-craft serve --host 127.0.0.1 --port 8765
uv run portrait-craft mcp --read-root D:\Photos --write-root D:\Exports
```

`serve` 提供 FastAPI 和 WebSocket，MCP 默认使用 stdio。HTTP 认证与客户端配置见 [CLI 与 MCP 参考](docs/architecture-and-usage.md)。

### 构建与检查

| 目标 | 操作 |
| --- | --- |
| 桌面 | 在 `apps/desktop` 依次运行 `npm ci`、`npm run typecheck`、`npm test`、`npm run build`，开发启动用 `npm run tauri dev`。 |
| Python | 在 `backend` 同步依赖后执行 `uv run ruff check src tests`。Linux CI 的 CPU PyTorch 安装和测试命令见[测试说明](README.md#desktop-and-tests)。 |
| Windows | 在根目录运行 `pwsh -File scripts/build_offline_installer.ps1`，仅构建引擎时加 `-SidecarOnly`。 |
| macOS | 在根目录运行 `bash scripts/build_offline_installer_macos.sh`，仅构建引擎时加 `--sidecar-only`。另有[预览构建](.github/workflows/mac-preview.yml)。 |
| Android | 按[移动端指南](apps/mobile/README.md)准备 SDK/NDK、tsnet AAR、桥接与签名。 |
| 官网 | 在 `website` 执行 `npm ci`、`npm test`、`npm run build`，在 `website/worker` 单独执行 `npm ci`、`npm run typecheck`。 |

打包前请安装桌面依赖。打包脚本需要联网获取基础资源。[发布流程](.github/workflows/release.yml)负责 Windows 和 Android，[Mac 稳定版](.github/workflows/mac-stable.yml)、Mac 预览版和[单独 APK](.github/workflows/mobile-apk.yml)各有独立流程。[Pages](.github/workflows/pages.yml) 构建官网与同源发布快照。

## 网络与社区

模型就绪后可离线编辑。下载模型和检查更新会联网。主动启用远程处理、云端推理、审片或分享时，照片可能发送给所选服务和接收方。遥测默认关闭，可选导出统计不含照片内容、路径、EXIF 或配方。参见[云 GPU](cloud_worker/README.md)、[Google Cloud 部署](deploy/gcp-gpu-worker/README.md)与[遥测接收端](deploy/oracle-telemetry/README.md)。

[获取帮助](SUPPORT.md#简体中文) · [翻译问题](https://github.com/chenhaolove89/portrait-craft/issues/new?template=translation.yml) · [贡献指南](CONTRIBUTING.md#简体中文) · [行为准则](CODE_OF_CONDUCT.md#简体中文) · [安全报告](SECURITY.md#简体中文)

私下联系请使用官网私密反馈。GitHub 议题和投稿预设均公开，请先检查名称、描述、元数据和照片授权。
