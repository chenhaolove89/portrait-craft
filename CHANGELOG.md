# Portrait Craft 更新记录

日期采用 GitHub Releases 的 UTC 发布时间。版本标题链接到发布页，安装前请按平台核对附件和校验文件。源码版本相同的构建也可能来自不同提交。

## Unreleased · main

- **遥测隐私**。默认关闭，启用后只允许 v2 导出统计。停用训练图片上传，旧训练模式回到关闭，旧队列不发送。甲骨文接收端要求独立读写令牌，新增域名、请求、配额及存储保护。升级前按[迁移指南](deploy/oracle-telemetry/README.md)先更新服务和代理。
- **云端推理**。两种 Worker 强制校验强令牌，独立 Worker 默认按许可标签筛选，仅声明有执行器的槽位。Cloud Run 默认使用私有 IAM 和固定版本的 Secret Manager 引用。
- **官网**。修正中英文内置模型来源及预览帧率说明。

[9dbab24](https://github.com/chenhaolove89/portrait-craft/commit/9dbab24a18b9a28c7741785857f8974b71936d1c) 于 2026-12-31 合入 [PR #51](https://github.com/chenhaolove89/portrait-craft/pull/51)。截至 2027-01-01，应用仍标为 `0.4.2-beta.2`，Python 为 `0.4.2b2`。没有以本次合并为来源的新安装包。

- **人像与交付**。合入人像修复、高清局部预览、取色、调色与保护蒙版的协调处理，中性灰纹理上传失败后可以重试。保留批量处理和导出改进。
- **Apple Silicon**。并入 Metal、MLX、Core ML 推理路径、预览缓存、模型检测和打包工具。Mac 专项工作流改为手动触发，复验时锁定同一提交的成功构建并核对 DMG、版本及引擎摘要。详见 [Mac 验收记录](docs/apple-silicon-gpu.md)。
- **Microsoft Store**。新增独立的 Tauri 配置、Rust 功能开关和 [x64 MSIX 构建与校验流程](docs/windows-store.md)。尚未绑定 Partner Center 身份、运行 WACK 或上架。

## [mac-metal-0.4.2-beta.2-b7b9d2e4](https://github.com/chenhaolove89/portrait-craft/releases/tag/mac-metal-0.4.2-beta.2-b7b9d2e4) · 2026-12-30

独立的 Apple Silicon 人像滑块测试版，要求 macOS 14.5+。临时签名，未获 Developer ID 签名或 Apple 公证。附件有 arm64 DMG、中文说明和 `SHA256SUMS.txt`。

- 修复拖动时提前发起精修的问题。复用人脸、肤区和部分修补结果，改善美白快览与精修的衔接。GitHub 7 GiB M1 虚拟机上的样片结果见发布页，16 GB 和 32 GB 实体机仍待验收。
- [PR #50](https://github.com/chenhaolove89/portrait-craft/pull/50) 将官网 Mac Beta 入口切至此构建。此前有 [071e6ea1 GPU 测试版](https://github.com/chenhaolove89/portrait-craft/releases/tag/mac-metal-0.4.2-beta.2-071e6ea1) 和 [12 月 28 日的独立预览版](https://github.com/chenhaolove89/portrait-craft/releases/tag/mac-preview-0.4.2-beta.2)。[PR #48](https://github.com/chenhaolove89/portrait-craft/pull/48) 与 [#49](https://github.com/chenhaolove89/portrait-craft/pull/49) 建立了分平台的正式版与测试版下载入口。

## [v0.4.2-beta.2](https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.4.2-beta.2) · 2026-12-28

Windows x64 NSIS EXE 和 Android arm64 APK，标签指向 `26fdb4e`。本次发布没有 MSI 或 DMG。

- 按照片保存手机编辑，合并桌面自动保存期间的新上传，保留迟到配方的撤销记录。
- 修正人脸形变后的选区错位，改善暖棕色斑保护，按需加载衣物蒙版。
- 支持补导缺失成片、恢复交付清单，分阶段加载图库与精修工具，检查多文件权重并支持续传。
- 发布说明记录了一张原片在仅显示衣物的原尺寸预览中轻微偏色，导出 16 位 PNG 未受影响。请用副本验证预览和导出。

## [v0.4.2-beta.1](https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.4.2-beta.1) · 2026-12-25

测试分支包含 [02b1a53](https://github.com/chenhaolove89/portrait-craft/commit/02b1a53) 的个人开源版统一改动，以及后端、桌面、网络桥和移动端修正。当前主仓的版本策略见 [edition.py](backend/src/portrait_craft/core/edition.py)。

## [v0.4.1](https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.4.1) · 2026-12-25 · Stable

[PR #47](https://github.com/chenhaolove89/portrait-craft/pull/47) 将 beta.7 提升为正式版，标签指向 `c8fb551`。此前 [#44](https://github.com/chenhaolove89/portrait-craft/pull/44)、[#45](https://github.com/chenhaolove89/portrait-craft/pull/45)、[#46](https://github.com/chenhaolove89/portrait-craft/pull/46) 引入双通道更新、官网 Beta 下载与同源发布快照。

首批附件含 Windows x64 EXE、MSI 和 Android arm64 APK。12 月 28 日在同一发布页增补 Mac arm64 DMG 和 `SHA256SUMS_macOS.txt`。当前主仓的统一版本策略晚于该稳定版源码。

## 较早的正式版

| 发布日期 | 版本 | 主要变更 |
| --- | --- | --- |
| 2026-12-14 | [v0.4.0](https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.4.0) | 扩展本地模型与云端槽位，加入内置 ONNX 算子、CUDA 运行时和本地视觉语言模型管理。[版本差异](https://github.com/chenhaolove89/portrait-craft/compare/v0.3.0...v0.4.0) |
| 2026-12-11 | [v0.3.0](https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.3.0) | 接入 BeautyGRPO、重打光、串行调度和可选自管 GPU 服务。 |
| 2026-12-10 | [v0.2.2](https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.2.2) | 调整图标与界面，扩展 AI 感知和按需 APK 构建。 |
| 2026-12-09 | [v0.2.1](https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.2.1) | 改进 OTG/PTP 取景与拍摄传输。 |
| 2026-12-09 | [v0.2.0](https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.2.0) | 加入 Android Sony USB 联机拍摄工作流。 |
| 2026-12-09 | [v0.1.0](https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.1.0) | 首次发布桌面修图工作台、本地人像处理及批量工作流。 |

完整发布列表及历史测试包见 [GitHub Releases](https://github.com/chenhaolove89/portrait-craft/releases)。
