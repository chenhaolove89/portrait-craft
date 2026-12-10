# Portrait Craft Mobile (`apps/mobile`)

与桌面版 `apps/desktop` 同级的移动端工程，基于 **Tauri 2 (Android-ready) + React 18 + TypeScript + Vite 6**，采用 **端侧 WebGL2 离线暗房 + 家庭电脑私有算力协同 (BYOC)** 双引擎架构：

- **手机本地离线模式（零网络依赖）**：选中手机相册照片后直接在端侧 WebGL2 60fps 实时调色（曝光 / 对比度 / 高光 / 阴影 / 白场 / 黑场 / 开尔文色温 / 色调 / 自然饱和度 / 饱和度 / 8 色 HSL / 暗角）、导入 Lightroom `.xmp` 预设并离线高清导出，全程不上传任何第三方云端。
- **家庭工作站满血 AI 模式（BYOC 私有算力）**：使用家里电脑生成的 `PCM1:` 配对码（或局域网 / Tailscale / ZeroTier IP + Token）连接家中运行的 Portrait Craft 后端：
  - **手机传图家里修**：将手机照片安全上传到家里电脑的 `_mobile_remote/inbox` 暂存区，由家中独立显卡运行全套人像精修管线（中性灰磨皮 / 祛斑祛痘 / 眼袋法令纹 / 牙齿美白 / 白发转黑 / 手部美肤 / 影棚背景修复），手机端实时拉取低流量 WebP 精修预览并下载全尺寸成片。
  - **远程遥控家里硬盘**：直接输入家中硬盘的照片目录路径，浏览并远程精修相机 RAW 原片，手机零存储压力。

## 1. 本地浏览器快速预览（无需 Android SDK）

```powershell
cd d:\portrait-craft\apps\mobile
npm install
npm run dev
```

打开 `http://localhost:1430`（或在手机浏览器访问同一局域网下的 `http://<你的电脑IP>:1430`）即可触屏体验。

## 2. 家里电脑开启异地 P2P 打洞算力服务（无需公网 IP / 端口映射）

移动端原生 Rust 层已内置 **`iroh` QUIC P2P NAT 打洞隧道**（优先 UDP 打洞直连，严苛对称型 NAT 自动切端到端加密中继保底，也支持填写自建私有中继 URL）。家里电脑的 Python 后端依然只需安全绑定本机 `127.0.0.1:8765`，无需暴露到公网或局域网：

1. 启动家里电脑本地后端（桌面版自带或在 `backend/` 运行 `uv run portrait-craft serve --host 127.0.0.1 --port 8765`）；
2. 在家里电脑运行内置的 P2P 打洞宿主桥（持久化电脑公钥与高强度 Token，打印 `PCM2:...` 配对码）：

```powershell
cargo run --manifest-path apps/mobile/src-tauri/Cargo.toml --bin p2p-host-bridge
```

3. 在手机客户端（Android APK 或 Tauri 桌面壳）打开「家庭算力」面板，扫码或粘贴 `PCM2:...` 配对码即可在户外 4G/5G 直接打洞连回家里电脑修图（旧版 `PCM1:` 局域网/直连配对码仍向下兼容）。

## 3. Android 真机打包与调试（云端免环境自动打包 / 本地打包）

### 方式 A：GitHub Actions 免环境一键打已签名 `.apk`（推荐）
- 在仓库 **Actions → Build Android Mobile APK → Run workflow** 手动触发（`.github/workflows/mobile-apk.yml` 为按需手动触发，推送 `main` 不会自动构建 APK），云端自动初始化 Android 工程、注入相机/USB OTG/回环隧道权限、编译 `arm64-v8a` Release APK 并通过 `zipalign + apksigner` V2/V3 签名，完成后直接在 Artifact 下载 `Portrait-Craft-Mobile_<version>_arm64-v8a.apk` 传手机安装即可。
- 发布 `v*` Tag 时，`.github/workflows/release.yml` 会自动将 Windows 安装包与已签名 Android `.apk` 同步发布到 GitHub Release。
- **正式签名与升级连续性（强校验）**：
  - 正式发布工作流（`release.yml`）与带 `release_tag` 的 `mobile-apk.yml` **强制要求**在仓库 Secrets 配置固定签名密钥（`ANDROID_KEYSTORE_BASE64`、`ANDROID_KEYSTORE_PASSWORD`、`ANDROID_KEY_ALIAS`，可选 `ANDROID_KEY_PASSWORD`），并建议配置 `ANDROID_SIGNING_CERT_SHA256` 锁定证书指纹；缺密钥或指纹不匹配将直接构建失败，绝不静默生成临时证书。
  - `mobile-apk.yml` 仅在无 `release_tag` 且手动勾选 `allow_ephemeral_sign` 时才允许生成 `_ephemeral-debug.apk` 测试包。
  - **版本升级说明**：`v0.1.0` 与 `v0.2.x` 使用了不同签名证书，从 `v0.1.0` 升级至 `v0.2.x+` 需先卸载旧版再安装；`v0.2.0` 及以后各版本已固定统一证书，支持原位覆盖升级。

### 方式 B：本地 Android Studio / NDK 打包

前置条件（首次本地打包需安装）：
1. JDK 17、Android Studio（含 Android SDK Platform 35 与 NDK r27+），配置 `ANDROID_HOME` 与 `NDK_HOME`；
2. 安装 Rust Android 目标：`rustup target add aarch64-linux-android`；
3. 初始化（自动执行 `scripts/prepare_android_project.mjs` 注入权限）并构建：

```powershell
cd d:\portrait-craft\apps\mobile
npm run android:init
npm run android:dev      # USB 连接安卓真机调试
npm run android:build    # 打包发布 APK / AAB
```

> **索尼 ZV-E10 / UVC 实时取景接线与权限说明**：
> - **单根 Type-C 直连（视频档）**：ZV-E10 拨至视频档 → `MENU → USB 流式传输` → Type-C 线直连安卓手机，在顶部点击「相机取景」自动识别 UVC 画面并实时套用调色预设（支持峰值对焦、斑马纹、九宫格与定格抓拍）。
> - **拍照档边取景边拍 RAW**：使用 ZV-E10 Micro-HDMI 口接微型 Type-C HDMI 采集头插手机（全档位 1080p 通用）。
> - 执行 `npm run android:init` 后，如需在安卓安装包中开启外接 UVC 相机权限，请在生成的 `AndroidManifest.xml` 中确认包含 `android.permission.CAMERA` 与 `<uses-feature android:name="android.hardware.usb.host" android:required="false" />`。

## 4. 校验与测试

```powershell
cd d:\portrait-craft\apps\mobile
npm run typecheck
npm test
npm run build
```
