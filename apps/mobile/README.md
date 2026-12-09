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

## 2. 家里电脑开启远程私有算力服务

在家里电脑设置 >= 32 位高强度访问密钥并监听局域网（或 Tailscale 虚拟局域网）：

```powershell
cd d:\portrait-craft\backend
$env:PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN = "请替换为至少32位随机高强度密钥字符串_例如openssl_rand_hex_24"
uv run uvicorn portrait_craft.api.app:app --host 0.0.0.0 --port 8765
```

然后在**家里电脑本机**访问 `http://127.0.0.1:8765/api/remote/pairing-info`（该接口强制仅允许本机回环访问，不会向局域网泄露配对码），复制返回的 `PCM1:...` 配对码粘贴到手机端「家庭算力」面板即可一键绑定。

> **远程外网访问建议**：切勿直接把 8765 端口裸露到公网，推荐在家里电脑和手机同时安装 Tailscale / ZeroTier / WireGuard 组成点对点加密私有局域网，配对码会自动识别 `100.64.x.x` 节点地址。

## 3. Android 真机打包与调试（Tauri 2 Android）

前置条件（首次打包需安装）：
1. JDK 17、Android Studio（含 Android SDK Platform 34+ 与 NDK r26+），配置 `ANDROID_HOME` 与 `NDK_HOME`；
2. 安装 Rust Android 目标：`rustup target add aarch64-linux-android armv7-linux-androideabi x86_64-linux-android`；
3. 初始化并构建：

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
