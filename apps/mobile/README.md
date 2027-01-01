# Portrait Craft Mobile

Android 客户端使用 Tauri 2、React 18、TypeScript 和 Vite 6。公开安装包在 [v0.4.1 正式版](https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.4.1)与 [v0.4.2-beta.2 测试版](https://github.com/chenhaolove89/portrait-craft/releases/tag/v0.4.2-beta.2)。选择带版本号的 `arm64-v8a.apk`，核对同一发布页的 `SHA256SUMS.txt`。主仓 `9dbab24` 与 Beta 版本号相同，尚未重新发包，详见[更新记录](../../CHANGELOG.md)。

## 本地与远程工作流

- **本地调色**。导入照片后可使用 WebGL2 调整曝光、色温、HSL 和暗角等参数，再导出成片。预览帧率及可处理尺寸取决于手机和 WebView。请保留相机原片与项目备份。
- **工作站精修**。在桌面[手机联机面板](../desktop/src/components/MobileP2pDialog.tsx)启用连接，手机在[连接面板](src/components/HomeRigConnectSheet.tsx)使用统一配对码。连接后确认主机和所用通道。远程预览、导出或项目同步可能发送照片和配方。配对码含密钥，请勿公开，泄漏后从桌面轮换。
- **跨端项目**。[客户端](src/services/homeRigClient.ts)调用[手机接口](../../backend/src/portrait_craft/api/remote_mobile.py)，支持项目同步、照片归档、WebP 预览和原尺寸成片下载。文件超过 4 MiB 时默认尝试分片上传，默认每片 2 MiB。后端单张上传上限为 80 MiB。先让两端自动校时并用副本试传。迟到的手机配方可在桌面撤销历史中检查。

| 配对方式 | 条件 |
| --- | --- |
| `PCM3:` 统一配对 | 按票据和设备能力选择局域网、系统 Tailscale、内嵌 tsnet 或备用 iroh。首次使用内嵌网络可能需要登录。 |
| `PCM2:` | 备用 iroh 隧道，可能直连或经中继。连接质量取决于 NAT 和网络环境。 |
| `PCM1:` | 兼容旧式主机地址和令牌。工作站回环接口 `GET /api/remote/pairing-info` 需要管理员授权和已配置的令牌才能生成有效码。 |

内嵌通道受[手机接口允许列表](../../native/tsnet-bridge/internal/policy/route_allowlist.go)限制。不要将桌面管理端口暴露到公网。开发时如需单独调试 iroh，先在电脑的 `backend` 目录运行 `uv run portrait-craft serve --host 127.0.0.1 --port 8765`，另开终端在仓库根目录运行下列命令。使用独立桥时核对实际端口和令牌。

```powershell
cargo run --manifest-path apps/mobile/src-tauri/Cargo.toml --bin p2p-host-bridge -- --backend 127.0.0.1:8765
```

## 相机与传输

[USB 调度](android-bridge/SonyPtpUsbDriver.kt)通过 [CameraSessionAdapter](android-bridge/CameraSessionAdapter.kt)选择 Sony、Canon、Nikon、Fujifilm、Panasonic 或通用 PTP 适配器。使用支持数据传输的 OTG 连线，按相机说明设置 USB 模式并允许设备访问。逐项验证取景、快门、文件下载和断线恢复。各品牌的适配代码和 JVM 测试不能保证具体机型与固件支持全部功能。

[内嵌 FTP](android-bridge/EmbeddedFtpReceiver.kt)适合相机向手机主动传图。仅在可信局域网启用，按屏幕显示填写地址、端口和账号。默认从 2121 探测到 2129，支持被动上传，拒绝远程读取和删除。普通 FTP 没有传输加密，拍摄结束后请关闭接收器。

## 前端开发

仓库根目录起步，使用 Node.js 22 与 npm。浏览器模式只能验证网页功能。相机权限、USB、原生网络桥和 APK 更新需在 Android 上检查。

```powershell
cd apps/mobile
npm ci
npm run typecheck
npm test
npm run build
npm run dev -- --host 127.0.0.1
```

打开 `http://127.0.0.1:1430`。未指定 host 时，[Vite](vite.config.ts)默认使用 `TAURI_DEV_HOST` 或 `0.0.0.0`。仅在可信网络内开放局域网预览。

## Android arm64 构建与签名

[独立 APK 工作流](../../.github/workflows/mobile-apk.yml)需手动触发。[发布工作流](../../.github/workflows/release.yml)同时构建 Windows 与 Android。两者的 Android 构建使用 JDK 17、SDK 35、Build Tools 35.0.0、NDK 27.2.12479018、Rust Android 目标和 [Go 工具链](../../native/tsnet-bridge/go.mod)。

下列 Bash 命令从仓库根目录运行。先配置好 SDK、NDK、Java 和 Go 环境。[AAR 构建脚本](../../native/tsnet-bridge/scripts/build_android_aar.sh)会安装 gomobile 工具并可能更新 Go 模块文件。首次初始化后，再通过[准备脚本](scripts/prepare_android_project.mjs)同步桥接文件、Manifest 权限和 Gradle 设置。

```bash
rustup target add aarch64-linux-android
bash native/tsnet-bridge/scripts/build_android_aar.sh
cd apps/mobile
npm ci
if [ ! -d src-tauri/gen/android ]; then
  npx tauri android init --ci --skip-targets-install
fi
npm run android:prepare
npm run android:build -- --apk --target aarch64 --ci
```

真机调试可在 `apps/mobile` 运行 `npm run android:dev`。本地构建后还需对发布 APK 做对齐、签名和证书校验。

- 发布构建使用 `ANDROID_KEYSTORE_BASE64`、`ANDROID_KEYSTORE_PASSWORD`、`ANDROID_KEY_ALIAS`。`ANDROID_KEY_PASSWORD` 可选，建议固定 `ANDROID_SIGNING_CERT_SHA256` 校验证书。保管好签名材料，升级要求证书匹配。
- 手动工作流可从 `portrait-craft-android-apk` 工件取包。仅当未指定 `release_tag` 且显式开启 `allow_ephemeral_sign` 时允许临时签名，生成的调试包不能保证跨次升级。
- [常规 CI](../../.github/workflows/ci.yml)检查移动前端、Rust 和 [Kotlin 协议与 FTP 测试](android-bridge-tests/CameraProtocolAndFtpTests.kt)。完整 APK 打包、签名和设备验收另行执行。
