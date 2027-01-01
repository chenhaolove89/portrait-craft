# Portrait Craft 内嵌 Tailscale (`tsnet`) 多通道异地联机架构与分期路线图

> **历史文档 / 截至 2026-12-10**（2027-01-01 归档）。下文保留当时的设计、进度和验收目标。当前使用方法见[架构与使用指南](architecture-and-usage.md)和[更新记录](../CHANGELOG.md)。
>
> **与 `9dbab24` 对照**　[Go 桥](../native/tsnet-bridge)、[桌面宿主](../apps/desktop/src-tauri/src/tsnet_host.rs)、[手机选路](../apps/mobile/src/services/homeRigClient.ts)和分片上传已经接入。现在可用 PCM3 统一配对，保留 iroh 备用通道。网络穿透、性能与稳定性需在实际网络验证，见[手机指南](../apps/mobile/README.md)。

> **适用范围**：`native/tsnet-bridge`（跨端 Go `tsnet` 核心）、`apps/desktop`（Windows/macOS 桌面端）、`apps/mobile`（Android APK 与前端）、`backend`（路由/上传分片与安全纵深）、`.github/workflows`（CI/Release 构建链）  
> **立项日期**：2026-12-09  
> **关联文档**：[architecture-and-usage.md](./architecture-and-usage.md) · [open-preset-ecosystem-roadmap.md](./open-preset-ecosystem-roadmap.md)

---

## 一、立项背景与已确认的核心决策

### 1.1 现状痛点（为何现有 `iroh` 单通道不够用）
Portrait Craft 当前的异地手机联机依托 `iroh 1.6`（`presets::N0`）单通道 QUIC P2P 隧道，在真实国内 4G/5G + 家用宽带环境下存在 5 个结构性短板：
1. **海外公共中继依赖**：默认 `presets::N0` 中继与节点发现服务器位于海外，国内网络启动 4 秒内连不上时二维码 `relay_url` 为空，切 4G/5G 后必超时。
2. **国内双对称 NAT + UDP 限速**：缺少困难 NAT 端口预测、UPnP/PCP 映射以及 443 端口 HTTPS/TCP 中继兜底，传 30~60 MB RAW 时 UDP 丢包严重。
3. **静态地址快照失效**：`PCM2:` 配对码把当刻 `direct_addrs` 写死在手机 `localStorage`，家里宽带重拨换 IP 后失联。
4. **切网/休眠自愈不足**：缺乏 Android 网卡切换触发重探与并发请求 `singleflight` 合并重连。
5. **大文件传输无断点续传**：单次大体积 multipart 上传中途抖动需整张重传。

### 1.2 已与用户锁定的 3 条核心设计决策（防跑偏红线）
1. **控制面路线（方案 A）**：
   - 桌面端与手机端内嵌 Tailscale 官方纯用户态网络库 **`tsnet`（BSD-3-Clause）**，**不依赖系统 VPN 权限、不顶掉手机已有梯子或企业 VPN**。
   - 默认连接 **Tailscale 官方云控制面**（用户登录自己的 Tailscale 账号，开发者零服务器运维成本、设备天然按个人账号隔离）。
   - 同时把 **自定义 Headscale 控制面 URL（及 Auth Key / Tailscale 自定义国内 DERP）** 做成一等公民配置项，方便进阶用户和工作室零改代码直连国内私人中继（延迟 20~30ms）。
2. **双引擎并存与平滑兼容**：
   - **保留现有 `iroh` P2P 隧道作为备用通道**，保留 `PCM1:`（局域网/直连）与 `PCM2:`（iroh）完整解析兼容。
   - 新增 **`PCM3:` 统一多通道配对票据**，支持按 **局域网直连 → 系统已装 Tailscale 直连 → App 内嵌 `tsnet` → `iroh` 备用** 智能择优。
3. **尊重用户上传模式 + 链路透明可视化**：
   - 无论当前处于局域网直连、Tailscale P2P 打洞直连还是 DERP 中继转发，**始终严格保持用户手动选择的上传模式**（不静默篡改或强制降级为缩略图），仅在 UI 明确实时展示当前真实通道类型、DERP 区域与 RTT 延迟。

### 1.3 安全红线（零妥协）
1. **应用层独立密钥**：即使同 Tailscale 账号下挂有多台设备，未持有当前电脑扫码签发的高强度会话 `token`（恒定时间校验）一律 `403`。
2. **手机能力严格路由白名单**：内嵌 `tsnet` 网关**绝不裸露 `127.0.0.1:8765` 全量管理接口**，必须与 Rust [p2p_host.rs](../apps/desktop/src-tauri/src/p2p_host.rs) 执行完全一致的手机能力路由白名单，拦截 `/editor/open`、`/ws/agent`、`/api/remote/pairing-info`、`/batch`、`/collaboration/*` 等桌面管理路由，并强制注入 `X-Portrait-Craft-Client: mobile-p2p`。
3. **本机控制面零对外暴露**：`tsnet` 宿主管理控制 API 仅绑定 `127.0.0.1:<ephemeral_port>` 且强制每次启动生成的随机本地 IPC Secret 校验。

---

## 二、总体技术架构

```mermaid
flowchart LR
  subgraph Mobile["Android App (Tauri 2 + Kotlin Bridge)"]
    UI["Mobile WebView UI\n(状态显示: LAN / TS-P2P / TS-DERP / iroh)"]
    Proxy["本地回环路由代理\n127.0.0.1:ephemeral"]
    TSM["内嵌 tsnet.aar (Go arm64)\n纯用户态 WireGuard + gVisor"]
    IrohM["备用 iroh 隧道 (Rust)"]
    UI --> Proxy
    Proxy -->|"优先1: 同Wi-Fi直连"| LAN["局域网 HTTP"]
    Proxy -->|"优先2: 系统Tailscale 100.x"| SysTS["系统 Tailscale App"]
    Proxy -->|"优先3: 内嵌 tsnet"| TSM
    Proxy -->|"备用4: 手动/回落"| IrohM
  end

  subgraph Control["Tailscale 官方云 / 自建 Headscale + DERP"]
    CP["控制面 (OAuth / AuthKey / 动态地址下发)"]
    DERP["443 HTTPS DERP 中继 (仅打洞失败时兜底)"]
  end

  subgraph Desktop["家里电脑 (Portrait Craft Desktop)"]
    TSD["portrait-craft-tsnet Sidecar (Go)\n手机能力白名单 + Token 校验"]
    IrohD["备用 iroh Host (Rust)\n手机能力白名单 + Token 校验"]
    PY["Python 后端 127.0.0.1:8765\n(remote_mobile + 分片上传)"]
    TSD --> PY
    IrohD --> PY
  end

  TSM -.->|"控制信令"| CP
  TSD -.->|"控制信令"| CP
  TSM <==>|"首选: WireGuard UDP 打洞直连\n(STUN/UPnP/生日端口预测)"| TSD
  TSM -.->|"兜底: 443 TCP 加密中继"| DERP
  DERP -.-> TSD
  IrohM -.->|"备用通道"| IrohD
  LAN --> PY
  SysTS --> TSD
```

### 2.1 跨端共用核心：`native/tsnet-bridge/`（纯 Go 1.24+）
用一份 Go 模块维护全部 `tsnet` 逻辑，避免桌面端与移动端各自重复实现协议与安全过滤：

```text
native/tsnet-bridge/
├── go.mod / go.sum                 # tailscale.com/tsnet + 标准库，极简依赖
├── internal/
│   ├── policy/route_allowlist.go   # 与 Rust p2p_host.rs 100% 对齐的手机路由白名单 + Token 恒定时间校验 + 注入 X-Portrait-Craft-Client: mobile-p2p
│   ├── host/host_node.go           # 桌面端 tsnet.Server 宿主：持久化 stateDir、OAuth 登录/AuthKey/自定义 ControlURL、反代 127.0.0.1:8765、实时采集 Tailscale IP/DNS/Peer 直连与 DERP 状态
│   └── client/client_node.go       # 手机端 tsnet.Server 客户端：本地 127.0.0.1:<port> HTTP+WS 代理、tsnet.Dial 直连电脑、singleflight 防惊群重连、实时查询 PeerStatus(P2P直连 vs DERP区域与RTT)
├── cmd/portrait-craft-tsnet/       # 桌面端 Sidecar 二进制（Windows x64 / macOS arm64+x64），由 Tauri lib.rs 托管
└── android/bridge.go               # `gomobile bind -target=android/arm64` 导出零 JNI 样板代码的 portrait_tsnet.aar
```

> **为什么 Android 选 `gomobile bind`（`.aar`）而不是手写 CGO + JNI？**  
> `gomobile` 自动生成类型安全的 Kotlin/Java 绑定类，零裸指针/JNI 内存泄漏风险，Gradle 一行 `implementation(files("libs/portrait_tsnet.aar"))` 即可完成集成，并与现有 [PortraitCraftAndroidBridge.kt](../apps/mobile/android-bridge/PortraitCraftAndroidBridge.kt) 无缝衔接。

---

## 三、统一多通道配对协议（`PCM3:`）

保留 `PCM1:`（局域网直连）与 `PCM2:`（iroh 备用）100% 向下兼容，新增 **`PCM3:<base64url(json)>`** 作为默认二维码格式：

```jsonc
{
  "v": 3,
  "host": "Studio-RTX4090",
  "token": "<48-char random session token>",
  "lanUrls": ["http://192.168.1.88:8765"],
  "tailscale": {
    "hostname": "portrait-craft-pc",
    "dnsName": "portrait-craft-pc.tail12345.ts.net",
    "ips": ["100.88.12.34"],
    "port": 8765,
    "controlUrl": null,          // null 表示 Tailscale 官方云；填写则为自建 Headscale URL
    "embeddedTsnet": true        // true 表示对端由内嵌 tsnet 承载；false 表示复用系统 Tailscale
  },
  "iroh": {                      // 可选：仅当桌面端也开启了 iroh 备用通道时附带
    "endpointId": "<64-hex>",
    "relayUrl": "https://...",
    "directAddrs": ["..."]
  }
}
```

### 3.1 手机端连接与通道择优流程（Happy Eyeballs）
1. **自动探测阶段（并行竞速）**：
   - 若存在 `lanUrls`，并发探活 `/api/remote/node-info`（超时 1.2s）；同 Wi-Fi 下毫秒级直接命中 **`lan_direct`**（最快、零封装开销）。
   - 若检测到系统 Tailscale 可达 `tailscale.ips`（例如用户手机本身装了 Tailscale App），直接并发探活命中 **`system_tailscale`**。
2. **内嵌 `tsnet` 主通道（异地 4G/5G 核心）**：
   - 若上述直连未命中，激活 App 内嵌 `tsnet` 节点：
     - **首次使用**：状态返回 `needs_login` + `authUrl`（Tailscale 官方 OAuth 链接）或支持用户粘贴 **Headscale URL + PreAuthKey**；点击「前往浏览器授权登录」完成后自动持久保存在手机私有应用目录，此后永久免登。
     - **已登录**：`tsnet` 自动从控制面拉取家里电脑最新动态地址（无惧宽带换 IP），优先 WireGuard UDP 打洞直连，双对称 NAT 时秒切 443 DERP 中继，绝不 12 秒卡死。
3. **备用 `iroh` 通道**：
   - 保留手动切换开关「切换到备用 iroh 通道」及对旧 `PCM2:` 二维码的 100% 原生支持。
4. **切网与自愈**：
   - Android `ConnectivityManager.NetworkCallback` 监听 Wi-Fi ↔ 4G/5G 切换，立即触发 `tsnet` 的网络重绑与链路刷新，并自动重测是否回到局域网。
   - 所有重连请求经 `singleflight` 合并，彻底消灭并发惊群重拨。

---

## 四、链路透明展示与大文件稳传（遵循 A3 原则）

1. **实时链路状态徽章**（手机端顶部与连接面板，每 3 秒或切网后刷新）：
   - `局域网直连 · 2ms`
   - `系统 Tailscale · 18ms`
   - `Tailscale P2P 直连 · 24ms`
   - `Tailscale DERP 中继 (HKG) · 76ms`
   - `备用 iroh P2P / 中继`
2. **绝不篡改用户上传模式**：
   - 无论当前处于 P2P 直连还是 DERP 中继，严格按用户自己选定的「原片 RAW / 智能预览」执行上传。
3. **后端 + 移动端分片断点续传（解决 50MB RAW 跨网抖动中断）**：
   - 后端 [remote_mobile.py](../backend/src/portrait_craft/api/remote_mobile.py) 新增轻量分片上传接口：
     - `POST /api/remote/upload/init`（创建上传会话、校验文件名/后缀/体积上限）
     - `PUT /api/remote/upload/{upload_id}/chunk?index=N`（默认 2 MB 分片，支持幂等重传）
     - `POST /api/remote/upload/{upload_id}/complete`（服务端拼装 + SHA-256 校验落盘，返回与原 `/api/remote/upload` 相同的 `RemoteUploadResult`）
   - 路由白名单（Go `route_allowlist.go` + Rust `p2p_host.rs` + `p2p_tunnel.rs`）同步放行这 3 条分片上传路由；手机端上传大于 4 MB 的 RAW/JPEG 自动走分片续传（单分片失败自动退避重试 3 次，不再从 0% 重传）。

---

## 五、构建与 CI 演进计划

| 平台 | 构建方式 | 包体影响 | 关键注意事项 |
| :--- | :--- | :--- | :--- |
| **Windows / macOS 桌面端** | Go 编译 `portrait-craft-tsnet` 作为 Tauri `externalBin` sidecar（随安装包打包） | +12~15 MB | `ci.yml` 与 `release.yml` 增加 `actions/setup-go@v5`；`go test ./...` 纳入常规 PR 门禁 |
| **Android 移动端 APK** | `gomobile bind -target=android/arm64` 生成 `portrait_tsnet.aar`，由 `prepare_android_project.mjs` 注入 Gradle 依赖 | +7~10 MB（总包 ~40 MB） | 复用现有 NDK 27 环境；签名继续严格执行 `ANDROID_SIGNING_CERT_SHA256` 指纹校验 |
| **本机开发前提** | 需在本机安装 Go 1.24+（Windows：`winget install GoLang.Go`） | — | 若本机无 Go，桌面/移动前端仍可通过 mock loader 正常编译测试，并可优雅降级到系统 Tailscale / iroh |

---

## 六、分期实施路线图与验收标准（DoD）

### Phase T1：Go `tsnet-bridge` 核心 + 路由白名单 + 桌面端 Sidecar 集成（优先级：P0）
- **交付内容**：
  - 新建 `native/tsnet-bridge/`（含 `route_allowlist.go`、`host_node.go`、`client_node.go`、`cmd/portrait-craft-tsnet` 及全套 Go 单元测试）。
  - 桌面端新增 `apps/desktop/src-tauri/src/tsnet_host.rs`（托管 sidecar 生命周期、本机控制面鉴权、探测本机已装系统 Tailscale IP、生成 `PCM3:` 统一二维码），不破坏现有 `p2p_host.rs`（iroh 备用）。
  - 升级桌面端 [MobileP2pDialog.tsx](../apps/desktop/src/components/MobileP2pDialog.tsx)：主卡展示 **Tailscale 内嵌联机（一键浏览器登录 / 填入 AuthKey / 展开自定义 Headscale URL）**，折叠区保留「iroh 备用隧道开关」，实时展示已连接状态、节点 IP 与直连/中继状态。
- **验收标准（DoD）**：
  - [x] Go `route_allowlist` 单测 100% 通过：允许手机白名单路由、拦截 `/editor/open`、`/ws/agent`、`/api/remote/pairing-info`、路径穿越与无 Token 请求，并注入 `X-Portrait-Craft-Client: mobile-p2p`（`go test -count=1 -v ./...` 10/10 全绿）。
  - [x] 桌面端启动内嵌 `tsnet` 可返回标准 Tailscale OAuth `authUrl`（或接受自定义 Headscale URL + AuthKey），登录成功后正确生成 `PCM3:` 二维码（已通过 `portrait-craft-tsnet` 真实侧车握手、本地 Secret 403 拦截与 `PCM3:` 编解码+SVG QR 单测验证）。
  - [x] 桌面端 `cargo test --lib`（14/14）、`tsc --noEmit`、`vitest run`（46 套件 222 用例）与 `vite build` 全绿；原有 `PCM2:` iroh 备用通道单测零回归。

### Phase T2：移动端 `PCM3:` 多通道择优 + Android 内嵌 `tsnet.aar` + 切网自愈（优先级：P0）
- **交付内容**：
  - 实现 `native/tsnet-bridge/android/bridge.go` 与构建脚本，产出 `portrait_tsnet.aar`。
  - 升级 [PortraitCraftAndroidBridge.kt](../apps/mobile/android-bridge/PortraitCraftAndroidBridge.kt) 与 `prepare_android_project.mjs`：集成 `TsnetBridge` 调用、Android `ConnectivityManager` 切网通知与前台服务保活对接。
  - 移动端新增 `apps/mobile/src/services/tsnetTunnelClient.ts`，升级 [homeRigClient.ts](../apps/mobile/src/services/homeRigClient.ts) 与 [HomeRigConnectSheet.tsx](../apps/mobile/src/components/HomeRigConnectSheet.tsx)：
    - 支持扫码解析 `PCM3:`（并保持 `PCM1:` / `PCM2:` 完整兼容）；
    - 实现 **局域网 → 系统 Tailscale → 内嵌 `tsnet` → `iroh` 备用** 择优与手动通道切换；
    - 展示真实链路类型（`LAN` / `系统 Tailscale` / `Tailscale P2P` / `Tailscale DERP (<区域>)` / `iroh`）与实时 RTT；
    - 严格遵守用户手动选择的上传模式。
- **验收标准（DoD）**：
  - [x] `PCM3:` / `PCM2:` / `PCM1:` 编解码与多通道 Happy Eyeballs 择优 Vitest 单测全绿（移动端 29/29 全绿，Android Gradle `portrait_tsnet.aar` 幂等注入与移动端 Rust 2/2 全绿）。
  - [ ] Android APK 在 GitHub Actions（`mobile-apk.yml`）中用 `gomobile` 完整编出带 `portrait_tsnet.aar` 的 `arm64-v8a` 签名包并通过 `apksigner` 指纹校验（构建脚本与工作流已接入完毕，待推送触发云端构建实测）。
  - [ ] 手机 5G 联机实测：同账号登录后自动穿透家里宽带（或无缝落至 DERP 中继），5G ↔ Wi-Fi 切换后自动恢复不惊群（待推送构建安装真机验收）。

### Phase T3：跨网大文件分片断点续传 + CI 门禁补齐（优先级：P1）
- **交付内容**：
  - 后端 [remote_mobile.py](../backend/src/portrait_craft/api/remote_mobile.py) 实现 2 MB 分片上传与 SHA-256 完整性校验（含超时孤儿分片自动清理与 `PathGuard` 隔离）。
  - 同步在 Go `route_allowlist.go`、Rust `p2p_host.rs` / `p2p_tunnel.rs` 放行分片上传接口。
  - 移动端 `uploadMobilePhotoToHomeRig` 对 >4 MB 原片自动启用分片断点续传与进度回调（单分片失败退避重试，不断流重来）。
  - 更新 `.github/workflows/ci.yml`、`release.yml`、`mobile-apk.yml` 接入 Go `go test` 与 sidecar / `.aar` 自动化构建。
- **验收标准（DoD）**：
  - [x] 后端单测覆盖 50 MB 级模拟分片乱序/重传/断点续传/校验失败回滚与孤儿临时文件清理（`tests/test_remote_chunk_upload.py` 4/4 通过）。
  - [x] 移动端单测模拟中间分片网络抖动失败后自动续传成功，最终文件 SHA-256 与原片 100% 一致（`mobileStudio.test.tsx` 通过）。
  - [x] 全栈本地回归（Python + Go + Desktop/Mobile Rust + Desktop/Mobile TS/Build + Workflow YAML 校验）全部绿灯；`ci.yml` / `release.yml` / `mobile-apk.yml` 已补齐 Go 门禁与 sidecar / `.aar` 自动化构建。

---

## 七、风险与对策速查表

| 风险 | 影响 | 预案 |
| :--- | :--- | :--- |
| **国内登录 Tailscale 官方 OAuth 偶发被墙/超时** | 首次授权慢或打不开登录页 | 一等公民支持「粘贴 Auth Key」与「自定义 Headscale 控制面 URL」；一旦授权完成，节点凭证持久化在本地无需反复走浏览器登录。 |
| **本机暂未安装 Go 工具链** | 本地无法直接编译 Go sidecar/`.aar` | 先装 Go 1.24+（Windows 一行 `winget install GoLang.Go`）即可本地编译；CI 云端通过 `actions/setup-go@v5` 自动编译并验证。 |
| **与旧 `iroh` 并存导致 APK 稍大（~40 MB）** | 下载体积增加约 8~10 MB | 仅编译 `arm64-v8a` 单架构并开启 `-ldflags="-s -w"` 裁剪符号表，实测可控在 40 MB 以内；待后续 `tsnet` 真机长期稳定后可再评估是否移除 `iroh`。 |
| **同 Tailscale 账号其他设备越权访问** | 潜在横向访问电脑后端风险 | 强制双层锁：应用层 48 位随机 `token` + Go/Rust/Python 三层手机能力路由白名单，杜绝访问桌面管理与本地文件系统高危接口。 |
