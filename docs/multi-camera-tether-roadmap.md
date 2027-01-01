# Portrait Craft 多品牌相机联机拍摄规划文档（有线 USB OTG + 内嵌无线 FTP）

> **历史文档 / 截至 2026-12-10**（2027-01-01 归档）。下文保留当时的设计、进度和验收目标。当前使用方法见[架构与使用指南](architecture-and-usage.md)和[更新记录](../CHANGELOG.md)。
>
> **与 `9dbab24` 对照**　[Android 桥](../apps/mobile/android-bridge)已包含五个品牌适配器、通用 PTP 和内嵌 FTP。USB 调度保留在 [SonyPtpUsbDriver.kt](../apps/mobile/android-bridge/SonyPtpUsbDriver.kt)。[JVM 协议测试](../apps/mobile/android-bridge-tests/CameraProtocolAndFtpTests.kt)不等于每个机型、固件或取景模式已实拍验收。

> **核心原则**：
> 1. **有线优先、无线补位**：以 **纯 Kotlin 原生 USB OTG** 为主力（速度最快、稳定性最高、支持实时取景与软快门）；同步内嵌 **轻量本地 FTP 接收器** 作为免插线全品牌兜底方案。
> 2. **零回归保护**：完整保留已验证的 Sony Alpha / ZV-E10 联机体验与 **P1-2 原片先落盘 IndexedDB 再 ACK 删缓存** 的防丢片铁律。
> 3. **直通项目与主机精修闭环**：无论照片来自索尼/佳能/尼康/富士/松下 USB 还是无线 FTP，全部进入同一套统一 `PendingCapture` 队列，无缝触发「项目隔离归档 → 自动套用当前预设（含电脑端 74+ V2 预设与导入预设）→ 自动发回家里电脑按项目精修并返回成片」。

---

## 一、现状盘点与架构重构目标

### 1.1 当前底座优势与短板
- **已有坚实基础**：
  - [SonyPtpUsbDriver.kt](../apps/mobile/android-bridge/SonyPtpUsbDriver.kt) 已实现 `libgphoto2` 级 ISO 15740 USB Bulk PTP 帧引擎（精准 `maxPacketSize` 头读取、ZLP 跳过、64KB/16KB 自适应块传输、256MB 大 RAW 流式落盘、PIMA `0x66` Reset 与 `ENDPOINT_HALT` 清除自愈）。
  - [PortraitCraftAndroidBridge.kt](../apps/mobile/android-bridge/PortraitCraftAndroidBridge.kt) 已具备 Keep-Alive 本地回环 HTTP 服务（`/sony/live.jpg`、`/sony/capture/{id}`）与屏幕常亮控制。
  - [usb_device_filter.xml](../apps/mobile/android-bridge/usb_device_filter.xml) 已注册 7 个主流品牌 VID。
- **当前 4 大短板**：
  1. 仅 Sony 实现了私有扩展协议，佳能/尼康/富士/松下全部跌落到通用 `GetObjectHandles(0x1007)` 轮询——在佳能（锁快门无事件）、尼康（全卡扫描 `DeviceBusy`）、富士（联机模式不暴露普通目录）、松下（PC Tether 需私有事件）上均无法商业可用。
  2. 底层 `PtpTransport` 尚未读取 **USB Interrupt IN Endpoint**，导致标准 PTP 相机无法接收相机主动推送的 `0x4002 ObjectAdded` 事件。
  3. 尚无无线免插线通道（FTP），无法满足婚礼跟拍/走动外拍摆脱数据线的需求。
  4. 缺少面向未知固件/冷门机身的 **一键 PTP 诊断信息导出**，不利于现场快速排查兼容问题。

### 1.2 为什么坚持纯 Kotlin 原生驱动而非交叉编译 `libgphoto2.so`
- **零原生闪退**：Android OTG 热插拔/锁屏休眠时，纯 Kotlin `UsbDeviceConnection` 仅抛可控异常并自动自愈重连，避免 `libgphoto2` 全局 C 状态导致的 `SIGSEGV` 闪退。
- **合规零传染**：规避 `libgphoto2` LGPL-2.1 链接约束与 `libusb` 非 root fd 魔改负担。
- **极致性能与可控包体**：零 JNI 拷贝直写流式文件，APK 体积增量 `< 150 KB`。

---

## 二、目标架构设计（模块化插件引擎）

将现有单文件 `SonyPtpUsbDriver.kt`（1890 行）演进为 `apps/mobile/android-bridge/` 下的清晰分层目录（由 [prepare_android_project.mjs](../apps/mobile/scripts/prepare_android_project.mjs) 自动扫描复制全部 `.kt` 文件并统一重写包名，保留 `SonyPtpUsbDriver` 兼容外观类名或平滑委托以免破坏已有调用）：

```text
apps/mobile/android-bridge/
├── PortraitCraftAndroidBridge.kt    # WebView JS 桥 + 本地回环 HTTP + 统一捕获队列路由
├── PtpIoChannel.kt                  # 纯接口抽象（Bulk Out/In + Interrupt In + Control Reset），支持 JVM 字节级单测
├── PtpTransport.kt                  # ISO 15740 帧收发、ZLP 处理、流式落盘、Interrupt 事件读取、设备信息解析
├── CameraSessionAdapter.kt          # 品牌适配器统一接口 + CaptureSink + 统一格式过滤/命名/状态回传
├── SonyPtpUsbDriver.kt             # 调度实现沿用旧文件名，USB 权限、热插拔防抖、品牌识别路由、断线自愈、诊断快照导出
├── SonySdioAdapter.kt               # 索尼 Alpha / ZV / FX 私有 SDIO 协议（从原实现无损抽离）
├── CanonEosAdapter.kt               # 佳能 EOS R / 5D / M 私有事件、双存、取景与软快门适配器
├── NikonMtpAdapter.kt               # 尼康 Z / D 私有事件（卡+SDRAM）、取景与软快门适配器
├── FujifilmPtpAdapter.kt            # 富士 X / GFX 联机模式私有状态、胶片模拟 JPG/RAF 拉取与取景适配器
├── PanasonicLumixAdapter.kt         # 松下 Lumix S / GH / G PC Tether 扩展事件与快门/取景适配器
├── GenericPtpAdapter.kt             # Interrupt 优先 + 增量轮询兜底（徕卡 / OM / 理光 / 哈苏等）
├── EmbeddedFtpReceiver.kt           # 轻量只写本地 FTP 接收器（手机热点/同 Wi-Fi 全品牌免线直传）
└── usb_device_filter.xml            # 补全全品牌十进制 VID（新增 Leica / Hasselblad / Sigma）
```

### 2.1 `CameraSessionAdapter` 统一接口契约
每个品牌适配器仅关注自己的协议状态机，复用底座全部传输、格式过滤、缓存与 ACK 机制：
- `val brandKey: String`（`"sony" | "canon" | "nikon" | "fujifilm" | "panasonic" | "generic"`）
- `val protocolMode: String`（`"sony_pc_remote" | "canon_eos" | "nikon_mtp" | "fujifilm_tether" | "panasonic_tether" | "generic_ptp"`）
- `fun matches(vendorId: Int, deviceInfo: ParsedDeviceInfo): Boolean`
- `fun runSession(transport: PtpTransport, deviceInfo: ParsedDeviceInfo, host: AdapterHost): SessionOutcome`
  - 通过 `host` 统一回调：`markStable()`, `updateStatus(...)`, `publishLiveFrame(jpegBytes)`, `enqueueCapturedFile(file, filename, isRaw)`, `consumeShutterRequest()`, `isLiveViewEnabled()`, `shouldKeepByFormatFilter(isRaw)`。

### 2.2 前端与本地 HTTP 桥接向后兼容
- 本地回环 HTTP 继续兼容 `/sony/live.jpg`、`/sony/capture/{id}`，同时新增语义化别名 `/camera/live.jpg`、`/camera/capture/{id}`（统一服务 USB OTG 与无线 FTP 两种来源的待入库照片！）。
- `UsbCameraProtocolMode` 扩展为：
  `"none" | "sony_pc_remote" | "canon_eos" | "nikon_mtp" | "fujifilm_tether" | "panasonic_tether" | "generic_ptp"`。
- `SonyUsbStatus`（别名 `CameraTetherStatus`）新增只读字段：
  - `brand`: `"sony" | "canon" | "nikon" | "fujifilm" | "panasonic" | "generic" | "none"`
  - `menuSetupTip`: 按检测到的品牌动态展示精准的机身菜单指引
  - `supportsRemoteShutter`: `boolean`
  - `diagnosticsSummary`: 简短能力标签（完整诊断文本通过 `getCameraDiagnostics()` 按需拉取复制）
- **P1-2 防丢片铁律不变**：无论 USB 还是 FTP 收到的每一张原片，必须等前端完成 IndexedDB `photo_blobs` 持久化写入后，才调用 `ackCapture(captureId)` 删除原生缓存文件。

---

## 三、四大主流品牌有线 USB 私有协议规格（参考 `libgphoto2` 标准）

### 3.1 佳能 Canon EOS（`CanonEosAdapter.kt` — VID `0x04A9 / 1193`）
- **适用机型**：EOS R5 / R5 II / R6 / R6 II / R3 / R7 / R8 / R10 / RP / R / 5D4 / 6D2 / 90D / M50 等。
- **识别条件**：`vendorId == 0x04A9` 且 `deviceInfo.operations` 包含 `0x9114`（`EOS_SetRemoteMode`）或 `0x9116`（`EOS_GetEvent`）。
- **核心协议流**：
  1. **握手初始化**：
     - `EOS_SetRemoteMode (0x9114, [1])`
     - `EOS_SetEventMode (0x9115, [1])`
     - 同步通过 `EOS_SetDevicePropValueEx (0x9110)` 设置 `CaptureDestination (0xD11C)`：默认 `0x06`（**相机卡 + 手机双存**，商业防丢最稳；若机身不支持 `0x06` 则降级 `0x04` 主机/手机直存）。
  2. **事件驱动边拍边传（每 120–250ms 轮询 `0x9116`）**：
     - 解析佳能 TLV 事件流（每条 `[u32 len][u32 eventType][payload...]`）：
       - `0xC181 (DirItemCreated)` / `0xC186 (DirItemRequestTransfer)` / `0xC1A7 (DirItemCreatedDT)`：提取 `objectHandle`、`objectFormat`（`0x3801` JPG、`0xB103` CR2、`0xB108` CR3）、`size` 与 `filename`。
     - 若命中当前格式过滤（RAW+JPG / 仅 JPG / 仅 RAW）：
       - 优先用 `EOS_GetPartialObjectEx (0x9107)` 分块（或 `GetObject 0x1009`）流式写入缓存文件；
       - 收到 `0xC186` 内存对象后，传输完毕（或跳过过滤对象后）**必须发送 `EOS_TransferComplete (0x9117, [handle])`**（跳过时发 `EOS_CancelTransfer (0x9118, [handle])`），否则相机 SDRAM 会在连拍几张后锁死！
  3. **按需实时取景（Live View）**：
     - 开启监控时发 `EOS_SetDevicePropValueEx` 设 `EvfMode (0xD1B3) = 1`、`EvfOutputDevice (0xD1B0) = 0x02`（PC/手机）；
     - 循环调用 `EOS_GetViewFinderData (0x9153, [0x00100000])` 直接提取内嵌 JPEG（遇到 `0x2019 DeviceBusy` / `0xA102 ObjectNotReady` 短暂退避 30ms 不视为断线）；
     - 关闭监控时恢复 `EvfOutputDevice = 0x01`（还给机身屏幕，省电且把 100% USB 带宽留给导图）。
  4. **遥控软快门**：
     - 优先新式 `EOS_RemoteReleaseOn (0x9128, [1, 0])` → `EOS_RemoteReleaseOn (0x9128, [2, 0])` → `finally` 保证执行 `EOS_RemoteReleaseOff (0x9129, [2])` + `[1]`；
     - 若 `deviceInfo.operations` 不含 `0x9128`，降级 `EOS_RemoteRelease (0x910F)`。
  5. **优雅退出**：断连前发 `SetRemoteMode(0)` + `SetEventMode(0)` 释放相机机身按键锁定。

### 3.2 尼康 Nikon MTP（`NikonMtpAdapter.kt` — VID `0x04B0 / 1200`）
- **适用机型**：Z8 / Z9 / Z6 / Z6 II / Z6 III / Z7 / Z7 II / Zf / Z5 / Z50 / Zfc / D850 / D780 / D750 等。
- **识别条件**：`vendorId == 0x04B0` 且 `deviceInfo.operations` 包含 `0x90C7`（`Nikon_GetEvent`）或 `0x9201`（`Nikon_StartLiveView`）。
- **核心协议流**：
  1. **事件驱动边拍边传（彻底告别全卡扫描）**：
     - 轮询 `Nikon_GetEvent (0x90C7)`（格式 `[u16 count]` + `count` 组 `[u16 eventCode][u32 param]`），并同步监听 USB Interrupt 端点作为双重保险：
       - `0x4002 (ObjectAdded)`：新图已写入机身卡，调 `GetObjectInfo(0x1008)` 判别 NEF(`0x3800`) / JPG(`0x3801`) / HEIF(`0x3812`) → 按过滤条件调 `GetObject(0x1009)` 流式拉取；
       - `0xC101 (ObjectAddedInSDRAM)`：新图在机身内存缓冲区，调 `GetObjectInfo(0x1008)` + `GetObject(0x1009)`（或跳过时消耗释放），拉完机身自动释放 SDRAM。
     - 连接瞬间设置机身 `RecordingMedia (0xD10B)`：在机身支持时保持「卡 + 手机双备份」或遵循机身默认存卡策略，**绝不擅自关闭摄影师卡内备份**。
  2. **按需实时取景（Live View）**：
     - 开启监控时发 `Nikon_StartLiveView (0x9201)`，并轮询 `Nikon_DeviceReady (0x90C8)` 直至返回 `RC_OK (0x2001)`；
     - 循环调 `Nikon_GetLiveViewImage (0x9203)`：由于不同代尼康机身 Live View 头部长度有 128B / 384B / 512B 差异，采用**定位 JPEG SOI (`0xFF 0xD8`) 至 EOI (`0xFF 0xD9`) 通用稳健切片法**，通吃 D850 到 Z8/Z9 全系机身！
     - 拍照瞬间返回 `0x2019 DeviceBusy` 时自动暂停取景、切入高频事件拉图，拍完自动续流；关闭监控时调用 `Nikon_EndLiveView (0x9202)`。
  3. **遥控软快门**：
     - 若支持 `Nikon_InitiateCaptureRecInMedia (0x9207)`：发送 `[0xFFFFFFFF, 0x0000]`（存卡并触发 `0x4002`）或 `[0xFFFFFFFF, 0x0001]`（双存/SDRAM），随后轮询 `0x90C8 DeviceReady` + `0x90C7 GetEvent`；
     - 否则降级标准 `InitiateCapture (0x100E)`。

### 3.3 富士 Fujifilm（`FujifilmPtpAdapter.kt` — VID `0x04CB / 1227`）
- **适用机型**：X-T3 / X-T4 / X-T5 / X-H2 / X-H2S / X-S10 / X-S20 / X-Pro3 / GFX50S II / GFX100S / GFX100 II 等。
- **机身前置指引**（UI 自动弹出引导）：机身菜单 `设置 → 连接设置 → USB 电源供应/通信设置 → USB 联机拍摄（固定/自动）`。若检测到相机处于读卡器模式（未暴露联机属性），明确提示用户切换菜单项（避免黑盒报错）。
- **核心协议流**：
  1. **新老两代固件兼容握手**：
     - 检查 `deviceInfo.operations` 与 `deviceProperties`：
       - 若支持富士联机属性 `0xD212`（`PriorityMode` / 联机对象状态）与 `0xD222`（对象数量/就绪标志），在握手后配置保存目标（优先「卡 + PC/手机双存」保留胶片直出备份）；
       - 通过 `GetDevicePropValue` / 富士扩展事件 `0x900C` / USB Interrupt `0x4002` 三路联合探测新拍照片句柄（兼容 X-T3/X-T4 老代与 X-T5/X-H2/GFX100 II 新代）。
  2. **胶片模拟极速回传与 RAF 过滤**：
     - 富士 `.RAF`（`0x3800` / `0xF802`）与直出 `.JPG`（`0x3801`）通过 `GetObjectInfo(0x1008)` 精准识别；
     - 当用户选「仅 JPEG」时，跳过 `.RAF`（或消耗虚拟句柄释放缓存），让富士胶片模拟直出图 0.3 秒上屏，同时卡内安全留存完整 `.RAF`！
  3. **实时取景与软快门**：
     - 仅在 `deviceInfo.operations` 明确宣告支持富士 Live View 操作码时开放「取景」按钮；不支持 USB 取景的老机身自动隐藏/提示仅支持「拍一张传一张」，绝不发非法命令导致相机死机。

### 3.4 松下 Panasonic Lumix（`PanasonicLumixAdapter.kt` — VID `0x04DA / 1242`）
- **适用机型**：Lumix S5 II / S5 IIX / S1 / S1R / S1H / GH6 / GH7 / G9 II。
- **机身前置指引**：机身菜单 `USB 模式 → PC (Tether)`。
- **核心协议流**：
  1. **事件捕获**：结合松下 PTP 扩展事件查询（`0x9101` / `0x9102` / `0x9401` 系列，按 `deviceInfo.operations` 动态探测启用）与 **USB Interrupt IN 端点 `0x4002 (ObjectAdded)`** 实时捕获新拍 `.RW2` / `.JPG`，彻底取代暴力目录轮询。
  2. **对象拉取**：收到句柄后通过 `GetObjectInfo(0x1008)` 识别 `.RW2` 与 `.JPG`，按格式过滤流式 `GetObject(0x1009)` 落盘。
  3. **软快门与取景**：按 `deviceInfo.operations` 能力位自动启用标准 `InitiateCapture (0x100E)` 或松下扩展快门/取景；无能力位时聚焦高稳「拍一张传一张」。

### 3.5 通用标准 PTP 增强（`GenericPtpAdapter.kt`）
- 面向 **徕卡 Leica（SL2/SL3/Q3）**、**OM System / Olympus**、**理光 Ricoh / Pentax**、**哈苏 Hasselblad**、**适马 Sigma** 等品牌：
  - 优先开启独立线程监听 **USB Interrupt IN Endpoint**（收到 `0x4002 ObjectAdded` 立刻拉图，毫秒级响应、零卡顿）；
  - 若机身无 Interrupt 端点或未推事件，自动回退低频增量目录比对（500ms，跳过历史句柄，绝不重复导旧图）。
- 同步扩充 [usb_device_filter.xml](../apps/mobile/android-bridge/usb_device_filter.xml) 补充 Leica（`6808 / 0x1A98`、`6547 / 0x1993`）、Hasselblad（`9994 / 0x270A`）、Sigma（`1414 / 0x0586`）等 VID，保留 `class=6 subclass=1 protocol=1` 通用 Still Image 兜底匹配。

---

## 四、内嵌无线 FTP 直传接收器设计（第一期同步落地）

### 4.1 场景与体验
- **覆盖全品牌中高端机身**：索尼 A7M4/A7R5/A1/FX3、佳能 R5/R6 II/R3、尼康 Z8/Z9/Z6 III、富士 X-H2S/GFX100 II、松下 S5 IIX、徕卡 SL3 全部自带原生相机 FTP 上传。
- **极简操作闭环**：
  1. 手机端「联机」面板新增 **「无线 FTP」** 轻量开关（默认关闭）；
  2. 开启后立即显示本机热点/Wi-Fi IP（自动过滤 `127.0.0.1` 与 `100.64.x.x` Tailscale 虚拟网卡，优先显示 `192.168.x.x` / 热点网关 IP）、监听端口（默认 `2121`，可一键切选 `2121–2129`）、用户名 `pc`、以及随机生成的 **6 位强口令**（支持用户固定密码方便相机记住配置）；
  3. 相机拍一张 → 通过手机热点/同 Wi-Fi 秒传至 `EmbeddedFtpReceiver` → 写临时文件并做格式过滤（RAW+JPG / 仅 JPG / 仅 RAW）→ 原子改名投递到同一个 `PendingCapture` 队列 → 前端立即像有线抓拍一样自动落盘 IndexedDB、套当前预设、并发回家里电脑对应项目精修！

### 4.2 严格安全边界（零越权风险）
- **按需启停**：仅在用户手动打开开关时启动监听，切出项目/退出 App 或手动关闭时立刻 `ServerSocket.close()` 停服。
- **强制鉴权**：拒绝匿名登录；仅放行匹配当次会话用户名与口令的连接；连续 5 次认证失败触发短时限流（10 秒冷却）。
- **只写白名单命令**：仅实现 `USER`、`PASS`、`SYST`、`FEAT`、`OPTS UTF8 ON`、`TYPE`、`PWD`、`CWD`、`MKD`、`PASV`、`EPSV`、`PORT`、`STOR`、`NOOP`、`QUIT`。
- **绝对禁止读/删/越权**：
  - 严禁 `RETR`、`LIST`/`NLST`（只返回空虚拟目录，不暴露手机任何真实文件）、`DELE`、`RMD`、`RNFR`/`RNTO`；
  - 所有上传文件名强制剥离路径（取 `basename`）、拒绝含 `..` / `/` / `\` 的越权名、强制校验扩展名属于支持的照片格式（RAW/JPEG/HEIF），单文件上限 `256 MB`，超过立即断开并清理临时文件。
- **数据通道双模兼容**：同时支持 **被动模式 `PASV` / `EPSV`**（自动回填手机当前局域网 IP 与随机高位端口）和 **主动模式 `PORT`**（仅允许回连到与控制通道相同客户端 IP 的端口，防范 FTP Bounce 攻击！）。

---

## 五、一键相机诊断与桌面端协同

### 5.1 相机 PTP 诊断信息导出
- 新增原生桥方法 `getCameraDiagnostics(): String`：
  - 返回结构化 JSON：设备 `vendorId (hex)`、`productId (hex)`、`manufacturer`、`model`、`deviceVersion`、`serialMasked`（脱敏）、检测到的 USB 端点列表（Bulk In/Out/Interrupt 及 `maxPacketSize`）、`DeviceInfo` 宣告的全部支持 `OpCodes`（hex 列表）、`DeviceProperties`（hex 列表）、当前选中的适配器、以及最近 20 条关键握手/错误时间戳事件（不含任何照片内容或隐私信息）。
- 移动端「联机」面板在连接异常或更多菜单里提供 **「复制相机诊断日志」** 按钮，一键复制供快速精准适配任何冷门机身。

### 5.2 移动端 UI 零臃肿改造
- 严守极简双栏底栏（**「联机 / 预设」**，绝不新增复杂 Tab）：
  - 「联机」抽屉顶部保留简洁的 **有线 USB 相机行**（显示识别到的真实品牌与机型，如 `Canon EOS R6 II · 有线已连` / `Nikon Z8 · 有线已连`，按能力位动态显示「取景」「快门」按钮）；
  - 下方新增一行紧凑折叠式 **「无线 FTP 直传」设置行**（关闭时仅占 1 行 `无线 FTP · 未开启`，点击展开显示 IP/端口/密码与已收张数，一键复制连接参数）；
  - 机身菜单提示条按识别到的 `brand` 动态显示最精准的设置步骤（索尼→电脑遥控、佳能→退出回放/勿进 Wi-Fi、尼康→保持 M/A/S/P 档、富士→USB 联机拍摄自动、松下→PC Tether）。

---

## 六、分期实施路线图与验收标准（DoD）

### Phase C1：多品牌底座重构 + 佳能 + 尼康 + 内嵌无线 FTP + 诊断工具（优先级：P0）
- **交付内容**：
  1. 拆分 [SonyPtpUsbDriver.kt](../apps/mobile/android-bridge/SonyPtpUsbDriver.kt) 为 `PtpIoChannel.kt`、`PtpTransport.kt`（含 USB Interrupt IN 端点读取）、`CameraSessionAdapter.kt`、相机调度层（现位于 `SonyPtpUsbDriver.kt`）、`SonySdioAdapter.kt`、`GenericPtpAdapter.kt`（Interrupt 优先）；保持外部兼容门面确保零回归。
  2. 实现 **`CanonEosAdapter.kt`**（佳能 `0x9114/0x9115/0x9116` 事件流 + `0xC181/0xC186` 边拍边传 + `0x9117/0x9118` 释放缓存 + `0x9153` 实时取景 + `0x9128/0x9129` 软快门）。
  3. 实现 **`NikonMtpAdapter.kt`**（尼康 `0x90C7` 事件流 + `0x4002/0xC101` 边拍边传 + `0x9201/0x9203/0x9202` 实时取景 + `0x9207` 软快门）。
  4. 实现 **`EmbeddedFtpReceiver.kt`**（只写鉴权、PASV/EPSV + 同源 PORT 防反弹、路径穿越与扩展名拦截、接入统一 `PendingCapture` 队列与格式过滤）。
  5. 更新 [PortraitCraftAndroidBridge.kt](../apps/mobile/android-bridge/PortraitCraftAndroidBridge.kt)、[prepare_android_project.mjs](../apps/mobile/scripts/prepare_android_project.mjs)（自动发现并注入全部 `android-bridge/*.kt`）与 [usb_device_filter.xml](../apps/mobile/android-bridge/usb_device_filter.xml)。
  6. 升级前端 [sonyUsbCamera.ts](../apps/mobile/src/services/sonyUsbCamera.ts)（新增品牌状态、FTP 控制 API、诊断日志读取，保持全量旧导出符号兼容）、[MobileBottomControls.tsx](../apps/mobile/src/components/MobileBottomControls.tsx) 与 [App.tsx](../apps/mobile/src/App.tsx)（接入无线 FTP 捕获轮询与自动主机精修归档）。
  7. 新增**字节级协议与安全测试套件**（覆盖 Sony / Canon / Nikon 模拟 PTP 字节流握手+事件+取景+断线恢复，以及 FTP 认证、STOR 写入、路径穿越/RETR/Bounce 拦截）。
- **验收标准（DoD）**：
  - [x] Android Kotlin 编译零错误（本机 `kotlinc 2.1.10` + OpenJDK 21 实测编译通过并已写入 CI 门禁），`prepare_android_project.mjs` 幂等注入全部 12 个生产 `.kt` 文件并有自动化单测覆盖。
  - [x] 字节级模拟单测 100% 通过：Sony SDIO 零回归、Canon EOS TLV 事件拉取 CR3/JPG + `0x9117` 确认 + Live View 切帧、Nikon `0x90C7` 事件拉取 NEF/JPG + `FFD8..FFD9` Live View 切帧、Generic Interrupt `0x4002` 响应。
  - [x] 内嵌 FTP 单测 100% 通过：鉴权校验、`PASV`/`STOR` 接收文件入队、拦截未授权访问/`RETR`/`DELE`/`..` 路径穿越、非法后缀与跨 IP `PORT` Bounce 攻击、停服释放端口。
  - [x] 移动端 `tsc --noEmit`、`vitest run`（35/35）、`vite build` 与 `cargo test --lib` 全绿；完整保留 P1-2 原片先落盘 IndexedDB 再 ACK 机制。

### Phase C2：富士 + 松下有线适配器 + 桌面端原生 FTP 接收（优先级：P1）
- **交付内容**：
  1. 实现 **`FujifilmPtpAdapter.kt`**（富士 X/GFX 联机模式私有状态探测、RAF/胶片模拟 JPG 极速回传、机身菜单引导与支持机型取景/快门）。
  2. 实现 **`PanasonicLumixAdapter.kt`**（松下 S5 II / GH6 / GH7 `PC (Tether)` 模式扩展事件与快门/取景）。
  3. 桌面端后端可选内置轻量异步 FTP 接收服务（直接复用 [tether.py](../backend/src/portrait_craft/core/tether.py) 的安全落盘与校验逻辑，相机拍一张直通当前桌面活跃项目，无需安装厂商官方联机软件）。
  4. 补充富士/松下字节级协议单测与桌面端 FTP 接收单测。
- **验收标准（DoD）**：
  - [x] 富士、松下字节级模拟单测全绿，覆盖双代固件探测、格式过滤排空与事件驱动拉图。
  - [x] 桌面端无线 FTP 收图自动归档入当前项目且支持项目默认预设自动应用，通过后端 `ruff + pytest`（15/15）与桌面端全量回归（226/226）。

---

## 七、风险清单与缓解措施

| 风险 | 影响 | 缓解对策 |
| :--- | :--- | :--- |
| **同品牌跨代机身存在细微 OpCode/属性差异** | 某些老机身或最新上市固件取景/快门异常 | 所有扩展操作码先查 `DeviceInfo.operations` 能力位再调用；不支持的扩展能力优雅降级到「拍一张传一张」，并提供一键复制「相机 PTP 诊断日志」供分钟级补配。 |
| **佳能/富士内存缓存未及时 ACK/释放导致机身卡住** | 拍 3–5 张后快门按不动 | 佳能无论保留还是按格式过滤跳过，均严格发送 `0x9117 TransferComplete` / `0x9118 CancelTransfer`；富士跳过格式时同步消耗虚拟句柄。 |
| **Android 非 root 无法绑定 FTP 21 端口** | 监听失败 | 默认绑定高位端口 `2121`（支持 2121–2129 自动顺延），所有主流相机 FTP 菜单均支持自定义端口号并在 UI 清晰高亮展示。 |
| **手机双网卡（蜂窝 5G + Wi-Fi/热点 + Tailscale 100.64.x）导致 FTP 显示错 IP** | 相机连不上手机 FTP | `NetworkInterface` 枚举自动过滤 loopback 与 CGNAT `100.64.0.0/10`，优先展示 `wlan`/`ap`/`swlan` 私有网段 IPv4，并同步列出所有候选局域网 IP。 |
| **拆分多 `.kt` 文件后 Android CI 漏复制或包名不匹配** | APK 构建失败 | 升级 `prepare_android_project.mjs` 自动扫描注入全部 `android-bridge/*.kt` 并做统一 `package` 重写，同时在 `mobileStudio.test.tsx` 增加构建脚本清单单测兜底。 |
