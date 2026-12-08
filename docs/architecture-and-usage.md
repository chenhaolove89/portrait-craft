# Portrait Craft Architecture & User Guide

> 中文说明与英文术语对照的完整技术架构、能力矩阵、开发/运行命令与工程边界指南（与当前代码库 100% 同步）。

## 1. 整体架构（System Architecture）

Portrait Craft 由 `backend/`（Python 3.12 计算、Web API 与 MCP 引擎）和 `apps/desktop/`（Tauri 2 + React 18 + TypeScript 桌面工作室工作台）两部分组成：

```text
+------------------------------------------------------------------------------------+
|                   apps/desktop (Tauri 2 + React 18 + TypeScript)                   |
|  - 三标签页工作台：图库（Library）/ 精修（Edit）/ 交付（Delivery）                 |
|  - Tauri 原生壳（src-tauri）：自动检测并拉起本地后端、原生目录选择、工作区状态持久化 |
|  - 独立客户端网页入口：PublicReviewApp.tsx（/share/{token} 协同选片审核页）           |
+-----------------------------------------+-----------------------+------------------+
                                          | REST + WebSocket      | External MCP
                                          v                       v (stdio / http)
+-----------------------------------------+--+         +----------+---------+
|           backend: FastAPI App             |         | backend: FastMCP   |
|  app.py + collaboration.py + AgentRunner   |         | server.py (8 tools)|
+-----------------------------------------+--+         +----------+---------+
                                          |                       |
                                          +-----------+-----------+
                                                      v
+------------------------------------------------------------------------------------+
|                        Unified Tool Registry (`PortraitTools`)                     |
|  inspect_folder | list_presets | prepare_edit | retouch_batch | get_job_status     |
|  retouch_single | open_in_editor | smart_cull                                      |
+-----------------------------------------------------+------------------------------+
                                                      v
+------------------------------------------------------------------------------------+
|                       Backend Core (`portrait_craft.core`)                         |
|  PathGuard | Presets | Pipeline | Precision (float32 / 16-bit) | JobManager        |
|  DeliveryManifest | TetherManager | ProjectSnapshots | ReviewShares | Collaboration|
|  LutLibrary | EditIntents (离线意图解析) | OriginalStorage (Local / S3)          |
+--------------------------+---------------------------------------+-----------------+
                           |                                       |
                           v                                       v
+--------------------------+-----------------+   +-----------------+-----------------+
|    ComputeProvider (`compute/`)            |   |    Tool Adapters (`adapters/`)    |
|  - LocalComputeProvider:                   |   |  - PhotoCraftAdapter:             |
|    MediaPipe FaceMesh (478pt) / Pose /     |   |    photocraft-cli serve JSON-RPC  |
|    Selfie Multiclass + OpenCV + float32    |   |    组装多阶段非破坏 PSD & 拉起 GUI |
|    + 可选 ONNX Hooks (LaMa / BiRefNet)     |   |  - DarktableAdapter:              |
|  - CloudComputeProvider:                   |   |    darktable-cli RAW -> 16-bit TIF |
|    HTTPS JSON 远程推理客户端（可重试）      |   |  - LightCraftAdapter (预留探测接口) |
+--------------------------------------------+   +-----------------------------------+
```

## 2. 目录与核心模块清单

### 2.1 Backend (`backend/src/portrait_craft/`)

| 子包 | 关键模块 | 职责说明 |
| :--- | :--- | :--- |
| `core/` | `color.py`, `precision.py`, `framing.py` | 基于魔数与容器头的跨格式读取（含扩展名误标为 `.jpg` 的 HEIC/TIFF、损坏 ICC 安全回退）、ICC 转 sRGB / DCF Adobe RGB 转换、float32 高精度 `WorkingImage`、8/16-bit PNG/TIFF（None/LZW/Deflate）及 JPEG 导出、构图裁切旋转翻转。 |
| `core/` | `models.py`, `edit_settings.py`, `presets.py` | Pydantic v2 领域模型、`RetouchStrengths`（含 `fine_wrinkle_removal`、`smile_line_sculpt`、`underarm_cleanup`、`clothing_dewrinkle` 等精修参数）、`FaceEdit`（0–31 稳定从左至右分人覆盖）、8 套内置预设（从真实自然 `natural_portrait` 到商业无瑕 `commercial_portrait`）及 `child_safe` 硬约束（禁止液化/塑形、磨皮上限 0.35、祛纹雕塑上限 0.45、`underarm_cleanup`/`clothing_dewrinkle` 默认 0）。 |
| `core/` | `pipeline.py`, `jobs.py`, `benchmark.py`, `luts.py`, `edit_intents.py` | 18 类 `LayerPlan` 渲染管线、Fit 与 **100%/200% 原生分辨率 ROI 高清预览**及 **内置预设真实缩略图** LRU 缓存（保持导出一致的 `face_width` 与全图 `ReinhardSourceStats`）、预览实时 `color_match`、人像 $\text{ITA}^\circ$ 与 `person_id` 诊断摘要（`FaceDiagnostic`）、支持 `session_tone_consistency` 跨图同人肤色拉齐的批量/交付队列、客观量化基准测试 `run_benchmark` 与基线防退化对比、`.cube` 3D LUT 本地资产库、中英文离线意图解析。 |
| `core/` | `delivery.py`, `tether.py`, `projects.py`, `review_shares.py` | SHA-256 交付清单生成与逐文件完整性校验、联机拍摄热文件夹监控（稳定轮询 + 解码验证 + 哈希防损导入）、项目快照保存与恢复、客户协同选片分享链接。 |
| `core/` | `collaboration.py`, `original_storage.py`, `security.py` | SQLite（WAL）多账号与项目权限（owner/editor/viewer）、基于文件 SHA-256 的原图指纹匹配、本地私有目录与 S3 兼容存储（`boto3`）、`PathGuard` 原图防覆写与读写白名单边界、`X-Review-Admin-Token` 与 WebSocket 鉴权。 |
| `culling/` | `ai_cull.py` | **AI 智能选片引擎**：复用 MediaPipe 478 点进行姿态补偿睁眼/闭眼（EAR + 瞳孔对比度）识别、原图眼部 ROI 定向锐度评估（Tenengrad + 拉普拉斯，不误杀浅景深虚化背景）、微笑/张嘴/虹膜视线检查、EXIF+dHash/pHash+色度直方图+人脸布局连拍分组及组内冠军优选、`/api/culling/eye-crop` 原像素 100% 眼部裁图、`apply_strategy` 完整可撤销快照、兼容 RAW 内嵌预览与伪装后缀 HEIC。 |
| `retouch/` | `face.py`, `skin.py`, `skin_sculpt.py`, `portrait_specials.py`, `skin_layers.py` | MediaPipe 478 点人脸检测（优先全图稳健框结合分块重检小脸）、`skin_sculpt.py` 人脸尺度自适应多频段分解（保留微毛孔、`M_fine` 祛细纹与橘皮、`M_struct` 非对称暗沟提拉、眼下贴纸/黑框镜架/真痣/鼻梁护盾）、自动小瑕疵祛除、专项人像精修（频域祛油光、眼袋/泪沟/鱼尾纹、鼻唇沟+嘴角外侧括号笑纹走廊）、原生分辨率中性灰匀肤（`Soft Light`）与全身肤色统一。 |
| `retouch/` | `inpaint.py`, `matting.py`, `facial_details.py`, `lighting.py`, `look.py` | 纹理保留修补 `texture_preserving_inpaint` + 可选 ONNX LaMa 钩子、可选 ONNX BiRefNet/MODNet 抠图钩子、保守细节包（肤内及跨背景外轮廓飞散碎发 `outer_flyaway_removal`、可见牙齿提亮、已有眼神光增强）、头歪斜角自适应眼下提亮、`vivid` 前景感知立体修容与背景冷调。 |
| `retouch/` | `features.py`, `geometry.py`, `body.py`, `pose.py`, `clothing.py`, `identity.py` | 眼白/润唇/眉毛清晰度、面部液化与五官塑形、MediaPipe Pose 身体磨皮/匀肤/美体塑形与 `underarm_cleanup` 腋下暗影柔化、Selfie Multiclass 衣物分割与印花保护型 `clothing_dewrinkle` 去褶、纯本地跨图人物身份聚类与同场次肤色一致性对齐 `identity.py`。 |
| `retouch/` | `adjustments.py`, `color_match.py`, `local_masks.py`, `manual_repair.py`, `brush.py` | 全局/主体/背景/衣物四分区调色（白平衡、曝光、黑/白点、伽马、5 点曲线、8 色相 HSL、背景虚化）、3D LUT、局部画笔蒙版（随构图旋转裁剪同步）、手工修复/克隆画笔、参考图 LAB Reinhard（可选直方图匹配、肤色保护、主体/背景分区仿色 `region_match`）。 |
| `adapters/` | `photocraft.py`, `darktable.py`, `lightcraft.py` | `photocraft-cli` 多阶段非破坏 PSD 合成（含独立人像精修层、50% 灰柔光 `SoftLight` 层、最终调色层）与 GUI 启动；`darktable-cli` 16-bit RGB TIFF RAW 解码；LightCraft 预留探测。 |
| `api/` / `mcp_server/` / `agent/` / `cli/` | `app.py`, `collaboration.py`, `server.py`, `runner.py`, `tools.py`, `main.py` | FastAPI + WebSocket（含 `POST /api/culling/analyze`、`GET /api/culling/jobs/{id}`、`GET /api/culling/eye-crop`、`POST /api/culling/apply`、`POST /edit/preview` ROI/仿色预览、`POST /presets/thumbnails` 实图预设缩略图、`POST /session/identities` 跨图身份聚类、`POST /inspect/paths` 多文件/文件夹混载、`/jobs`, `/ws/jobs/{id}`, `/ws/tether/{id}`, `/ws/agent`, `/ws/collaboration/...`）、8 个 FastMCP 工具（含 `smart_cull`）、OpenAI 兼容或离线工具路由 Agent、Typer CLI（`doctor`, `inspect`, `cull`, `batch`, `benchmark`, `serve`, `mcp`）。 |
| `skin_training/` | `prepare.py`, `data.py`, `model.py`, `train.py`, `evaluate.py`, `workspace.py` | 离线成对数据对齐、11.8 万参数残差 U-Net 训练、原生分辨率指标评估（RGB MAE / SSIM / Gradient MAE / Centered Chroma MAE）与人工合成瑕疵鲁棒性验证。 |

### 2.2 Desktop (`apps/desktop/`)

- **三段式暗色商业精修工作台**（`App.tsx` + `WorkbenchPanels.tsx` + `EditWorkbench.tsx` + `CenterViewport.tsx` + `Filmstrip.tsx` + `ShortcutsDialog.tsx`）：
  - **图库（Library）**：目录扫描或**直接拖入单张/多张照片及文件夹**导入（`inspectPaths`，支持递归与伴随 RAW 标记）、**AI 智能选片工作台**（连拍分组视图 / 全部平铺 / 组内 2–4 张并排眼部对比视图、AI 推荐/闭眼/跑焦快捷筛选胶囊与 5 色标筛选、一键采纳策略与撤销、右侧**人物眼部 100% 检视与 AI 诊断面板**及一键**将留片送入精修台**）、**完整手工接管**（随时覆盖 AI 判定强设“组内最佳”、取消/恢复 AI 标签、多选“合并为连拍组”或“拆分为独立组”、星标/留片/弃片/5 色标与 `P`/`X`/`U`/`1–5`/`6–0`/`←`/`→` 极速键盘选片）、Ctrl/Cmd/Shift/`Ctrl+A` 多选、5 大商业参数分类同步弹窗（`RecipeSyncDialog.tsx`，支持「**按人物身份匹配单人参数**」、「**同场次肤色一致**」、「同步并送入批量导出」及撤销上次同步）、联机热文件夹、客户协同选片页管理、项目快照、多人协作面板。
  - **精修（Edit）**：中性灰 `#141518` 画布、顶栏快速打开与引擎/模型健康诊断弹窗、原图 / 效果 / **卷帘拖拽对比** / 双屏联动对比、按住 `\` 瞬时对比原图、指针中心滚轮缩放 & `Space+拖拽` 平移、**100%/200% 原生分辨率 ROI 所见即所得预览**（含状态脉冲灯与实时参考仿色）、**实时当前照片预设缩略图卡片**（异步生成、带安全加载占位）、**自动裁剪人脸头像切换卡片 + $\text{ITA}^\circ$ / $L_{\text{med}}^*$ / 身份标签诊断横幅**、可折叠底部胶片带（已精修与星标角标）；右侧 6 大专业手风琴精修区（预设与 4 档筛选、人脸切换、皮肤美白、祛纹护妆与外轮廓碎发、五官/身体美型与 `underarm_cleanup` / `clothing_dewrinkle`、`child_safe` 保护锁与解锁引导、分区调色 / HSL / LUT / 仿色 / 局部画笔 / 修复 / 构图）、`?` 快捷键速查与滑块双击/琥珀圆点一键恢复当前预设默认值。
  - **交付（Delivery）**：支持「批量应用当前参数」与「按选片各自参数导出」、可选「**同场次肤色一致**」跨图肤色对齐、8/16-bit PNG/TIFF（None/LZW/Deflate）或 JPEG、参考图仿色（含肤色保护、直方图匹配与主体/背景分区仿色）、PhotoCraft 多图层 PSD 导出与一键在 PhotoCraft 中打开、SHA-256 交付清单完整性校验（`DeliveryJobs.tsx` / `DeliveryPanel.tsx`）；后续商业扩展计划见 [商业对标与路线图](commercial-benchmark-roadmap.md)。

## 3. 完整能力矩阵与内置预设

### 3.1 内置预设（`BUILTIN_PRESETS`）

| 预设名 | 显示名 | 风格与适用场景 | `child_safe` |
| :--- | :--- | :--- | :---: |
| `cool_glow_portrait` | Cool Glow Portrait | 前景通透提亮、人脸阴影提拉与暖润肤色、背景青蓝抑制（`vivid` Look） | `False` |
| `vivid_portrait` | Vivid Portrait | 深化并冷却背景、分人独立光影与眼周保护、轻润唇彩（`vivid` Look） | `False` |
| `natural_family` | Natural Family | 均衡纪实风格，温和祛瑕疵、保留真实皮肤纹理与自然日光色调 | `True` |
| `natural_portrait` | Natural Portrait | 真实自然质感：克制柔化眼周倦容与轻微干纹，高比例保留原生皮肤起伏与微毛孔 | `True` |
| `child_safe` | Child Safe | 极保守儿童/婴幼儿方案：保留雀斑毛孔，仅极轻清理临时干扰点 | `True` |
| `backlit_warm` | Backlit Warm | 逆光与黄金时段：强力高光回收与暗部提亮，纯净暖调 | `True` |
| `studio_portrait` | Studio Portrait | 成人棚拍质感：克制高级磨皮、分级祛纹（保留立体结构）、$\text{ITA}^\circ$ 自适应匀肤与轻微自然瘦脸 | `False` |
| `commercial_portrait` | Commercial Glamour | 商业精修旗舰：$\text{ITA}^\circ$ 自适应美白与肤色统一、酒窝豁免分级祛纹、彩妆鼻影高光保护、自然小 V 脸与 80%+ 真实微毛孔质感 | `False` |

> **Child-Safe 硬约束**：凡 `child_safe=True` 的预设，`resolve_preset()` 强制拒绝 `allow_liquify`、`allow_face_reshape`、`allow_body_reshape`，全局与单人 `skin_smoothing` 上限为 `0.35`，`fine_wrinkle_removal` 与 `smile_line_sculpt` 上限为 `0.45`，`skin_whitening` 上限为 `0.25`。真实质感与商业精修完全通过内置预设与工作台滑块连续调节。

### 3.2 MediaPipe 与可选外部模型安置

默认情况下，FaceMesh（478 点）与人像分割（Selfie Segmentation）随 `mediapipe==0.10.21` wheel 自带。以下增强模型需用户按需手动下载至本地 Git 忽略目录 `backend/src/portrait_craft/models/`（权重严禁入库）：

1. **人体姿态模型**：`pose_landmarker_full.task`（启用「美体」面板的身体磨皮、全身肤色统一与成人塑形）
2. **多类人像/衣物分割模型**：`selfie_multiclass_256x256.tflite`（启用「光影 / 色彩 → 衣物」及更精确的全身肤色统一）
   - 官方下载 URL、SHA-256 校验值与 Apache-2.0 许可证声明见 [`backend/src/portrait_craft/models/README.md`](../backend/src/portrait_craft/models/README.md) 与 [`NOTICE.md`](../backend/src/portrait_craft/models/NOTICE.md)。
3. **可选 ONNX 扩展钩子**（设置 `PORTRAIT_CRAFT_MODELS_DIR` 指向包含 manifest JSON 的目录；默认均关闭，未安装时自动回退到内置高保真工程实现）：
   - `birefnet_matting.json`（`{"model_path": "...", "input_size": 1024, "normalize": "imagenet"}`）：启用 BiRefNet/MODNet 高清抠图（替代 MediaPipe Selfie Segmentation）；
   - `lama_inpaint.json`（`{"model_path": "...", "input_size": 512}`）：启用 LaMa ONNX 修复（替代纹理保留 `texture_preserving_inpaint`）；
   - `mediapipe_face.json`、`adaint_lut.json`：预留发现清单占位。

## 4. 环境准备、运行与全量验证命令

### 4.1 后端（Python 3.12 + uv）

```powershell
cd backend
uv sync --dev
# 可选：用于 skin_training 离线实验与单元测试的 PyTorch（CPU 示例）
uv pip install 'torch==2.8.0+cpu' --index https://download.pytorch.org/whl/cpu

# 静态检查与全量测试
uv run ruff check src tests
uv run pytest -v

# 本地依赖与适配器自检（PhotoCraft / darktable / MediaPipe / ONNX / Cloud）
uv run portrait-craft doctor
```

常用 CLI 子命令：

```powershell
# 1. 只读目录巡检
uv run portrait-craft inspect D:\Photos\Shoot --recursive

# 2. 批量修图（输出至独立目录；支持 --recipe 加载工作台导出预设）
uv run portrait-craft batch D:\Photos\Shoot D:\Exports\Shoot --preset vivid_portrait --compute local
uv run portrait-craft batch D:\Photos\Shoot D:\Exports\Shoot --recipe .\my-recipe.json --teeth-whitening --teeth-strength 0.16 --catchlight --catchlight-strength 0.12

# 3. 启动 FastAPI + WebSocket 后端服务（默认 127.0.0.1:8765）
uv run portrait-craft serve --host 127.0.0.1 --port 8765

# 4. 启动 FastMCP stdio 服务
uv run portrait-craft mcp --read-root D:\Photos --write-root D:\Exports

# 5. 运行可量化客观基准评测与基线防退化检验（支持 --session-tone-consistency）
uv run portrait-craft benchmark D:\Photos\Shoot --preset commercial_portrait --session-tone-consistency --json --output D:\Exports\benchmark.json

# 6. 运行 AI 智能选片（支持目录/多路径、闭眼与眼部锐度评估、连拍分组与策略应用）
uv run portrait-craft cull D:\Photos\Shoot --apply --strategy best_per_burst --json --output D:\Exports\culling_report.json
```

### 4.2 桌面前端与 Tauri（Node >= 20 + Rust）

```powershell
cd apps/desktop
npm ci
npm run typecheck
npm test
npm run build

# 启动桌面客户端（Windows Tauri 会自动探测并托管拉起本地后端 127.0.0.1:8765）
npm run tauri dev
```

## 5. 当前工程边界与已知限制

1. **生产默认采用多频段工程精修管线**：脸宽自适应 4 频段皮肤与纹路雕塑（`skin_sculpt.py`）、专项祛油光/眼袋/法令纹/嘴角括号纹（`portrait_specials.py`）、高低频温和磨皮、原生分辨率中性灰柔光、纹理保留局部修复和眼下/分人提亮均采用纯本地可解释工程算法。`skin_training/` 离线残差 U-Net 仅用于实验评估，未在生产默认启用（详见 [Skin Model Report](skin-model/README.md)）。
2. **参考图仿色适用范围**：`ColorMatcher` 当前实现为基于 LAB 通道统计的 Reinhard 转移（可选全局分位数直方图匹配、人脸皮肤保护与主体/背景双区 `region_match`），适合氛围和白平衡贴近，但不包含局部光影重塑或商业软件（如像素蛋糕）的空间自适应 AI 追色；全局匹配时若强行拉低均值可能使人脸偏暗灰，建议优先使用工作台调色或结合 `protect_skin` / `region_match` 控制强度。
3. **可选 ONNX 模型与外部二进制不捆绑**：仓库遵循 Apache-2.0 协议，不包含 `.task` / `.tflite` / `.onnx` / `.pt` 模型权重，也不随代码分发 `photocraft-cli` 或 `darktable-cli` 商业/外部二进制工具。
4. **S3 对象存储真实桶待联调**：`S3OriginalStore` 基于 `boto3` 标准凭据链实现上传流式校验与下载，单元测试使用模拟客户端通过，接入真实生产 S3/R2/MinIO 桶前需在目标环境联调 CORS、IAM 权限与分片生命周期策略。
5. **非回环网络部署安全**：一旦 `--host` 非回环地址，必须设置 `PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN`（或 `--require-admin-token`），并在前端启用 HTTPS 反向代理以保护协同管理接口与 Bearer 会话令牌。
