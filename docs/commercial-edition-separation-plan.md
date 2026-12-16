# Portrait Craft 商业合规版拆分与独立闭源后端架构方案

> **文档定位**：面向商业合作技术评审与后续工程落地的统一设计基线。  
> **覆盖范围**：A. 顶层架构与端云切分边界 · B. 现有代码商业合规与路径耦合实证审计 · C. 私有闭源商业后端（云端 / RTX 5090 私有化）与瘦客户端详细模块设计。  
> **审计基线**：当前仓库 `beta` 分支（v0.4.0+）。

---

## A. 总体架构与商业边界

### A.1 核心设计目标

1. **100% 商业合规纯净**：商业版交付物（客户端、后端镜像、模型清单）在构建期物理剥离所有非商用/科研许可与带营收门槛的社区许可权重，支持外部合作方法务尽调与自动门禁验收。
2. **商业后端自 Day 1 闭源**：核心精修算法、商业化调度、授权计费及未来自研商业权重沉淀于独立私有仓库，杜绝公开仓意外泄露与客户端逆向风险。
3. **一套独立后端通吃三种商业形态**：
   - **云端 SaaS / 中心集群**：`api-node` + `gpu-worker` 控算分离，弹性扩缩容；
   - **自备 RTX 5090（32GB）私有化部署**：影楼或个人工作室单台 5090 主机一键部署 `all-in-one` 容器，局域网内多台普通 PC / MacBook 共享满血 CUDA 算力，客片不出局域网；
   - **B2B Headless API 授权**：直接作为无头精修引擎接入合作方自有选片/小程序/修图平台。
4. **客户端极致瘦身与 60fps 体验**：把不吃大显存、无商业机密壁垒的交互与基础渲染前移至客户端（WebGL2 + Tauri Rust），商业桌面端摆脱 2GB+ PyInstaller/CUDA 捆绑，瘦身至 **~40MB**。

### A.2 仓库拓扑（Open-Core 单向流转，严禁双分支）

```mermaid
flowchart LR
    subgraph PublicRepo["公开/个人仓: portrait-craft (Apache-2.0)"]
        P1["个人版桌面端 (含内置 Sidecar)"]
        P2["个人极致画质生态 (personal_* / 非商科研权重)"]
        P3["共享契约规范 (Recipe JSON / Slot 协议)"]
    end

    subgraph PrivateRepo["私有商业仓: portrait-craft-commercial (闭源)"]
        C1["商业独立后端 Engine Server<br/>(all-in-one / api / worker)"]
        C2["商业合规模型清单 (纯 MIT/Apache/BSD)"]
        C3["商业专属层 (License / 计量 / 5090调度 / 加密权重)"]
        C4["商业瘦桌面客户端 (~40MB, 无 Sidecar)"]
    end

    P3 -- "单向同步合规核心算子/契约 (严禁双向 Merge)" --> C1
    C1 -. "可选: 脱敏通用能力单向回馈社区" .-> P3
```

- **绝不创建长期 Git 双分支**（如 `commercial` vs `personal` 分支），分支仅用于管理发布周期（`main` / `beta`）。
- **绝不将商业私仓设为公开仓的 Git Fork**，而是独立建仓，防止误推导致闭源资产外泄；商业合作步入正轨后，可将私有仓设为主开发干线。

### A.3 管线归属三维切分（客户端 vs 闭源商业后端）

切分依据不是单一的“吃不吃 GPU”，而是 **商业保密壁垒 × 实时交互延迟 × 带宽/算力成本**：

| 归属层级 | 运行载体 | 包含管线与能力 | 架构依据 |
| :--- | :--- | :--- | :--- |
| **L0 纯端侧** | **Tauri Rust + WebGL2** | 目录扫描、RAW 内嵌预览图与 EXIF 秒抽、感知哈希连拍预分组、图库色标/星标；实时调色预览（曝光/白平衡/5 点曲线/四分区 HSL/三轮 Color Grading/3D `.cube` LUT/暗角/颗粒/软打样）；裁切旋转、画笔与渐变蒙版绘制、卷帘/双屏对比、直方图；证件照 4R/3R 拼版排版、常规水印与艺术画框 | 行业标准数学，无保密风险；集成显卡即可 60fps 跑满，砍掉 70%~90% 无效远端请求 |
| **L1 端云混合** | **后端一次推理 → 前端 WebGL2 合成** | 后端对 2K 代理图**一次**跑完商用感知模型（BiRefNet/SCHP/DA3/MediaPipe/SigLIP2），回传压缩主体/皮肤/头发/衣物掩码、深度图、478 人脸点与基底精修图；前端缓存并在本地实时调节背景虚化、分区调色、肤色微调、选片筛选与眼部特写对比 | 后端对每张图只算 1 次重模型，修图师后续 50 次滑块微调 **0 次后端请求**，兼顾像素蛋糕/Evoto 级流畅度与超低云成本 |
| **L2 纯闭源后端** | **闭源商业后端（云端 / 5090 加密镜像）** | **核心护城河精修算法**：4 频段脸宽自适应磨皮与祛纹（`skin_sculpt.py`、`skin_layers.py`）、酒窝/妆容/真痣护盾（`skin_guards.py`）、$\text{ITA}^\circ$ 自适应美白与同场次肤色一致（`skin_tone.py`、`session_balance.py`）、背景锁定商业美体/液化（`body_pro.py`、`liquify.py`）、飞散碎发/腋下/衣物去褶（`facial_details.py`、`clothing.py`）；**重 GPU 模型**（BiRefNet-HR/DA3-Large/Metric3D-v2/LaMa/SeedVR2/NAFNet/AI 追色与 VLM）；**16-bit RAW 全精度最终成片导出与分层 PSD 装配** | 保护商业源码与核心质感壁垒；确保“最终成片导出权”与商业计费锚点牢牢掌握在闭源服务端 |

> **安全铁律**：闭源精修算法**绝不放进 React/TypeScript/GLSL**（WebView2 中 JS 与 Shader 源码近乎明文）；端侧涉及本地文件 IO、RAW 解码和授权验签的能力全部下沉至 **Tauri Rust 原生层**。

### A.4 三级渐进数据流（适配单机 / 局域网 5090 / 云端）

```mermaid
sequenceDiagram
    participant C as 商业瘦客户端 (Rust + WebGL2)
    participant S as 闭源商业后端 (5090 / 云端)
    participant O as 资产存储 (本地NAS / S3对象存储)

    Note over C: L0 图库秒开 (0 网络流量)
    C->>C: Rust 抽 500 张 RAW 内嵌预览 + EXIF (1~2s)

    Note over C,S: L1 选片与精修预览 (仅传 2K 代理图 ~300KB/张)
    C->>S: 上传 2K 代理图 (SHA-256 去重)
    S-->>C: 一次性返回 AI 特征包 (掩码/深度/478点/精修基底)
    C->>C: WebGL2 60fps 实时调色与分区合成 (0 次请求)

    Note over C,O: L2 100% 高清 ROI 与最终成片导出 (仅处理选中照片)
    alt 局域网 5090 + NAS 共享盘
        C->>S: 提交 Recipe + NAS 路径引用 (零上传拷贝)
        S->>O: 直读 16-bit 原图 RAW 并渲染成片
    else 远程云服务器 / 无共享盘
        C->>O: Rust 分片上传选中原图 (SHA-256 秒传)
        C->>S: 提交 Recipe + asset_id
        S->>O: 拉取原图 -> 16-bit 全精度渲染 -> 写回成片/PSD
    end
    S-->>C: 返回预签名下载流 / 校验清单并记录商业计费
```

---

## B. 商业纯净基线代码审计报告（实证）

### B.1 模型清单与 4 个空缺商业槽位核查

| 清单文件 | 条目数 | 许可构成 | 商业版处置 |
| :--- | :---: | :--- | :--- |
| `ai_runtime/models_manifest.json` | 35 | **100% `commercial_safe`**（MIT / Apache-2.0 / BSD-2-Clause） | **完整保留**作为商业版标准外置模型目录 |
| `ai_runtime/extended_onnx_manifest.json` | 14 | **100% `personal_non_commercial`**（CelebAMask-HQ / S-Lab / CC-BY-NC / InsightFace） | **物理删除**，不打包、不加载 |
| `ai_runtime/personal_models_manifest.json` | 28 | 混合非商（FLUX/BeautyGRPO/Depth-Pro-2/LBM/OSDFace）与条件社区许可（Meta DINOv3/Sapiens2/SAM3/Krea2/Hunyuan） | **物理删除**（其中 6 个重复的 Apache-2.0/MIT 商用模型已覆盖或合入商业清单） |

**商业清单 20 个能力槽位中，当前 4 个槽位为 0 外置模型，代码中已核实存在完整内建回退链（`ai_runtime/manager.py:745-771`）**：

| 空缺槽位 | 个人版常用非商权重 | 商业版现成回退链路 | 商业合作演进建议 |
| :--- | :--- | :--- | :--- |
| `face_parsing` | BiSeNet / SegFormer (CelebAMask-HQ) | MediaPipe 478 点几何解析 + `hair_segmenter.tflite` + `selfie_multiclass_256x256.tflite` + `schp-atr-18` (MIT) | 若合作方对唇部/眉眼/眼镜精确抠图要求极高，可联合自有商业图集微调自研商业 `face_parsing` 模型 |
| `face_restore` | CodeFormer / OSDFace | 内置纯合成 `pc_face_restore_unet_v1.onnx` + 商业 `seedvr2-3b/7b` (Apache-2.0) / `nafnet` (MIT) | 5090/云端可直接走 `seedvr2-3b/7b` 或 `nafnet` 获得极高画质 |
| `generative_retouch` | BeautyGRPO / FLUX | 4 频段频率分离 + `pc_skin_unet_v2.onnx`（纯合成数据，Apache-2.0） | 商业版主打确定性可解释精修，默认隐藏实验生成式精修 |
| `generative_relight` | LBM Relighting (CC-BY-NC) | v4 物理 3D 法线重打光（`metric3d-v2-vitl-normal` BSD-2-Clause / `moge3-vitg` MIT） | 物理法线重打光更可控且无换脸漂移风险，非常适合商业影楼 |

### B.2 7 个 MIT-Adobe FiveK 内置 `.onnx` 微模型逐项审计

`backend/src/portrait_craft/models/builtin_micro_models.json` 共收录 13 个自研微模型：
- **6 个 100% 血统清白（纯程序化合成退化/文本生成数据）**：`pc_skin_unet_v2.onnx`、`pc_neural_color_lut_v1.onnx`、`pc_eyeglass_deglare_v1.onnx`、`pc_portrait_iqa_v1.onnx`、`pc_face_restore_unet_v1.onnx`、`pc_intent_router_v1.onnx`（全部直接保留）。
- **7 个标注来源/训练集为 MIT-Adobe FiveK（原数据集限研究/非商业用途）**。经逐行核查 `retouch/foundation_vision.py:797-1121` 及所有调用点，**全部 7 个模型在缺失 `.onnx` 文件时均安全返回 `None`，不会抛出异常或崩溃**，回退路径如下：

| 微模型文件 | `foundation_vision.py` 方法 | 代码调用点 | 剔除后实际回退路径 | 风险与处理策略 |
| :--- | :--- | :--- | :--- | :--- |
| `pc_fivek_adaptive_3dlut_v1.onnx` | `predict_fivek_adaptive_3dlut` | `retouch/autopilot.py:231`<br>`retouch/color_match.py:867,869` | 回退至纯合成 `pc_neural_color_lut_v1.onnx` + 皮肤脊锚定 Shades-of-Gray 白平衡 + 3D 语义 LUT 仿色 | 外部法务严格尽调时**商业版默认不打包**；后续用 CC0/合作方授权 RAW 重训 |
| `pc_nafnet_face_sculpt_v1.onnx` | `predict_nafnet_face_sculpt` | `retouch/skin_layers.py:142`<br>`retouch/portrait_specials.py:562,842`<br>`retouch/commercial_specials.py:630`<br>`retouch/body.py:447`<br>`retouch/body_pro.py:387,606` | 回退至纯数学 4 频段中性灰 Soft-Light 与曲率保护沟壑提亮管线 | 同上；建议先做 A/B 样片对比评估视觉差异，再决定是否联合重训 |
| `pc_nafnet_dewrinkle_v1.onnx` | `predict_nafnet_clothing_dewrinkle` | `retouch/clothing.py:333` | 回退至服装语义分割 + 印花/纽扣护盾 + 频域去褶算子 | 同上 |
| `pc_skin_lesion_seg_v1.onnx` | `predict_skin_lesion_seg` | `retouch/skin.py:189`<br>`retouch/skin_guard_accessories.py:114` | 回退至纯合成 `pc_skin_unet_v2.onnx` + LAB/色度斑痣与贴纸护盾启发式检测 | 同上 |
| `pc_pair_param_regressor_v1.onnx` | `predict_pair_parameters` | `migration/pair_infer.py:505` | 回退至数值优化/白盒前后对比参数反推算法 | 仅影响“前后对比图反推预设”，对主修图无影响 |
| `pc_neural_dehaze_v1.onnx` | `predict_neural_dehaze` | `retouch/adjustments.py:281,329` | 回退至白纱/高光保护的暗通道物理去雾算子 | 商业版可安全剔除 |
| `pc_horizon_upright_v1.onnx` | `predict_auto_upright` | `core/framing.py:715` | 回退至背景掩码 Hough/梯度直方图水平与垂直透视扶正 | 商业版可安全剔除 |

> **实施建议**：在 `foundation_vision.py` 中增加商用构建期策略开关（`COMMERCIAL_STRICT_DATA_PROVENANCE=1`），并在商业版打包与构建脚本中物理排除这 7 个 `.onnx` 文件；同时在 `GET /system/compliance` 中明确列出每个内置模型的 `data_provenance`（数据来源血统），方便合作方一键验真。

### B.3 全量后端 API 本地路径耦合与现成远程资产审计

通过 AST 精确分析 `backend/src/portrait_craft/api/` 全量路由（去重 `/api/` 别名后共 **152 条规范路由**）：

1. **直接整组剥离（17 条）**：`api/personal_models.py` 全部 `/api/models/personal/*` 路由在商业版中不引入、不注册；`app.py:1146` 中 `personal_beautygrpo` 字段移除；`ModelManager` 拒绝 `commercial_only=False`。
2. **已天然路径无关 / 可直接复用为商业远程底座（97 条）**：
   - `app.py` 77 条（系统状态、合规审计、模型列表、预设 CRUD/分享码、审片分享 `/share/{token}`、作业查询、LUT 资产等）；
   - `api/collaboration.py` **19 条**（账号登录、用户/项目成员权限、原图上传下载与 WebSocket 协同同步——**可直接复用为影楼多机连 5090 的账号/项目骨架**）；
   - `api/remote_mobile.py` **13 条**（已实现完整的分片断点续传 `/api/remote/upload/init` → `PUT /chunk` → `POST /complete` + SHA-256 校验 + WebP 预览 + 成片流下载——**可直接泛化为商业瘦客户端资产上传协议**）；
   - `core/original_storage.py` 已内置 `LocalOriginalStore` + `S3OriginalStore`（流式 SHA-256 + `boto3` S3/OSS/MinIO 兼容存储）。
3. **强耦合本地文件路径，需分 5 类改造（38 条）**：

| 改造分类 | 数量 | 具体规范路由 | 独立后端/瘦客户端改造策略 |
| :--- | :---: | :--- | :--- |
| **① 客户端 Rust 本地接管** | 6 | `POST /inspect`, `GET /inspect`, `POST /inspect/paths`, `GET /files/preview`, `POST /images/fingerprints`, `POST /editor/open`（另含静态 `GET /assets/{asset_path:path}`） | 瘦客户端模式改由 Tauri Rust 直接扫盘、抽 RAW 预览、算指纹、调起本地 PhotoCraft，不再发往远端服务器 |
| **② 精修与单图算子（引入 `AssetRef`）** | 14 | `/edit/preview`, `/edit/precompute`, `/edit/semantic-mask`, `/edit/lens-profile`, `/edit/autopilot`, `/edit/auto-upright`, `/edit/sample-white-balance`, `/edit/recipe`, `/preview/interactive-mask`, `/preview/prefetch`, `/presets/thumbnails`, `/presets/v2/thumbnails`, `/color-match/export-lut`, `/id-photo/auto-frame` | 请求体支持统一 `AssetRef`（`asset_id` 代理/原图对象键 或 `nas_path` 局域网映射路径），所有 14 条共享同一个资产解析中间件 |
| **③ 批量选片/聚类/换眼（`AssetRef[]`）** | 5 | `/culling/analyze`, `/culling/eye-crop`, `/culling/apply`, `/session/identities`, `/api/culling/swap-open-eyes` | 仅针对 2K 代理图集批量执行分析；选片决策留在客户端/项目库 |
| **④ 批量交付与成片导出** | 4 | `POST /jobs`, `POST /deliveries`, `POST /id-photo/export-sheet`, `POST /export/social-card` | 输入走 `AssetRef`；输出支持两种目标：`nas_dir`（局域网 5090 直写共享盘）或 `artifact_download`（云端写入对象存储并返回预签名下载链接/ZIP） |
| **⑤ 项目路径与联机拍摄** | 9 | `POST /projects`, `PATCH /projects/{id}`, `PUT /projects/{id}/workspace`, `POST /projects/snapshots`, `POST /projects/{id}/import`, `POST /projects/{id}/relink`, `POST /tether/sessions`, `POST /tether/ftp/start` 等 | 项目元数据统一合入 `collaboration` 远端项目表；联机热文件夹/FTP 监听留在本地客户端（或局域网 5090 节点），拍一张自动按 L1 代理流推给引擎 |

### B.4 第三方开源依赖商业合规义务清单

基于 `backend/pyproject.toml` 与 `apps/desktop/src-tauri/Cargo.toml` 核查：

| 依赖包 | 底层库 / 许可证 | 商用许可状态 | 商业分发强制义务 |
| :--- | :--- | :--- | :--- |
| `rawpy` | LibRaw (**LGPL-2.1 / CDDL-1.0** 双许可) | ✅ 允许闭源商用 | 保持动态链接形态（`.so`/`.dll`/`.pyd`）；在安装包与 Docker 镜像中附带 `THIRD_PARTY_LICENSES.txt` 及 LibRaw 版权声明 |
| `pillow-heif` | libheif (**LGPL-3.0**) | ✅ 允许闭源商用 | 保持动态链接形态；附带 LGPL-3.0 声明并保留用户替换动态库的技术可能（Docker/动态库目录天然满足）；若无需 HEIF 可在极严场景下设为可选依赖 |
| `opencv-contrib-python` | OpenCV (Apache-2.0) + contrib | ⚠️ 需核查 | 商业后端建议**切换为 `opencv-python-headless`**，剔除非必要 GUI 与 contrib 模块，彻底规避专利算法争议 |
| `mediapipe` + 5 个内置模型 | Apache-2.0 | ✅ 允许闭源商用 | 保留 `models/Apache-2.0.txt` 与 `models/NOTICE.md` |
| `nvidia-*-cu12` / `onnxruntime-gpu` | NVIDIA CUDA EULA / MIT | ✅ 允许再分发 | 遵守 NVIDIA Redistributable EULA；Linux Docker 推荐直接基于官方 `nvidia/cuda` 运行时镜像 |
| `fastapi`, `pydantic`, `uvicorn`, `boto3`, `numpy`, `pillow`, `tifffile`, `imagecodecs`, `tauri`, `iroh` | MIT / Apache-2.0 / BSD | ✅ 允许闭源商用 | 在 `THIRD_PARTY_LICENSES.txt` 统一归集版权声明 |

---

## C. 关键模块详细落地设计

### C.1 私有闭源商业后端仓库结构（`portrait-craft-commercial-server`）

```text
portrait-craft-commercial-server/
├── pyproject.toml                   # 纯商业依赖 (opencv-python-headless, CUDA 12.8+, 无个人实验依赖)
├── docker/
│   ├── Dockerfile.cuda128           # 适配 RTX 5090 (sm_120) / A100 / L40S / H100 的统一镜像
│   ├── Dockerfile.nuitka-builder    # 私有化交付用：将核心算法编译为 .so 二进制，零 .py 核心源码
│   └── docker-compose.5090.yml      # 客户自购 5090 一键启动模板 (挂载 NAS + License + 模型卷)
├── src/pc_commercial/
│   ├── main.py                      # 统一入口: --mode all-in-one | api | worker
│   ├── edition.py                   # 硬编码 EDITION="commercial", STRICT_COMMERCIAL_ONLY=True
│   ├── licensing/                   # [闭源独占] Ed25519 离线证书验签 + 在线计量/席位并发控制
│   │   ├── verifier.py              # 内置 Ed25519 公钥、硬件指纹(可选)、过期与席位门禁
│   │   └── metering.py              # 导出张数 / GPU 推理秒数计量钩子
│   ├── storage/                     # [端云解耦] 统一 AssetRef 解析层
│   │   ├── asset_ref.py             # local_nas | object_key | proxy_cache 统一抽象
│   │   ├── chunk_gateway.py         # 复用自 remote_mobile.py 的 SHA-256 分片上传/秒传
│   │   └── stores.py                # 复用自 original_storage.py (Local / NAS / S3 / OSS / MinIO)
│   ├── scheduler/                   # [5090 & 云端核心] 多用户并发优先级调度器
│   │   ├── priority_queue.py        # P0 实时 ROI/预览 > P1 单张精修 > P2 批量导出
│   │   └── vram_pool.py             # 32GB (5090) / 48GB / 80GB 显存感知模型热驻留池
│   ├── engine/                      # [闭源核心算法，Nuitka 编译目标]
│   │   ├── pipeline/                # 16-bit RAW 解码、精修管线、ROI、PSD 装配
│   │   ├── retouch/                 # 纯商业合规精修算子（零 personal/non-commercial 引用）
│   │   └── manifests/
│   │       └── commercial_models.json  # 仅包含 100% commercial_safe 权重 + SHA-256
│   ├── api/                         # FastAPI 路由（含 /v1/edition, /v1/compliance, /v1/assets/*, /v1/slots/*）
│   └── worker/                      # 融合原 cloud_worker 的 PyTorch/ORT GPU Slot 执行器
├── tools/
│   ├── license_keygen.py            # [仅内部留存，不进镜像] 签发客户 license.lic
│   └── compliance_gate.py           # CI 门禁：扫描镜像零非商权重、零明文核心 .py、生成 SBOM
└── tests/
    └── test_commercial_gate.py      # 商业合规自动化验收测试
```

#### 三种启动模式（同一镜像、不同环境变量）

| 模式 | 命令 / 环境变量 | 适用场景 | 组件启用情况 |
| :--- | :--- | :--- | :--- |
| **`all-in-one`** | `PC_SERVER_MODE=all-in-one` | 客户自购 **RTX 5090** 单机/局域网一体机 | API + 优先级队列（进程内/SQLite）+ 本地 GPU 推理池 + NAS/本地存储 |
| **`api`** | `PC_SERVER_MODE=api` | 云端无 GPU 控制节点（可多实例负载均衡） | API + 租户鉴权/计费 + Redis 任务队列 + S3/OSS 存储，推理分发至 `worker` |
| **`worker`** | `PC_SERVER_MODE=worker` | 云端/机房 GPU 算力池节点（可挂多台 5090/L40S/A100） | 专注 GPU 显存热驻留池，消费队列或响应 `/v1/slots/{slot}` 二进制推理 |

---

### C.2 统一资产引用协议（`AssetRef`）

为一次性打通 38 条路径耦合接口、同时保留影楼局域网零拷贝优势，所有需要输入图片的 API 统一接受 `AssetRef`（向后兼容旧 `input_path`）：

```json
{
  "asset": {
    "kind": "object_key | nas_path | local_path",
    "id": "sha256:9f86d081...",
    "variant": "proxy_2k | original",
    "nas_mount": "studio_raw_share",
    "rel_path": "2026-12-16/Wedding_A/DSC01024.ARW"
  }
}
```

- **L1 预览阶段**：客户端默认上传并引用 `variant: "proxy_2k"`（长边 2048px JPEG/WebP 或 16-bit PNG），后端按 `sha256` 去重缓存 AI 特征包。
- **L2 导出阶段**：
  - 局域网 5090 配置了 `PC_NAS_MOUNTS="studio_raw_share=/mnt/nas/raw"` 时，解析为容器内只读挂载路径（受 `PathGuard` 严格沙箱限制），**零上传直读 60MB RAW**；
  - 云端/远程模式时，客户端仅对选片通过的原图触发 `POST /v1/assets/upload/init`（若服务器已有同 SHA-256 则秒传返回 `already_exists: true`）。

---

### C.3 RTX 5090（32GB Blackwell `sm_120`）专项适配设计

1. **基础运行时镜像（解决当前 CUDA 12.4 兼容风险）**
   - 底层基础镜像采用 **`nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04`**（支持 Blackwell `sm_120` 原生指令与 FP8/BF16）；
   - PyTorch 升级至 **2.7+ (`cu128`)**，ONNX Runtime 升级至支持 CUDA 12.8 / TensorRT 10.x 的最新稳定版；
   - Windows 5090 客户通过 **WSL2 + Docker Desktop + 一键安装脚本**运行该 Linux 镜像，彻底规避 Windows CUDA DLL 冲突、杀软误杀与路径编码问题。
2. **32GB 显存档位与热驻留池（升级原 `classify_cloud_tier`）**
   - 在显存分级中为 **28–36GB 桌面旗舰卡（RTX 5090 32GB）** 设立独立配置档 `workstation_32g`：
     - **常驻热池（约占 10~12GB VRAM，毫秒级响应预览）**：`birefnet-portrait-fp16`、`da3-mono-large-q4f16`、`metric3d-v2-vits-normal-fp16`、`lama-inpaint-large`、`schp-atr-18-int8`、`yunet-face-detector`、`fairface-age-vit-fp16`、`siglip2-base-vision-fp16`；
     - **按需滑窗区（预留 ~16GB VRAM）**：处理高难修复/画质重建时按 LRU 换入 `seedvr2-3b-q4km` 或 `nafnet`，避免与常驻池冲突引发 OOM。
3. **多修图师共用 5090 的优先级调度队列**
   - 一台 5090 服务 3~10 台普通电脑时，维护三级优先队列（`asyncio.PriorityQueue` / Redis Stream）：
     - **P0（实时交互，抢占执行）**：`/edit/preview`、100% ROI 局部渲染、`/preview/interactive-mask`；
     - **P1（单图重算）**：`/edit/precompute`、`/edit/autopilot`、单张下载；
     - **P2（后台批处理，单批次间隙让出 GPU）**：`/jobs`、`/deliveries`、`/culling/analyze`。
   - 保证某位修图师提交 500 张导出队列时，其他同事的 100% ROI 精修预览延迟仍稳定在 `< 400ms`。

---

### C.4 闭源防逆向与商业授权设计（5090 私有化核心）

1. **Nuitka 原生编译保护（替代明文 `.py` 与易反编译的 PyInstaller）**
   - 在 `Dockerfile.nuitka-builder` 多阶段构建中，将 `pc_commercial/engine/**` 与 `pc_commercial/licensing/**` 使用 **Nuitka (`--module` / `--include-package`)** 编译为 Linux `x86_64` 原生 `.so` 扩展模块；
   - 最终运行时镜像中仅保留极薄的 FastAPI 路由入口与编译后的 `.so`，**彻底清除所有核心 `.py` / `.pyc` 源码**。
2. **Ed25519 离线/弱网签名授权证书（`license.lic`）**
   - 后端仅内置 **32 字节 Ed25519 公钥**（私钥严格保存在你的离线签发环境）；
   - 证书载荷示例（JSON + Base64 Ed25519 签名）：
     ```json
     {
       "license_id": "LIC-2026-STUDIO-0001",
       "customer": "XX Commercial Studio",
       "edition": "commercial_onprem_5090",
       "max_concurrent_seats": 8,
       "features": ["batch_export", "psd_handoff", "nas_mount", "cloud_slot_worker"],
       "hardware_binding": { "mode": "gpu_uuid_optional", "fingerprints": ["GPU-xxxx"] },
       "issued_at": "2026-12-20T00:00:00Z",
       "expires_at": "2027-12-20T00:00:00Z"
     }
     ```
   - 支持**纯断网影楼本地验签**（通过检测单调时钟/上次运行时间戳防简单改系统时间）；同时预留可选心跳接口，用于订阅制客户自动续期或吊销。
3. **未来自研商业权重加密保护（按需启用）**
   - 公开 MIT/Apache 权重由容器直接按 SHA-256 拉取；
   - 未来与合作方共创的专属商业 `.onnx` 权重使用 **AES-256-GCM** 加密存储为 `.pcew`，运行期由 `licensing` 模块在内存中解密字节流直接传入 `onnxruntime.InferenceSession(decrypted_bytes)`，**明文权重永不落盘**。

---

### C.5 商业瘦桌面客户端设计（Tauri 2 + Rust + React，~40MB）

1. **Tauri Edition 叠加配置（双版本同机共存）**
   - 新增 `apps/desktop/src-tauri/tauri.edition.commercial.conf.json` 与 `tauri.edition.personal.conf.json`：
     - **商业版**：`productName: "Portrait Craft Commercial"`、`identifier: "com.portraitcraft.commercial"`、`deep-link: ["portraitcraft-pro"]`、**不配置 `externalBin` sidecar 与 `cuda-runtime.zip` 资源**；
     - **个人版**：保留现有 `identifier: "dev.portraitcraft.studio"` 与内置 sidecar 完整离线包；
     - 两版数据目录隔离，**预设/配方 JSON 双向兼容**（商业版导入个人版配方时静默忽略生成式非商扩展字段）。
2. **Tauri Rust 层新增轻量化本地图像管线（`src-tauri/src/local_media.rs`）**
   - 新增 4 个原生 Rust Command 接管原后端 L0 能力（零 Python 依赖）：
     - `scan_media_folder(dir, recursive)`：高速并发扫描目录，返回文件列表、体积、修改时间与伴随 RAW 关系；
     - `extract_raw_embedded_preview(path, max_edge)`：直接解析 RAW（ARW/CR2/CR3/NEF/DNG/RAF/ORF/RW2）IFD/EXIF 内嵌预览 JPEG + 方向/拍摄参数（基于纯 Rust crate 如 `rawloader`/`kamadak-exif` 或轻量内嵌提取器），500 张图库秒开；
     - `build_proxy_2k(path, max_edge=2048)`：生成供后端 L1 分析的 2K sRGB 代理图与 SHA-256 指纹；
     - `upload_asset_chunked(endpoint, token, path, variant)`：原生多线程分片上传与断点续传，不阻塞 WebView UI 线程。
3. **前端多后端无缝切换（改造 `apps/desktop/src/services/client.ts`）**
   - 将当前仅面向本地 loopback 的 `nativeApiBase` 升级为 **`BackendConnectionProfile`**：
     - `mode: "local_sidecar"`（仅个人版或商用单机模式）
     - `mode: "lan_server"`（填写局域网 5090 地址如 `http://192.168.1.50:8765` + 账号/Token，自动拉取 `/v1/edition` 与 `/v1/capabilities`）
     - `mode: "cloud_saas"`（登录云端商业账号，获取 JWT 与租户额度）
   - 前端构建期通过 `VITE_EDITION=commercial` Tree-Shake 剔除 `PersonalMaxQualityPanel`、`PersonalBeautyGRPOCard`、非商权重解锁开关及实验生成面板。
4. **更新通道隔离（改造 `core/updater.py` 与 `.github/workflows/release.yml`）**
   - 安装包命名强制包含版本标识（如 `PortraitCraft-Commercial-0.5.0-x64-setup.exe` vs `PortraitCraft-Personal-0.5.0-x64-setup.exe`）；
   - 更新器按 `(edition, channel)` 复合维度过滤 GitHub Release / 商业私有发布源资产，杜绝跨版误更新。

---

### C.6 分阶段实施路线图与验收门禁

| 阶段 | 核心交付物 | 验收标准（Gate） |
| :--- | :--- | :--- |
| **Phase 1：商业纯净基线摸底（1~2 天）** | 1. 商业纯净模式（无非商权重、剔除 7 个 FiveK 模型）实拍 A/B 画质对比集；<br>2. 生成商业版 `THIRD_PARTY_LICENSES.txt` 与依赖合规表 | 确认商业纯净基线在真实婚纱/肖像/证件照上的画质底线，输出给合作方的真实能力边界清单 |
| **Phase 2：私有商业后端 MVP（1 周）** | 1. 建立独立私仓 `portrait-craft-commercial-server` 并剥离全部 `personal_*` 与非商清单；<br>2. 合入 `cloud_worker` 实现 `all-in-one / api / worker` 三模式；<br>3. 落地 `AssetRef`、分片上传网关与 5090 CUDA 12.8+ Dockerfile + 优先级队列 | 1. `compliance_gate.py` 100% 通过（0 非商模型、0 personal 路由、不可关闭 `commercial_only`）；<br>2. 在 Linux/WSL2 5090 或云端 GPU 单容器跑通全链路精修与并发压测 |
| **Phase 3：瘦桌面端与端云联调（1 周）** | 1. 落地 Tauri `commercial` 叠加配置与 `VITE_EDITION=commercial` 前端裁剪；<br>2. 落地 Rust `local_media.rs`（L0 秒扫 + 2K 代理 + 分片上传）；<br>3. 前端支持切换连接局域网 5090 与云端服务器 | 1. 商业安装包体积 `< 60MB`；<br>2. Mac / 普通轻薄本连接局域网 5090 或云端服务器，500 张 RAW 图库秒开，调参 60fps，导出 16-bit 成片与本地无色差 |
| **Phase 4：闭源加固与商业交付（3~5 天）** | 1. Nuitka 编译核心模块并验证容器内零核心 `.py` 源码；<br>2. 落地 Ed25519 离线/在线 License 签发与并发席位控制；<br>3. 上线商业私有更新源与客户部署手册 | 客户自购 5090 机器通过一条 `docker compose up -d` + 导入 `license.lic` 即可 10 分钟内上线供团队使用 |
