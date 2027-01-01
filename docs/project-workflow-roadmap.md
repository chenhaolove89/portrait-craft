# Portrait Craft 桌面端项目制修图工作流与跨端项目同步架构规划

> **历史文档 / 截至 2026-12-10**（2027-01-01 归档）。下文保留当时的设计、进度和验收目标。当前使用方法见[架构与使用指南](architecture-and-usage.md)和[更新记录](../CHANGELOG.md)。
>
> **与 `9dbab24` 对照**　[项目服务](../backend/src/portrait_craft/core/projects.py)已有项目工作区、导入、重连与版本管理。[手机项目接口](../backend/src/portrait_craft/api/remote_mobile.py)已支持同步和照片归档。后续还加入了桌面自动保存合并及迟到手机配方的保护。具体路由、授权和冲突处理以实现为准。

> **适用范围**：`backend`（项目存储引擎、工作区隔离、手机联机项目同步与配方映射）、`apps/desktop`（项目中心 Project Hub、新建向导、项目工作台与旧工作区迁移）、`apps/mobile`（联机项目自动建档、照片归纳与已修参数回传）、`native/tsnet-bridge` + Rust P2P 网关（新增手机同步路由白名单对齐）  
> **立项日期**：2026-12-10  
> **关联文档**：[open-preset-ecosystem-roadmap.md](./open-preset-ecosystem-roadmap.md) · [embedded-tailscale-tsnet-roadmap.md](./embedded-tailscale-tsnet-roadmap.md)

---

## 一、立项背景与已锁定的核心产品决策

### 1.1 现状痛点
1. **全局单工作区易串味**：桌面端当前启动直接进入单工作台，所有客片文件夹共用一份 `editor-workspace.json` 与 `localStorage`，切换不同客片文件夹时修图历史、选片旗标、V2 预设栈容易互相覆盖。
2. **已有后端项目库仅限“事后打快照”**：现有 [projects.py](../backend/src/portrait_craft/core/projects.py) 与 [ProjectVersionPanel.tsx](../apps/desktop/src/components/ProjectVersionPanel.tsx) 要求先选目录再手工打快照，且 `project_id` 写死为单个 `input_dir` 的哈希，无法先建空项目、不支持多文件夹归纳、缺少封面/状态/默认预设管理。
3. **手机外拍与桌面精修项目割裂**：手机端 [MobileProjectsHome.tsx](../apps/mobile/src/components/MobileProjectsHome.tsx) 已支持按项目拍摄管理，但联机上传照片到家里电脑时仅平铺落盘进 `_mobile_remote/inbox/`，既未在桌面自动建对应项目，也未把手机现场做好的调色/美颜/预设同步进桌面项目工作区。

### 1.2 已与用户锁定的全部产品决策（防跑偏红线）
1. **启动入口（1-A）**：
   - 打开桌面端**默认先进入「项目中心（Project Hub）」**选/建项目。
   - 右上角常驻「继续上次项目」快捷按钮，并支持在偏好中切换“启动时自动打开上次项目”。
   - 进入工作台后，顶部左上角固定 `← 项目中心 / 当前项目名` 切换入口，切换或退出时自动无感保存当前项目全部状态。
2. **项目与原片的关系（2-A：轻量逻辑项目）**：
   - 遵循 100% 非破坏式架构，建项目**不强制拷贝原片**，一个项目可导入 1 个或多个文件夹及分散单张照片（只存原片路径引用与指纹）。
   - 若原片目录被移动或移动硬盘未接入，UI 明确标示“原片离线”并支持一键重新定位源目录。
   - 每个项目拥有独立的默认导出目录（`output_dir`）。
3. **新建项目体验（3-A：必填项目名 + 全可选项一步直达）**：
   - 必填：**项目名称**（默认按日期自动生成如 `2026-12-10 客片项目`）。
   - 可选：**客户/拍摄主题备注**、**初始源文件夹**（留空则进入空工作台再选文件夹/拖入图片）、**项目默认 V2 预设（人像+场景）**、**默认导出目录**。
4. **四大商业效率与跨端联动能力（4-①②③④ 全量纳入）**：
   - **① 项目默认 V2 预设**：创建或编辑项目时可绑定默认人像/场景 V2 预设；新导入该项目的照片（含本地文件夹与手机上传）自动套用为初始基线，且保持真实滑块值可随时手工微调。
   - **② 商业进度状态流转**：支持 `draft`（待导入）/ `culling`（选片中）/ `retouching`（精修中）/ `delivered`（已交付）/ `archived`（已归档），项目中心支持按状态筛选、关键词搜索与进度统计（总张数 / 保留张数 / 已修张数）。
   - **③ 手机联机 ↔ 桌面项目全链路自动同步（核心亮点）**：
     - 手机联机状态下新建或打开项目时，自动在桌面端幂等创建/关联同名项目（以 `mobile_project_id` 唯一映射，杜绝重复建档）。
     - 手机端上传图片（手动发送、USB 联机抓拍、2MB 分片续传）或保存现场修图调整时，自动将原片归纳进桌面端对应项目，并**把手机端已做的调色、人像精修、美型、场景 AI、分脸微调与套用的预设同步映射为桌面端标准 `WorkbenchRecipe` + `PresetStackState`**。
     - 回到电脑打开项目中心，手机外拍项目、照片及现场粗修参数已完整就位，可直接接着做 16-bit 商业精修与交付。
   - **④ 项目内里程碑快照版本**：将现有 `ProjectVersion` 不可变版本快照收编到每个项目内部（保存“初修版 / 二修版 / 客户返修版”并支持 SHA-256 校验回滚），同时 100% 兼容旧版 `schema_version: 1` 快照数据。

---

## 二、总体数据与存储架构

### 2.1 磁盘目录布局（后端单一真相源）
统一存储在后端应用数据目录 `<data_dir>/projects/` 下，每个项目完全隔离：

```text
<data_dir>/projects/
├── <project_id>/                      # 16位十六进制 ID（兼容旧版与随机生成）
│   ├── project.json                   # 轻量项目索引（schema_version: 2，快速渲染项目中心卡片墙）
│   ├── workspace.json                 # 项目独立工作态（图片清单、每张图配方/V2预设栈/选片/历史、输出目录）
│   ├── cover.jpg                      # 项目封面缩略图（长边 640px JPEG，由首张导入/同步照片自动生成，可手动更换）
│   └── versions/
│       └── <version_id>.json          # 不可变里程碑快照（完整复用现有 ProjectVersion 模型）
└── _mobile_remote/
    └── inbox/
        └── <project_id>/              # 手机联机同步至该项目的原片隔离存放目录（非破坏式）
```

### 2.2 核心数据模型演进（向下兼容 `schema_version: 1`）

#### `ProjectRecord`（`project.json` 轻量索引）
```python
ProjectStatus = Literal["draft", "culling", "retouching", "delivered", "archived"]
ProjectOrigin = Literal["desktop", "mobile_sync", "migrated_legacy"]

class ProjectDefaultPresets(BaseModel):
    portrait_preset_id: str | None = None
    portrait_strength: float = 1.0
    scene_preset_id: str | None = None
    scene_strength: float = 1.0
    legacy_preset: str | None = None      # 兼容移动端内置预设 ID

class ProjectStats(BaseModel):
    total_images: int = 0
    kept_images: int = 0
    rejected_images: int = 0
    edited_images: int = 0

class ProjectRecord(BaseModel):
    schema_version: Literal[1, 2] = 2
    project_id: str                       # 16-char hex
    project_name: str                     # 1..120 chars
    client_name: str = ""                 # 客户/拍摄主题
    notes: str = ""
    status: ProjectStatus = "draft"
    origin: ProjectOrigin = "desktop"
    mobile_project_id: str | None = None  # 手机端项目 ID，用于跨端幂等绑定
    input_dir: str = ""                   # 主源文件夹（兼容旧版，可为空）
    source_dirs: list[str] = []           # 支持多文件夹来源
    output_dir: str = ""                  # 项目独立导出目录
    default_presets: ProjectDefaultPresets = ProjectDefaultPresets()
    cover_image_path: str = ""            # 封面来源原片路径
    has_cover_thumb: bool = False
    stats: ProjectStats = ProjectStats()
    created_at: datetime
    updated_at: datetime
    last_opened_at: datetime | None = None
    versions: list[ProjectVersionSummary] = []
```

#### `ProjectWorkspaceState`（`workspace.json` 项目独立工作态）
```python
class ProjectWorkspacePhoto(BaseModel):
    source_path: str                      # 电脑磁盘绝对路径（受 PathGuard 校验）
    filename: str
    origin: Literal["local_folder", "local_file", "mobile_upload", "tether"] = "local_folder"
    mobile_photo_id: str | None = None    # 手机端照片 ID（用于增量更新编辑参数）
    source_sha256: str | None = None
    recipe: dict[str, Any]                # 标准桌面 WorkbenchRecipe JSON
    preset_stack: dict[str, Any] | None = None  # 标准 V2 PresetStackState JSON
    culling: dict[str, Any] = {}          # rating / flag / color_label / comment
    history: dict[str, Any] | None = None # 压缩后的项目内单图撤销栈
    mobile_synced_at: datetime | None = None
    updated_at: datetime

class ProjectWorkspaceState(BaseModel):
    schema_version: Literal[1] = 1
    project_id: str
    input_dir: str = ""
    source_dirs: list[str] = []
    output_dir: str = ""
    compute_mode: ComputeMode = ComputeMode.LOCAL
    selected_path: str = ""
    import_scope: Literal["folder", "files", "mixed"] = "folder"
    active_recipe: dict[str, Any] | None = None
    photos: dict[str, ProjectWorkspacePhoto] = {}   # key = 规范化 source_path
    last_sync: dict[str, Any] | None = None
    updated_at: datetime
```

> **向后兼容保障**：
> - 加载旧 `schema_version: 1` 的 `project.json` 时自动补全默认 `status="retouching"`、`source_dirs=[input_dir]`、`stats` 等字段，原有全部 `versions` 快照毫发无损。
> - 桌面端首次启动检测到旧版 `editor-workspace.json` 且尚未迁移过时，自动后台或一键导入为一个 `origin="migrated_legacy"` 的「历史工作区」项目并做好迁移标记，绝不丢旧数据。

---

## 三、手机联机 ↔ 桌面项目全链路自动同步协议

```mermaid
sequenceDiagram
  participant M as Android Mobile App
  participant GW as tsnet / iroh 安全网关<br/>(白名单 + 48位Token)
  participant BE as Desktop Python Backend<br/>(ProjectStore)
  participant UI as Desktop Project Hub / Workbench

  Note over M,BE: 1. 手机新建或打开项目时（联机状态下）
  M->>GW: POST /api/remote/projects/sync<br/>{mobile_project_id, name, auto_preset_id}
  GW->>BE: 校验白名单 + Token + 注入 X-Portrait-Craft-Client: mobile-p2p
  BE->>BE: 按 mobile_project_id 幂等创建/复用桌面 ProjectRecord
  BE-->>M: {project_id, project_name, status, total_images}

  Note over M,BE: 2. 手机上传照片（单包或 2MB 分片续传）并同步手机端修图操作
  M->>GW: 上传原片 (POST /upload 或 2MB 分片完成) -> staged_path
  M->>GW: POST /api/remote/projects/{project_id}/ingest<br/>{staged_path, mobile_photo_id, mobile_edits: {recipe, strengths, reshape, sceneAi, perFaceOverrides, presetId, backendPreset}}
  GW->>BE: 转发并验权
  BE->>BE: 将 mobile_edits 无损翻译为桌面 WorkbenchRecipe + PresetStackState<br/>归纳进 workspace.json + 自动生成 cover.jpg + 更新 stats
  BE-->>M: {project_id, staged_path, imported: true, total_images}

  Note over M,BE: 3. 手机在联机中继续调色/换预设（免重传原片，毫秒级同步参数）
  M->>GW: POST /api/remote/projects/{project_id}/ingest (仅更新 staged_path 对应配方)
  BE->>BE: 增量更新 workspace.json 中该图 recipe & preset_stack

  Note over UI,BE: 4. 电脑打开项目中心 / 工作台
  UI->>BE: GET /projects -> 立即可见手机项目卡片（含封面与实时张数）
  UI->>BE: 打开项目 -> GET /projects/{id}/workspace -> 原片与手机已修滑块完整还原
```

### 3.1 手机端修图参数 → 桌面端 `WorkbenchRecipe` 无损翻译规则
手机端 [homeRigClient.ts](../apps/mobile/src/services/homeRigClient.ts) 里的 `buildBackendEditPayload()` 已经与后端 Pydantic `EditSettings` + `RetouchStrengths` 对齐。服务端新增专用映射器 `translate_mobile_edits_to_desktop_recipe(...)`：
1. **调色参数**：`exposure`、`contrast`、`highlights`、`shadows`、`whites`、`blacks`、`temperature`、`tint`、`vibrance`、`saturation`、`vignette`、8 通道 `hsl` 精确映射到 `adjustments.color` 与 `adjustments.vignette_amount`。
2. **人像精修与美型**：`skin_smoothing`、`neutral_gray`、`blemish_removal`、`eye_bag_removal`、`nasolabial_fold`、`teeth_whitening`、`skin_whitening`、`lip_wrinkle_smooth`、`white_hair_darken`、`hand_beautify` 以及全部脸部/身体美型滑块精确写入 `strength_overrides`（并同步置 `allow_face_reshape` / `allow_body_reshape`）。
3. **场景 AI 与分脸微调**：`relight`、`repairs`、`color_match`、`backdrop.edge_extend` 与 `perFaceOverrides`（映射为 `face_edits`）完整保留。
4. **预设映射**：
   - 将手机端 `backendPreset`（如 `cool_glow_portrait`、`studio_portrait`）和 `presetId`（如 `fresh_jp`、`film_warm`）同时写入桌面 `recipe.preset` 以及 `preset_stack` 来源标记（桌面端打开后可在预设栈中看到“来自手机预设”且所有真实数值滑块可继续微调，严格遵循开放预设生态“改真实值 + 可微调”原则）。

### 3.2 安全红线（三端网关路由白名单严格同步）
新增的远程手机项目同步路由仅限 2 条：
- `POST /api/remote/projects/sync`（幂等创建/更新手机关联项目，受 `PathGuard` 约束，禁止传任意本地磁盘路径）
- `POST /api/remote/projects/{safe_project_id}/ingest`（仅允许归档位于 `_mobile_remote/inbox/` 下的已上传 `staged_path`，**严禁手机借此接口把电脑任意目录文件导入项目**！）

上述 2 条路由（含 `OPTIONS`）必须同步放行于：
1. Go [route_allowlist.go](../native/tsnet-bridge/internal/policy/route_allowlist.go)
2. Desktop Rust [p2p_host.rs](../apps/desktop/src-tauri/src/p2p_host.rs)
3. Mobile Rust [p2p_tunnel.rs](../apps/mobile/src-tauri/src/p2p_tunnel.rs)

桌面端专用项目管理接口（`POST /projects`、`PATCH /projects/{id}`、`DELETE /projects/{id}`、`GET/PUT /projects/{id}/workspace`、`POST /projects/{id}/import`、`POST /projects/{id}/relink`、`GET /projects/{id}/cover`）**绝不放行给手机 P2P/tsnet 网关**，继续仅限本地桌面管理权限调用。

---

## 四、后端 REST API 设计总览

### 4.1 桌面端项目管理 API（本地管理鉴权）
| 方法与路径 | 用途 |
| :--- | :--- |
| `GET /projects` | 列出全部项目摘要（支持 `?status=`、`?q=`、`?include_archived=` 过滤，兼容原返回数组） |
| `POST /projects` | 新建项目（必填 `project_name`；可选 `client_name`, `notes`, `input_dir`, `output_dir`, `default_presets`） |
| `GET /projects/{project_id}` | 获取单个项目详情与统计 |
| `PATCH /projects/{project_id}` | 更新项目名、客户、备注、状态、默认预设、默认导出目录或自定义封面路径 |
| `DELETE /projects/{project_id}` | 删除项目索引与工作区数据（**绝不删除用户硬盘上的原片**，仅可选清理手机 inbox 中属于该项目的副本） |
| `GET /projects/{project_id}/cover` | 返回项目封面缩略图 JPEG（无封面返回 404，前端显示优雅占位卡片） |
| `GET /projects/{project_id}/workspace` | 加载项目独立工作区状态（图片清单、配方、V2 预设栈、选片、离线原片检测标记） |
| `PUT /projects/{project_id}/workspace` | 原子保存项目独立工作区状态（自动重算 `stats` 与更新 `cover.jpg`） |
| `POST /projects/{project_id}/import` | 向项目批量追加文件夹（支持递归）或单张照片列表，自动套用项目 `default_presets` 基线并生成封面 |
| `POST /projects/{project_id}/relink` | 当移动硬盘盘符变化或目录改名时，批量将旧前缀路径重映射到新目录并重新校验原片存在性 |
| `POST /projects/snapshots` | **向下兼容升级**：支持传入可选 `project_id` 在指定项目内保存不可变里程碑快照 |
| `POST /projects/{project_id}/versions/{version_id}/restore` | 校验并恢复项目内里程碑快照（保持现有接口 100% 兼容） |

### 4.2 手机联机项目同步 API（同步纳入手机安全网关白名单）
| 方法与路径 | 用途 |
| :--- | :--- |
| `POST /api/remote/projects/sync` | 手机新建/更新/打开项目时幂等创建或更新桌面对应项目 |
| `POST /api/remote/projects/{project_id}/ingest` | 将手机已上传的 `staged_path` 归纳进桌面项目，并同步/增量更新手机端修图配方与预设 |

---

## 五、桌面端 UI 与代码架构约束

- **严守 `apps/desktop/src/App.tsx` 行数红线（保持 `< 1850` 行）**：全部新增项目中心界面与状态逻辑拆分为独立模块化组件与 Hook：
  - `apps/desktop/src/components/ProjectHubView.tsx`：项目中心卡片墙（玻璃质感视觉语言与现有暗房一致）、搜索框、状态筛选胶囊、空状态引导、「继续上次项目」按钮、卡片菜单（重命名/切状态/重新定位原片/删除）。
  - `apps/desktop/src/components/CreateProjectDialog.tsx`：新建项目弹窗（默认日期名、客户备注、可选源文件夹选择器、可选默认 V2 人像/场景预设选择器、可选默认导出目录）。
  - `apps/desktop/src/components/ProjectSettingsDialog.tsx`：项目内快捷编辑项目属性、修改默认预设、修改状态与原片目录重定位。
  - `apps/desktop/src/components/DesktopProjectShell.tsx`、`apps/desktop/src/services/useWorkbenchPersistence.ts`、`apps/desktop/src/services/projectWorkspaceAdapter.ts`：封装项目切换（`<App key={project_id} />` 零串味隔离）、自动防抖保存（`PUT /projects/{id}/workspace`）、旧版 `editor-workspace.json` 自动一次性迁移、手机新建项目 6 秒自动感知、以及工作台 `project` ↔ `hub` 视图路由。
  - `apps/desktop/src/components/ProjectVersionPanel.tsx`：保留并归入项目内部，直接绑定当前打开的 `activeProjectId`。
- **桌面工作台顶栏改造**：
  - 左上角新增紧凑的「← 项目中心」按钮 + 当前项目名徽章（点击可下拉快速切换其他项目或改状态），进入空项目时在中央画布呈现清晰的「导入客片文件夹 / 拖入照片 / 开启联机拍摄」引导卡片。

---

## 六、分期实施路线图与验收标准（DoD）

### Phase P1：后端项目制引擎升级与安全边界（优先级：P0）
- **交付内容**：
  - 升级 [project_models.py](../backend/src/portrait_craft/core/project_models.py) 与 [projects.py](../backend/src/portrait_craft/core/projects.py) 支持 `schema_version: 2` 项目 CRUD、独立 `workspace.json` 原子读写、多文件夹/文件导入、默认 V2 预设基线应用、封面缩略图自动生成、目录重定位 `relink`、以及旧 `schema_version: 1` 无缝兼容。
  - 在 [app.py](../backend/src/portrait_craft/api/app.py) 注册全部桌面端项目管理端点，保持原有 `/projects`、`/projects/snapshots`、`/projects/{id}/versions/{vid}/restore` 零回归。
  - 新增完整后端测试套件 `backend/tests/test_project_workflow.py`（覆盖创建/编辑/删除不删原片、多文件夹导入、离线原片重定位、独立工作区防串味、旧 v1 快照升级兼容）。
- **验收标准（DoD）**：
  - [x] `ruff check src tests` 0 错，`test_project_workflow.py` 与现有 `test_projects` 回归 100% 通过。
  - [x] 删除项目仅移除项目索引与工作区 JSON，源目录原片 100% 保持原样。

### Phase P2：桌面端「项目中心 (Project Hub)」与项目工作台闭环（优先级：P0）
- **交付内容**：
  - 升级 `apps/desktop/src/types/project.ts` 与 `apps/desktop/src/services/projects.ts` 对接全部新接口。
  - 实现 `ProjectHubView.tsx`、`CreateProjectDialog.tsx`、`ProjectSettingsDialog.tsx`、`DesktopProjectShell.tsx`、`useWorkbenchPersistence.ts`、`projectWorkspaceAdapter.ts`。
  - 接入启动入口逻辑（默认进入项目中心 + 右上角「继续上次项目」+ 偏好可切“自动进上次项目” + 旧 `editor-workspace.json` 自动迁移为历史项目）。
  - 工作台左上角接入「← 项目中心 / 项目名 / 状态胶囊」及空项目导入引导；侧栏版本快照面板绑定当前活跃项目。
  - 新增桌面端 Vitest 单测（覆盖项目中心渲染、筛选搜索、新建项目表单、切换项目状态隔离、旧工作区自动迁移）。
- **验收标准（DoD）**：
  - [x] 打开桌面端默认展示项目中心，可先建空项目或带文件夹+默认预设建项目，进入后才开始导入/选片/修图。
  - [x] 切换 A/B 两个项目后，图片列表、选片星标、调色配方、V2 预设栈与撤销历史 100% 独立不串味。
  - [x] `apps/desktop/src/App.tsx` 行数保持 `< 1850`（实测 1839 行）；桌面端 `tsc --noEmit`、`vitest run`（226/226）、`vite build` 全绿。

### Phase P3：手机联机 ↔ 桌面项目自动建档、照片归纳与已修参数同步（优先级：P0）
- **交付内容**：
  - 后端 [remote_mobile.py](../backend/src/portrait_craft/api/remote_mobile.py) 新增 `POST /api/remote/projects/sync` 与 `POST /api/remote/projects/{project_id}/ingest` 及手机配方 → 桌面 `WorkbenchRecipe` + `PresetStackState` 翻译器，并强制检验 `staged_path` 位于 `_mobile_remote/inbox/`。
  - 同步在 Go [route_allowlist.go](../native/tsnet-bridge/internal/policy/route_allowlist.go)、Desktop Rust [p2p_host.rs](../apps/desktop/src-tauri/src/p2p_host.rs)、Mobile Rust [p2p_tunnel.rs](../apps/mobile/src-tauri/src/p2p_tunnel.rs) 三端放行这 2 条手机同步路由并补齐安全单测（验证桌面管理路由仍 403 拦截）。
  - 移动端 [homeRigClient.ts](../apps/mobile/src/services/homeRigClient.ts)、[mobileProjectStore.ts](../apps/mobile/src/services/mobileProjectStore.ts)、[App.tsx](../apps/mobile/src/App.tsx)：
    - 在 `MobileProject` 持久化绑定的 `desktopProjectId`；
    - 联机状态下新建/打开项目自动调用 `syncMobileProjectToHomeRig` 在桌面端建好对应项目；
    - 上传照片（手动发送、USB 联机抓拍、导出自动上传、2MB 分片续传）完成后自动调用 `ingestPhotoToHomeProject`，连同手机端当前调色/人像/美型/场景 AI/分脸微调/预设一并归档进桌面项目；
    - 联机修图微调后 1200ms 防抖增量同步最新参数到桌面项目。
  - 桌面端项目中心增加「手机同步」来源徽章与自动刷新感知（电脑开着时，手机刚建的项目与传回的照片可即时出现在桌面项目中心）。
- **验收标准（DoD）**：
  - [x] 后端端到端单测验证：手机创建项目 → 幂等同步桌面项目 → 上传原片（单包/分片）+ 手机调色/美颜/预设 → 桌面端加载该项目 `workspace.json` 后照片、配方滑块与预设 100% 准确还原；越权传桌面任意文件路径被 403 拦截。
  - [x] Go `go test ./...`（含重编 Windows 侧车自检）、Desktop/Mobile `cargo test --lib`、Desktop/Mobile `tsc + vitest + build` 全栈绿灯。

---

## 七、风险与边界防护

| 风险 | 影响 | 对策 |
| :--- | :--- | :--- |
| **手机重复触发项目同步导致桌面建出一堆同名项目** | 项目列表杂乱 | 以 `mobile_project_id` 为唯一幂等键，重复同步只更新元信息，永不重复创建。 |
| **手机端通过 `/ingest` 接口注入桌面本地任意路径** | 潜在越权访问本机文件 | 后端严格校验 `staged_path` 必须位于 `_mobile_remote/inbox/` 内部且通过 `PathGuard` 检查，否则直接 `403`。 |
| **手机与电脑同时修改同一张图的参数发生冲突** | 后写覆盖前写 | 记录 `updated_at` 与 `mobile_synced_at`；桌面端已人工接手精修的图在手机旧参数回传时保留保护策略，不粗暴覆盖桌面精修成果。 |
| **旧版桌面用户升级后找不到之前修到一半的照片** | 升级体验受损 | 首次启动自动将旧 `editor-workspace.json` 无损迁移为「历史工作区」项目并保留全部历史记录。 |
| **Go `portrait-craft-tsnet` 侧车需同步新白名单** | 新接口通过 Tailscale 被 403 拦截 | Phase P3 改动 `route_allowlist.go` 后同步重编本机 Windows Sidecar 并通过 Go + Rust 双端白名单单测。 |
